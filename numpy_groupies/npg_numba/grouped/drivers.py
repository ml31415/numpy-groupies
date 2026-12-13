"""The drivers of the group path: the values are placed group by group, and one
function answers every group from its block - sequential, or the groups cut
into ranges for the threads.
"""

import functools
from collections.abc import Callable
from typing import Any, TypeAlias

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot, ExtraValue, func_extras
from numpy_groupies.npg_numba.grouped.place import group_mt_setup, place_values
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.checks import resolve_max_groups
from numpy_groupies.validation import count_groups

# Every operation of the group path names the cost per value of its
# sequential kernel (``NS_PER_VALUE_*`` in the modules of the operations),
# measured on the machine of ``docs/benchmarks.md`` - all of them cost far
# more than the sum the cost model of the reductions was fitted on.  The value
# enters the gate through the fixed cost of the parallel path alone, which is
# a smaller share of a call the more a value costs.

# the scratch of a group function, by the size of the largest block and the
# dtype of the values: a buffer, or a few of them
Scratch: TypeAlias = npt.NDArray[np.number] | tuple[npt.NDArray[np.number], ...]
ScratchFactory: TypeAlias = Callable[[int, np.dtype], Scratch]


def no_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """the scratch of a group function that needs none"""
    return np.empty(0, dtype)


def block_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """a buffer for the values of the largest block - the scratch of the nan
    variants, which filter the missing values out of a block into it"""
    return np.empty(largest, dtype)


no_scratch = njit_stable(no_scratch)
block_scratch = njit_stable(block_scratch)


def _group_drivers(
    name: str,
    group: Callable[..., None],
    scratch: ScratchFactory,
    ns_per_value: float,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """The compiled driver and the parallel passes of an operation that
    answers one value per group out of the block of its values.

    A counting sort places the values of every group in a contiguous block
    (the order within a block is arbitrary), and ``group(g, a_sorted, counts,
    starts, out, fill_value, scratch, extra)`` writes the answer of one block
    into ``out[g]`` - ``extra`` the arguments the operation has of its own
    as a tuple, the zero of an operation that has none.  ``scratch(largest, dtype)`` allocates what
    a group function needs beside the block, sized for the largest block it
    is going to see.

    The parallel passes cut the *groups* into ranges: gate, counting sort and
    range cut are the shared setup of ``group_mt_setup``.  Every group
    belongs to exactly one range and every range has a scratch of its own, so
    no two threads touch one block, nothing is folded afterwards and the
    result is the sequential one bit for bit.  The scratch of a range is
    sized after the largest block of that range - summed over the ranges no
    more than the sequential path holds.
    """

    def passes(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
    ) -> npt.NDArray[np.number]:
        out = np.full(n_groups, fill_value, out_dtype)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        largest = 0
        for g in range(n_groups):
            largest = max(largest, counts[g])
        room = scratch(largest, a.dtype)
        for g in range(n_groups):
            group(g, a_sorted, counts, starts, out, fill_value, room, extra)
        return out

    passes = njit_stable(passes, name=f"{name}_passes")

    def mt_passes(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
        n_threads: int,
        cache_limit: int = 0,
        state_bytes: int = 8,
    ) -> npt.NDArray[np.number]:
        # the number of the groups, resolved once for the setup and for the
        # sequential passes behind it - inlined (``count_groups``): in this
        # parallel function the compiler spreads its scan over the threads (5
        # million indices: 0.5 ms against 1.5 ms)
        n_groups = size_arg if size_arg >= 0 else count_groups(group_idx)
        setup = group_mt_setup(group_idx, a, n_groups, ns_per_value, n_threads, skip_negative_idx)
        if setup is None:
            # not worth a parallel region: the sequential passes, bit for bit
            return passes(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, extra)
        # unpacked before the prange - a tuple that crosses the parallel
        # border trips numba's gufunc creation (parfor_lowering reads a .loc
        # of it that is not there)
        counts, starts, a_sorted, edges, largest = setup
        # the same seeding of the empty groups as the sequential passes give
        # them
        out = np.full(counts.size, fill_value, out_dtype)
        rooms = [scratch(k, a.dtype) for k in largest]
        for c in nb.prange(largest.size):
            room = rooms[c]
            for g in range(edges[c], edges[c + 1]):
                group(g, a_sorted, counts, starts, out, fill_value, room, extra)
        return out

    # the driver takes the arguments of the operation one by one and by their
    # number, and hands them on in the one slot of the passes: a ``*extra``
    # would be the same line for every operation, and the dispatcher of numba
    # types it as a tuple in python - 15 us a call where one of them is a
    # string, three times what a small call of the quantile takes
    n_extras = len(func_extras(name))
    if n_extras == 0:

        def driver(
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            size_arg: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            fill_value: float,
            skip_negative_idx: bool,
        ) -> npt.NDArray[np.number]:
            n_groups = resolve_max_groups(group_idx, size_arg)
            return passes(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, 0)

    elif n_extras == 2:

        def driver(  # type: ignore[misc]
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            size_arg: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            fill_value: float,
            skip_negative_idx: bool,
            first: ExtraValue,
            second: ExtraValue,
        ) -> npt.NDArray[np.number]:
            n_groups = resolve_max_groups(group_idx, size_arg)
            return passes(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, (first, second))

    else:  # pragma: no cover - no operation of this shape takes another number of them
        raise NotImplementedError(f"no driver for the {n_extras} arguments of {name}")

    return (
        njit_stable(driver, name=f"{name}_driver"),
        njit_stable(mt_passes, name=f"{name}_mt_passes", parallel=True),
    )


def group_driver_factories(
    name: str,
    group_factory: Callable[[bool], Callable[..., None]],
    scratch_factory: Callable[[bool], ScratchFactory],
    ns_per_value: float,
) -> tuple[Callable[[bool], Any], Callable[[bool, Any], Any]]:
    """The two factories ``build_custom_kernel`` asks for - the one of the
    driver and the one of the parallel passes, by the nan variant - out of the
    group function and the scratch of an operation (see ``_group_drivers``)."""

    @functools.cache
    def drivers(nans: bool) -> tuple[Callable[..., Any], Callable[..., Any]]:
        return _group_drivers(("nan" if nans else "") + name, group_factory(nans), scratch_factory(nans), ns_per_value)

    return (lambda nans: drivers(nans)[0]), (lambda nans, driver: drivers(nans)[1])
