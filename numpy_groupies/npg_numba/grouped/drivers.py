"""The drivers of the group path: the values are placed group by group, and one
function reduces the block of every group to its value - sequential, or the
groups cut into ranges for the threads.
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
from numpy_groupies.npg_numba.mt import MachineLimits
from numpy_groupies.validation import count_groups

# Every operation of the group path names the cost per value of its
# sequential kernel (``NS_PER_VALUE_*`` in the modules of the operations),
# measured on the machine of ``docs/benchmarks.md`` - all of them cost far
# more than the sum the cost model of the reductions was fitted on.  The value
# enters the gate through the fixed cost of the parallel path alone, which is
# a smaller share of a call the more a value costs.

# the scratch of a ``reduce_group``, by the size of the largest block and the
# dtype of the values: a buffer, or a few of them
Scratch: TypeAlias = npt.NDArray[np.number] | tuple[npt.NDArray[np.number], ...]
ScratchFactory: TypeAlias = Callable[[int, np.dtype], Scratch]


@njit_stable
def no_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """the scratch of a ``reduce_group`` that needs none"""
    return np.empty(0, dtype)


@njit_stable
def block_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """a buffer for the values of the largest block - the scratch of the nan
    variants, which filter the missing values out of a block into it"""
    return np.empty(largest, dtype)


def _group_drivers(
    name: str,
    reduce_group: Callable[..., None],
    scratch: ScratchFactory,
    ns_per_value: float,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """The sequential and the parallel driver of an operation that reduces the
    block of the values of every group to one value, under the contract of
    ``kernel.build``.

    A counting sort places the values of every group in a contiguous block
    (the order within a block is arbitrary), and ``reduce_group(g, a_sorted,
    counts, starts, out, fill_value, scratch, extra)`` reduces one block into
    ``out[g]`` - ``extra`` the arguments the operation has of its own in the
    one slot of the parallel driver: the tuple of them, the zero of an
    operation that has none.  ``scratch(largest, dtype)`` allocates what
    ``reduce_group`` needs beside the block, sized for the largest block it is
    going to see.

    The parallel driver cuts the *groups* into ranges: gate, counting sort and
    range cut are the shared setup of ``group_mt_setup``.  Every group
    belongs to exactly one range and every range has a scratch of its own, so
    no two threads touch one block, nothing is folded afterwards and the
    result is the sequential one bit for bit.  The scratch of a range is
    sized after the largest block of that range - summed over the ranges no
    more than the sequential path holds.
    """
    n_extras = len(func_extras(name))

    # the work of the sequential driver - the values placed in one block per
    # group, and ``reduce_group`` for every block - inlined into it by numba
    # before the typing: one body for the drivers of every number of
    # arguments, and no level of compiled calls of its own - such a level is
    # a library numba optimizes and compiles to machine code once more, with
    # every callee linked in.  ``n_groups`` is resolved here from
    # ``n_groups_requested`` (see ``kernel.build``)
    @njit_stable(name=f"{name}_reduce_groups", inline="always")
    def reduce_groups(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
    ) -> npt.NDArray[np.number]:
        n_groups = resolve_max_groups(group_idx, n_groups_requested)
        out = np.full(n_groups, fill_value, out_dtype)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        largest = 0
        for g in range(n_groups):
            largest = max(largest, counts[g])
        room = scratch(largest, a.dtype)
        for g in range(n_groups):
            reduce_group(g, a_sorted, counts, starts, out, fill_value, room, extra)
        return out

    # the sequential driver takes the arguments of the operation one by one,
    # by their number - its signature is the one thing that differs
    if n_extras == 0:

        def driver(
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            n_groups_requested: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            fill_value: float,
            skip_negative_idx: bool,
        ) -> npt.NDArray[np.number]:
            return reduce_groups(group_idx, a, n_groups_requested, out_dtype, fill_value, skip_negative_idx, 0)

    elif n_extras == 2:

        def driver(  # type: ignore[misc]
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            n_groups_requested: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            fill_value: float,
            skip_negative_idx: bool,
            first: ExtraValue,
            second: ExtraValue,
        ) -> npt.NDArray[np.number]:
            return reduce_groups(
                group_idx, a, n_groups_requested, out_dtype, fill_value, skip_negative_idx, (first, second)
            )

    else:  # pragma: no cover - no operation of this shape takes another number of them
        raise NotImplementedError(f"no driver for the {n_extras} arguments of {name}")

    driver = njit_stable(driver, name=f"{name}_driver")

    def mt_driver(
        n_threads: int,
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
        machine: MachineLimits,
        state_bytes: int,
    ) -> npt.NDArray[np.number]:
        # the number of the groups, resolved once for the setup and for the
        # sequential driver behind it - inlined (``count_groups``): in this
        # parallel function the compiler spreads its scan over the threads (5
        # million indices: 0.5 ms against 1.5 ms)
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx)
        setup = group_mt_setup(group_idx, a, n_groups, ns_per_value, n_threads, skip_negative_idx)
        if setup is None:
            # not worth a parallel region: the sequential driver, bit for
            # bit - called as the stub calls it, with the arguments of the
            # operation one by one out of their tuple (the branch is decided
            # when the driver is compiled, the zero of an operation without
            # one never reaches the unpacking)
            if n_extras == 0:
                return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx)
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, *extra)  # type: ignore[misc]
        # unpacked before the prange - a tuple that crosses the parallel
        # border trips numba's gufunc creation (parfor_lowering reads a .loc
        # of it that is not there)
        counts, starts, a_sorted, edges, largest = setup
        # the same seeding of the empty groups as the sequential driver gives
        # them
        out = np.full(counts.size, fill_value, out_dtype)
        rooms = [scratch(k, a.dtype) for k in largest]
        for c in nb.prange(largest.size):
            room = rooms[c]
            for g in range(edges[c], edges[c + 1]):
                reduce_group(g, a_sorted, counts, starts, out, fill_value, room, extra)
        return out

    return driver, njit_stable(mt_driver, name=f"{name}_mt_driver", parallel=True)


def group_driver_factories(
    name: str,
    reduce_group_factory: Callable[[bool], Callable[..., None]],
    scratch_factory: Callable[[bool], ScratchFactory],
    ns_per_value: float,
) -> tuple[Callable[[bool], Any], Callable[[bool, Any], Any]]:
    """The two factories ``build_custom_kernel`` asks for - the one of the
    sequential driver and the one of the parallel driver, by the nan variant -
    out of the ``reduce_group`` and the scratch of an operation (see
    ``_group_drivers``)."""

    @functools.cache
    def drivers(nans: bool) -> tuple[Callable[..., Any], Callable[..., Any]]:
        return _group_drivers(
            ("nan" if nans else "") + name, reduce_group_factory(nans), scratch_factory(nans), ns_per_value
        )

    return (lambda nans: drivers(nans)[0]), (lambda nans, driver: drivers(nans)[1])
