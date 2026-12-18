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
from numpy_groupies.npg_numba.kernel.checks import read_itemsize, resolve_max_groups
from numpy_groupies.npg_numba.mt import MachineLimits
from numpy_groupies.validation import check_size_fits_memory, count_groups

# the scratch of a ``reduce_group``, by the size of the largest block and the
# dtype of the values: a buffer, or a few of them; the slots of the string
# tables of nunique and mode are a pair, the rows of the slots and the
# multipliers of the positions
Scratch: TypeAlias = npt.NDArray[np.number] | tuple[npt.NDArray[np.number] | tuple[npt.NDArray[np.number], ...], ...]
ScratchFactory: TypeAlias = Callable[[int, np.dtype], Scratch]


@njit_stable
def no_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """An empty scratch."""
    return np.empty(0, dtype)


@njit_stable
def block_scratch(largest: int, dtype: np.dtype) -> npt.NDArray[np.number]:
    """A buffer for the largest block: the scratch of the nan variants, which
    filter missing values into it."""
    return np.empty(largest, dtype)


def _group_drivers(
    name: str,
    reduce_group: Callable[..., None],
    scratch: ScratchFactory,
    ns_per_value: float,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """The sequential and the parallel driver of an operation that reduces the
    block of every group to one value.

    The values are placed group by group (counting sort).
    ``reduce_group(g, a_sorted, counts, starts, out, fill_value, scratch,
    extra)`` reduces block ``g`` into ``out[g]``; ``extra`` is the
    operation's own arguments as one tuple (0 if none), ``scratch(largest,
    dtype)`` allocates what it needs beside the block.  The parallel driver
    cuts the groups into ranges (``group_mt_setup``), one scratch per range,
    so nothing is folded and the result equals the sequential one bit for bit.
    ``ns_per_value`` is the cost per value of the sequential kernel (``NS_PER_VALUE_*`` in ``ops``),
    measured on the machine of docs/benchmarks.md; it enters the gate through the fixed cost of the
    parallel path.
    """
    n_extras = len(func_extras(name))

    # inlined so numba types one body for every number of arguments, without
    # a level of compiled calls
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
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        out = np.full(n_groups, fill_value, out_dtype)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        largest = 0
        for g in range(n_groups):
            largest = max(largest, counts[g])
        room = scratch(largest, a.dtype)
        for g in range(n_groups):
            reduce_group(g, a_sorted, counts, starts, out, fill_value, room, extra)
        return out

    # the sequential driver takes the operation's arguments one by one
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
        # count_groups is inlined here so prange spreads its scan (see
        # _count_groups_overload)
        if n_groups_requested >= 0:
            check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype))
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx, read_itemsize(out_dtype))
        setup = group_mt_setup(group_idx, a, n_groups, ns_per_value, n_threads, skip_negative_idx)
        if setup is None:
            # no parallel region worth it: the sequential driver, called as
            # the stub calls it
            if n_extras == 0:
                return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx)
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, *extra)  # type: ignore[misc]
        # unpacked before the prange: a tuple crossing the parallel border
        # trips numba's gufunc creation
        counts, starts, a_sorted, edges, largest = setup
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
    """The two factories ``build_custom_kernel`` asks for (sequential and
    parallel driver, by nan variant) from the ``reduce_group`` and scratch of
    an operation."""

    @functools.cache
    def drivers(nans: bool) -> tuple[Callable[..., Any], Callable[..., Any]]:
        return _group_drivers(
            ("nan" if nans else "") + name, reduce_group_factory(nans), scratch_factory(nans), ns_per_value
        )

    return (lambda nans: drivers(nans)[0]), (lambda nans, driver: drivers(nans)[1])
