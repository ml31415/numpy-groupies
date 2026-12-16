"""The operations that count the values of a group in a hash table: the number
of the distinct ones (``nunique``) and the most frequent one (``mode``).
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot, nan
from numpy_groupies.npg_numba.grouped.drivers import group_driver_factories
from numpy_groupies.npg_numba.hashing import hash_value
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.checks import is_compiled_for
from numpy_groupies.npg_numba.kernel.rules import rule_int64, rule_same
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.npg_numpy import aggregate as aggregate_np

# ns per value of the hash-table kernels (no ordering needed); mode keeps counts
# and a tie-break besides
NS_PER_VALUE_NUNIQUE = 13.0
NS_PER_VALUE_MODE = 14.0


@njit_stable
def _table_capacity(n: int) -> int:
    """Slots for ``n`` values: a power of two of at least 2n, so the table is
    never more than half full."""
    capacity = 1
    while capacity < 2 * n:
        capacity *= 2
    return capacity


@njit_stable
def _count_distinct(
    values: npt.NDArray[np.number],
    begin: int,
    n: int,
    slots: npt.NDArray[np.number],
    gens: npt.NDArray[np.int32],
    generation: int,
    mask: int,
) -> tuple[int, bool]:
    """The number of distinct values of the block and whether it holds a nan.

    Open-addressing hash table; the group's generation marks slots in use, so
    no clearing between groups.  Nans are not counted.
    """
    distinct = 0
    has_nan = False
    for i in range(begin, begin + n):
        v = values[i]
        if v != v:
            has_nan = True
            continue
        h = hash_value(v) & mask
        while True:
            if gens[h] != generation:
                gens[h] = generation
                slots[h] = v
                distinct += 1
                break
            if slots[h] == v:
                break
            h = (h + 1) & mask
    return distinct, has_nan


@functools.lru_cache(maxsize=2)
def _nunique_reduce_group_factory(nans: bool) -> Callable[..., None]:
    """The distinct count of one group; the plain variant counts the nans as
    one value, the nan variant leaves them out (a group of nothing else keeps
    the fill).  ``table`` is the caller's, one per parallel range."""

    @njit_stable(name=f"{'nan' if nans else ''}nunique_reduce_group")
    def reduce_group(
        g: int,
        a_sorted: npt.NDArray[np.number],
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        out: npt.NDArray[np.integer],
        fill_value: Any,
        table: tuple[npt.NDArray[np.number], npt.NDArray[np.int32]],
        extra: ExtraSlot,
    ) -> None:
        n = counts[g]
        if n == 0:
            return  # untouched group, keeps the fill value
        mask = _table_capacity(n) - 1
        slots, gens = table
        distinct, has_nan = _count_distinct(a_sorted, starts[g], n, slots, gens, g, mask)
        if has_nan and not nans:
            distinct += 1
        elif nans and distinct == 0:
            return
        out[g] = distinct

    return reduce_group


@njit_stable
def _nunique_scratch(largest: int, dtype: np.dtype) -> tuple[npt.NDArray[np.number], npt.NDArray[np.int32]]:
    """The slots and generations of the table for blocks of up to ``largest`` values."""
    capacity = _table_capacity(largest)
    return np.empty(capacity, dtype), np.full(capacity, -1, np.int32)


_nunique_driver_factory, _nunique_mt_driver_factory = group_driver_factories(
    "nunique", _nunique_reduce_group_factory, lambda nans: _nunique_scratch, NS_PER_VALUE_NUNIQUE
)


# a column of strings: the hash of this module is compiled for numbers, so the
# numpy implementation counts the distinct strings and finds the most frequent one
nunique_k = build_custom_kernel(
    "nunique",
    fallback=aggregate_np,
    placeable=is_compiled_for,
    driver_factory=_nunique_driver_factory,
    mt_driver_factory=_nunique_mt_driver_factory,
    rule=rule_int64,
    fill_default=0,
    doc="Number of distinct values of every group",
)


# ---------------------------------------------------------------------------
# mode: counted, not ordered - the hash table of nunique with counts and the
# best value tracked


@njit_stable
def _mode_reduce_group(
    g: int,
    a_sorted: npt.NDArray[np.number],
    counts: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    out: npt.NDArray[np.number],
    fill_value: Any,
    table: tuple[npt.NDArray[np.number], npt.NDArray[np.int32], npt.NDArray[np.int64]],
    extra: ExtraSlot,
) -> None:
    """The most frequent value of one group into ``out[g]``: a tie goes to the
    smallest value (as ``scipy.stats.mode``); missing values (nan, NaT) are in
    no selection, and a group of nothing else keeps the fill."""
    n = counts[g]
    if n == 0:
        return  # untouched group, keeps the fill value
    slots, gens, slot_counts = table
    mask = _table_capacity(n) - 1
    best_count = 0
    best_value = a_sorted[starts[g]]
    for i in range(starts[g], starts[g] + n):
        v = a_sorted[i]
        if v != v:
            continue
        h = hash_value(v) & mask
        while True:
            if gens[h] != g:
                gens[h] = g
                slots[h] = v
                slot_counts[h] = 1
                seen = 1
                break
            if slots[h] == v:
                slot_counts[h] += 1
                seen = slot_counts[h]
                break
            h = (h + 1) & mask
        # a higher count wins, an equal count only for the smaller value; an
        # equal value leaves the answer alone, so a zero keeps its sign
        if seen > best_count:
            best_count = seen
            if v != best_value:
                best_value = v
        elif seen == best_count and is_less(v, best_value):
            best_value = v
    if best_count > 0:
        out[g] = best_value


@njit_stable
def _mode_scratch(
    largest: int, dtype: np.dtype
) -> tuple[npt.NDArray[np.number], npt.NDArray[np.int32], npt.NDArray[np.int64]]:
    """The table of nunique with a count beside every slot."""
    capacity = _table_capacity(largest)
    return np.empty(capacity, dtype), np.full(capacity, -1, np.int32), np.empty(capacity, np.int64)


# the mode has no nan variant: the missing values are in no selection
_mode_driver_factory, _mode_mt_driver_factory = group_driver_factories(
    "mode", lambda nans: _mode_reduce_group, lambda nans: _mode_scratch, NS_PER_VALUE_MODE
)


mode_k = build_custom_kernel(
    "mode",
    fallback=aggregate_np,
    placeable=is_compiled_for,
    driver_factory=_mode_driver_factory,
    mt_driver_factory=_mode_mt_driver_factory,
    rule=rule_same,
    fill_default=nan,
    nans=False,
    doc="The most frequent value of every group - the smallest of the values that share the highest count",
)


KERNELS = {
    "nunique": nunique_k,
    "mode": mode_k,
}
