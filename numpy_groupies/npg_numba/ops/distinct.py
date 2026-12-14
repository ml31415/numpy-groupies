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
from numpy_groupies.registry import FuncName
from numpy_groupies.typing import AResult

# the cost per value of the sequential kernels (see ``grouped.drivers``): the
# distinct count and the mode count their values in a hash table, no ordering
# needed
NS_PER_VALUE_NUNIQUE = 13.0
# the distinct count's table, with the counter and the tie-break besides
NS_PER_VALUE_MODE = 14.0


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
    """the number of distinct values of the block, and whether it holds a nan.

    Counted in a hash table with open addressing: a slot that holds the value
    already is a value seen before; the group's generation marks the slots in
    use, so the table needs no clearing between groups.  The nans are not
    counted - one value among themselves, added by the caller.
    """
    distinct = 0
    has_nan = False
    for i in range(begin, begin + n):
        v = values[i]
        if v != v:
            # val != val - the nan of a complex value in either part
            has_nan = True
            continue
        h = hash_value(v) & mask
        while True:
            if gens[h] != generation:
                # a free slot: the value is a new one
                gens[h] = generation
                slots[h] = v
                distinct += 1
                break
            if slots[h] == v:
                break  # a value seen before
            h = (h + 1) & mask
    return distinct, has_nan


@functools.lru_cache(maxsize=2)
def _nunique_reduce_group_factory(nans: bool) -> Callable[..., None]:
    """the number of the distinct values of one group of the placed values.

    ``table`` - the slots and their generations - is the hash table of the
    caller, one per parallel range: one thread writes into its own, none of
    another; the group index is the generation, so no clearing between
    groups.  The plain variant counts the nans of a group as one value, the
    nan variant leaves them out.
    """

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
        # this group's table holds only as many slots as it needs - the slots of
        # the other groups are not touched
        mask = 1
        while mask < 2 * n:
            mask *= 2
        mask -= 1
        slots, gens = table
        distinct, has_nan = _count_distinct(a_sorted, starts[g], n, slots, gens, g, mask)
        if has_nan and not nans:
            # the plain variant counts the nans of the group as one value
            distinct += 1
        elif nans and distinct == 0:
            # nothing but nans, which the nan variant leaves out: no value is
            # left, and the group keeps the fill value as an absent one does
            return
        out[g] = distinct

    return reduce_group


@njit_stable
def _table_capacity(n: int) -> int:
    """the slots for a block of ``n`` values - two per value, so the table is
    never more than half full and the probing stays short."""
    capacity = 1
    while capacity < 2 * n:
        capacity *= 2
    return capacity


@njit_stable
def _nunique_scratch(largest: int, dtype: np.dtype) -> tuple[npt.NDArray[np.number], npt.NDArray[np.int32]]:
    """the hash table of the distinct count, for blocks of up to ``largest``
    values: the slots of the values and the generation that says which group
    wrote a slot - scratch that every group clears by its generation."""
    capacity = _table_capacity(largest)
    return np.empty(capacity, dtype), np.full(capacity, -1, np.int32)


_nunique_driver_factory, _nunique_mt_driver_factory = group_driver_factories(
    "nunique", _nunique_reduce_group_factory, lambda nans: _nunique_scratch, NS_PER_VALUE_NUNIQUE
)


def _aggregate_with_numpy(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[Any],
    func: FuncName,
    size: Any,
    fill_value: Any,
    order: Any,
    dtype: Any,
    axis: Any,
    **kwargs: Any,
) -> AResult:
    """A column of strings: the hash of this module is compiled for numbers,
    so the numpy implementation counts the distinct strings and finds the
    most frequent one."""
    return aggregate_np(
        group_idx, a, func, size=size, fill_value=fill_value, order=order, dtype=dtype, axis=axis, **kwargs
    )


nunique_k = build_custom_kernel(
    "nunique",
    fallback=_aggregate_with_numpy,
    placeable=is_compiled_for,
    driver_factory=_nunique_driver_factory,
    mt_driver_factory=_nunique_mt_driver_factory,
    rule=rule_int64,
    fill_default=0,
    doc="Number of distinct values of every group",
)


# ---------------------------------------------------------------------------
# the most frequent value of every group - counted, not ordered: the
# distinct count's hash table with the counts kept and the best value tracked
# besides.  A tie hands the answer to the smallest of the highest-count
# values, the way ``scipy.stats.mode`` breaks one.  The missing values (nan,
# NaT, detected by ``val != val``) are in no selection; a group of nothing
# but them has no mode and keeps the fill value, and a temporal answer is a
# value of the input as given.
# ---------------------------------------------------------------------------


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
    """The most frequent value of one group of the placed values, into row ``g``.

    ``table`` - the slots, their generations and their counts - is the table
    of the caller, one per parallel range; the group index is the generation,
    so no clearing between groups - a stale slot is overwritten at the first
    touch.
    """
    n = counts[g]
    if n == 0:
        return  # untouched group, keeps the fill value
    slots, gens, slot_counts = table
    # the table of this group holds only as many slots as the group needs -
    # the slots of the other groups are not touched
    mask = 1
    while mask < 2 * n:
        mask *= 2
    mask -= 1
    best_count = 0
    best_value = a_sorted[starts[g]]
    for i in range(starts[g], starts[g] + n):
        v = a_sorted[i]
        if v != v:
            # the missing value of the numbers - in either part of a complex
            # value - and the NaT of the temporal ones: in no selection
            continue
        h = hash_value(v) & mask
        while True:
            if gens[h] != g:
                # a free slot: the value is a new one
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
        # a higher count takes over, an even count only for the smaller value
        # - the smallest of the most frequent ones wins.  An equal value
        # leaves the answer alone, so it stays the first of the equal ones
        # and a zero keeps its sign - the numpy backend's first of the
        # longest run agrees on that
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
    """the hash table of the mode: the one of the distinct count, with the
    count of every slot beside it"""
    capacity = _table_capacity(largest)
    return np.empty(capacity, dtype), np.full(capacity, -1, np.int32), np.empty(capacity, np.int64)


# the mode has no nan variant: the missing values are in no selection
_mode_driver_factory, _mode_mt_driver_factory = group_driver_factories(
    "mode", lambda nans: _mode_reduce_group, lambda nans: _mode_scratch, NS_PER_VALUE_MODE
)


mode_k = build_custom_kernel(
    "mode",
    fallback=_aggregate_with_numpy,
    placeable=is_compiled_for,
    driver_factory=_mode_driver_factory,
    mt_driver_factory=_mode_mt_driver_factory,
    rule=rule_same,
    fill_default=nan,
    nans=False,
    doc="The most frequent value of every group - the smallest of the values that share the highest count",
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "nunique": nunique_k,
    "mode": mode_k,
}
