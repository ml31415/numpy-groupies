"""The operations that count the values of a group in a hash table: the number
of the distinct ones (``nunique``) and the most frequent one (``mode``).

The table of a group holds a number as it is, a string by its row in the
matrix of the code points of the strings.
"""

import functools
from collections.abc import Callable
from typing import Any, TypeAlias

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot, nan
from numpy_groupies.npg_numba.grouped.drivers import group_driver_factories
from numpy_groupies.npg_numba.hashing import hash_code_points, hash_value, make_position_multipliers, rows_equal
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.rules import rule_int64, rule_same
from numpy_groupies.npg_numba.ordering import count_code_points, is_less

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


def _read_value_type(dtype: nb.types.Type) -> nb.types.Type:
    """The numba type of one value, from the type of the values or of a dtype of them."""
    return getattr(dtype, "dtype", dtype)


def _is_string_type(dtype: nb.types.Type) -> bool:
    """Whether the numba type of the values (or of a dtype of them) is a string."""
    return isinstance(_read_value_type(dtype), nb.types.UnicodeCharSeq)


# the strings of a block: the table holds the row of a string in the matrix of
# the code points of the block and compares the rows; its slots come with the
# multipliers of the positions the rows are hashed with


@njit_stable
def _view_code_points(values: npt.NDArray[np.str_]) -> npt.NDArray[np.uint32]:
    """The strings as the rows of a matrix of their code points."""
    return values.view(np.uint32).reshape(values.shape[0], count_code_points(values))


@njit_stable
def _is_row_less(rows: npt.NDArray[np.uint32], first: int, second: int) -> bool:
    """Whether the string of one row comes before the one of another, by
    their code points as numpy orders strings."""
    for c in range(rows.shape[1]):
        if rows[first, c] != rows[second, c]:
            return bool(rows[first, c] < rows[second, c])
    return False


# inlined: as a compiled call, with the arrays of the table among its
# arguments, it took longer than the hash of a short string
@njit_stable(inline="always")
def _claim_row(
    rows: npt.NDArray[np.uint32],
    i: int,
    slot_rows: npt.NDArray[np.int64],
    multipliers: npt.NDArray[np.uint64],
    gens: npt.NDArray[np.int32],
    generation: int,
    mask: int,
) -> tuple[int, bool]:
    """The slot of the string of row ``i`` in the table of a group, and
    whether the string is new there: it claims an empty slot."""
    h = hash_code_points(rows, i, multipliers) & mask
    while True:
        if gens[h] != generation:
            gens[h] = generation
            slot_rows[h] = i
            return h, True
        if rows_equal(rows, slot_rows[h], i, rows.shape[1]):
            return h, False
        h = (h + 1) & mask


# the slots of a table: the values of numbers, or the rows of strings with the
# multipliers of their positions
Slots: TypeAlias = npt.NDArray[np.number] | tuple[npt.NDArray[np.int64], npt.NDArray[np.uint64]]


def _make_slots(capacity: int, dtype: np.dtype) -> Slots:
    """The slots of the table: the values of numbers; the rows of strings,
    with the multipliers of the positions of a string of the dtype.
    Implemented by the overload below."""
    raise NotImplementedError("the overload of _make_slots provides the implementation")


@register_overload(_make_slots)
def _make_slots_overload(capacity: Any, dtype: Any) -> Callable[..., Slots]:
    value_type = _read_value_type(dtype)
    if isinstance(value_type, nb.types.UnicodeCharSeq):
        width = value_type.count

        def make_rows(capacity: Any, dtype: Any) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint64]]:
            return np.empty(capacity, np.int64), make_position_multipliers(width)

        return make_rows

    def make_values(capacity: Any, dtype: Any) -> npt.NDArray[np.number]:
        return np.empty(capacity, dtype)

    return make_values


def _count_distinct(
    values: npt.NDArray[np.generic],
    begin: int,
    n: int,
    slots: Slots,
    gens: npt.NDArray[np.int32],
    generation: int,
    mask: int,
) -> tuple[int, bool]:
    """The number of distinct values of the block and whether it holds a nan.

    Open-addressing hash table; the group's generation marks slots in use, so
    no clearing between groups.  Nans are not counted.  Implemented by the
    overload below.
    """
    raise NotImplementedError("the overload of _count_distinct provides the implementation")


@register_overload(_count_distinct)
def _count_distinct_overload(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, generation: Any, mask: Any
) -> Callable[..., tuple[int, bool]]:
    return _count_distinct_strings if _is_string_type(values) else _count_distinct_numbers


def _count_distinct_strings(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, generation: Any, mask: Any
) -> tuple[int, bool]:
    """``_count_distinct`` of strings, which hold no nan."""
    rows = _view_code_points(values)
    slot_rows, multipliers = slots
    distinct = 0
    for i in range(begin, begin + n):
        _slot, is_new = _claim_row(rows, i, slot_rows, multipliers, gens, generation, mask)
        if is_new:
            distinct += 1
    return distinct, False


def _count_distinct_numbers(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, generation: Any, mask: Any
) -> tuple[int, bool]:
    """``_count_distinct`` of numbers, dates and durations."""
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
        table: tuple[Slots, npt.NDArray[np.int32]],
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
def _nunique_scratch(largest: int, dtype: np.dtype) -> tuple[Slots, npt.NDArray[np.int32]]:
    """The slots and generations of the table for blocks of up to ``largest`` values."""
    capacity = _table_capacity(largest)
    return _make_slots(capacity, dtype), np.full(capacity, -1, np.int32)


_nunique_driver_factory, _nunique_mt_driver_factory = group_driver_factories(
    "nunique", _nunique_reduce_group_factory, lambda nans: _nunique_scratch, NS_PER_VALUE_NUNIQUE
)


nunique_k = build_custom_kernel(
    "nunique",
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
    table: tuple[Slots, npt.NDArray[np.int32], npt.NDArray[np.int64]],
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
    best_count, best_value = _find_mode(a_sorted, starts[g], n, slots, gens, slot_counts, g, mask)
    if best_count > 0:
        out[g] = best_value


def _find_mode(
    values: npt.NDArray[np.generic],
    begin: int,
    n: int,
    slots: Slots,
    gens: npt.NDArray[np.int32],
    slot_counts: npt.NDArray[np.int64],
    generation: int,
    mask: int,
) -> tuple[int, Any]:
    """The highest count of a value of the block and the smallest value of
    that count; a count of 0 where the block holds nothing but missing
    values.  Implemented by the overload below."""
    raise NotImplementedError("the overload of _find_mode provides the implementation")


@register_overload(_find_mode)
def _find_mode_overload(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, slot_counts: Any, generation: Any, mask: Any
) -> Callable[..., tuple[int, Any]]:
    return _find_mode_of_strings if _is_string_type(values) else _find_mode_of_numbers


def _find_mode_of_strings(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, slot_counts: Any, generation: Any, mask: Any
) -> tuple[int, Any]:
    """``_find_mode`` of strings: a tie goes to the smaller row of code points."""
    rows = _view_code_points(values)
    slot_rows, multipliers = slots
    best_count = 0
    best = begin
    for i in range(begin, begin + n):
        h, is_new = _claim_row(rows, i, slot_rows, multipliers, gens, generation, mask)
        if is_new:
            slot_counts[h] = 1
        else:
            slot_counts[h] += 1
        seen = slot_counts[h]
        if seen > best_count or (seen == best_count and _is_row_less(rows, i, best)):
            best_count = seen
            best = i
    return best_count, values[best]


def _find_mode_of_numbers(
    values: Any, begin: Any, n: Any, slots: Any, gens: Any, slot_counts: Any, generation: Any, mask: Any
) -> tuple[int, Any]:
    """``_find_mode`` of numbers, dates and durations: missing values (nan,
    NaT) are in no selection."""
    best_count = 0
    best_value = values[begin]
    for i in range(begin, begin + n):
        v = values[i]
        if v != v:
            continue
        h = hash_value(v) & mask
        while True:
            if gens[h] != generation:
                gens[h] = generation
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
    return best_count, best_value


@njit_stable
def _mode_scratch(largest: int, dtype: np.dtype) -> tuple[Slots, npt.NDArray[np.int32], npt.NDArray[np.int64]]:
    """The table of nunique with a count beside every slot."""
    capacity = _table_capacity(largest)
    return _make_slots(capacity, dtype), np.full(capacity, -1, np.int32), np.empty(capacity, np.int64)


# the mode has no nan variant: the missing values are in no selection
_mode_driver_factory, _mode_mt_driver_factory = group_driver_factories(
    "mode", lambda nans: _mode_reduce_group, lambda nans: _mode_scratch, NS_PER_VALUE_MODE
)


mode_k = build_custom_kernel(
    "mode",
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
