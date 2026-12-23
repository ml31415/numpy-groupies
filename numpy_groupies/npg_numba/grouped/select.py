"""The order inside a block of placed values: the k-th value without ordering
the block, the whole block in order, and the scans for missing values."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.ordering import holds_strings, is_less, is_missing
from numpy_groupies.temporal import NAT_TICK


@njit_stable
def count_valid_plain(
    g: int,
    a_sorted: npt.NDArray[np.number],
    counts: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
) -> int:
    """The number of usable values of group g, 0 if the block holds a nan.
    The block is scanned in place (a copy would write every value twice)."""
    begin: int = starts[g]
    size_g: int = counts[g]
    for i in range(size_g):
        v = a_sorted[begin + i]
        if v != v:
            return 0
    return size_g


@functools.lru_cache(maxsize=2)
def count_valid_nan_factory(ticks: bool) -> Callable[..., int]:
    """The scan that copies the usable values of group g into ``buf`` and
    returns their number; the missing value is the nan, or the NaT tick -2**63
    for ``ticks`` (a closure constant)."""

    @njit_stable(name=f"{'tick_' if ticks else ''}count_valid_nan")
    def count_valid_nan(
        g: int,
        a_sorted: npt.NDArray[np.number],
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        buf: npt.NDArray[np.number],
    ) -> int:
        begin: int = starts[g]
        size_g: int = counts[g]
        m = 0
        for i in range(size_g):
            v = a_sorted[begin + i]
            if ticks:
                if v != NAT_TICK:
                    buf[m] = v
                    m += 1
            else:
                if v == v:
                    buf[m] = v
                    m += 1
        return m

    return count_valid_nan


# select_value and sort_block share their steps (pivot, partitions, ordered-
# block test, insertion); values compare with ``is_less``, numpy's
# lexicographic complex order.

# partition passes of a block before a range of it is handed to the library
# sort instead: a base and a number per power of two of the block length - the
# quickselect is O(n) on average, the quicksort O(n log n), and the fallback
# keeps the worst case of both at O(n log n)
_PASS_BUDGET = 8
_PASSES_PER_DOUBLING = 4
# a block whose share of falls among the probed neighbours is at most one in
# this many, or at least all but one in this many, comes in an order
_ORDER_SHARE = 8
# a partition that leaves fewer than one in this many values below the pivot
# (a power of two, as a shift) gathers the values equal to it
_FEW_BELOW_SHIFT = 3
# the linear congruential draw of the pivot places, on 31 bits
_DRAW_MULTIPLIER = 1103515245
_DRAW_INCREMENT = 12345
_DRAW_MASK = 0x7FFFFFFF

# the ranges up to this length are ordered by insertion instead of partitioned
_INSERTION_SPAN = 24
# the neighbours looked at to tell whether the values come in an order
_ORDER_PROBES = 32
# from this length on the pivot is the median of three medians
_NINTHER_SPAN = 128

# at most this many ranges wait: the larger half waits, the smaller is worked on
_SORT_STACK = 64


@njit_stable
def _middle_of_three(x: Any, y: Any, z: Any) -> Any:
    """The median of three values, with the ordering of the package."""
    if is_less(x, y):
        small, middle = x, y
    else:
        small, middle = y, x
    if is_less(middle, z):
        return middle
    if is_less(small, z):
        return z
    return small


@njit_stable
def _is_block_ordered(arr: npt.NDArray[Any], lo: int, hi: int) -> bool:
    """Whether ``arr[lo:hi]`` is in order already - one pass, which ends at the
    first pair out of order, a few values into a block in no order."""
    for i in range(lo + 1, hi):
        if is_less(arr[i], arr[i - 1]):
            return False
    return True


@njit_stable
def _is_block_predictable(arr: npt.NDArray[Any], lo: int, hi: int) -> bool:
    """Whether the values come mostly rising or mostly falling (by the share
    of falls among a few neighbours).  Then Hoare partition keeps them in
    place; otherwise the branchless ``_partition_below``."""
    span = hi - lo
    if span <= 2 * _ORDER_PROBES:
        return False
    step = span // _ORDER_PROBES
    falls = 0
    probes = 0
    for i in range(lo + 1, hi, step):
        falls += is_less(arr[i], arr[i - 1])
        probes += 1
    return falls * _ORDER_SHARE <= probes or falls * _ORDER_SHARE >= probes * (_ORDER_SHARE - 1)


@njit_stable
def _should_use_hoare(arr: npt.NDArray[Any], lo: int, hi: int) -> bool:
    """Whether the ranges of the block are partitioned by ``_partition_hoare``,
    which moves only the values on the wrong side of the pivot: values that
    come mostly in an order, and strings, of which the branchless
    ``_partition_below`` would move every one with all its code points."""
    return holds_strings(arr) or _is_block_predictable(arr, lo, hi)


@njit_stable
def _count_pass_budget(span: int) -> int:
    """The partition passes a block of ``span`` values gets before a range of
    it is handed to the library sort."""
    budget = _PASS_BUDGET
    remaining = span
    while remaining > 1:
        remaining >>= 1
        budget += _PASSES_PER_DOUBLING
    return budget


@njit_stable
def _next_draw(draw: int) -> int:
    """The next state of the draw of the pivot places."""
    return (draw * _DRAW_MULTIPLIER + _DRAW_INCREMENT) & _DRAW_MASK


@njit_stable
def _draw_pivot(arr: npt.NDArray[Any], lo: int, hi: int, draw: int) -> tuple[Any, int]:
    """The pivot (median of three drawn places, of three such medians for
    long ranges) and the next draw (seeded by the block length, so a call is
    reproducible)."""
    span = hi - lo
    draw = _next_draw(draw)
    first = lo + draw % span
    draw = _next_draw(draw)
    second = lo + draw % span
    draw = _next_draw(draw)
    third = lo + draw % span
    pivot = _middle_of_three(arr[first], arr[second], arr[third])
    if span > _NINTHER_SPAN:
        # two more medians, a third and two thirds of the range further on
        third_of = span // 3
        other = _middle_of_three(
            arr[lo + (first - lo + third_of) % span],
            arr[lo + (second - lo + third_of) % span],
            arr[lo + (third - lo + third_of) % span],
        )
        another = _middle_of_three(
            arr[lo + (first - lo + 2 * third_of) % span],
            arr[lo + (second - lo + 2 * third_of) % span],
            arr[lo + (third - lo + 2 * third_of) % span],
        )
        pivot = _middle_of_three(pivot, other, another)
    return pivot, draw


@njit_stable
def _partition_hoare(arr: npt.NDArray[Any], lo: int, hi: int, pivot: Any) -> int:
    """Two pointers, swapping what stands on the wrong side of the pivot.

    Afterwards ``arr[lo:j+1]`` is at most the pivot and ``arr[j+1:hi]`` at
    least it; returns ``j``.
    """
    i = lo - 1
    j = hi
    while True:
        i += 1
        while is_less(arr[i], pivot):
            i += 1
        j -= 1
        while is_less(pivot, arr[j]):
            j -= 1
        if i >= j:
            return j
        arr[i], arr[j] = arr[j], arr[i]


@njit_stable
def _partition_below(arr: npt.NDArray[Any], lo: int, hi: int, pivot: Any) -> int:
    """Move the values below the pivot to the front without a branch on them
    (Lomuto; 9 against 30 ms over 2 million values in 1000 groups); returns
    the border."""
    store = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[store]
        arr[store] = v
        store += is_less(v, pivot)
    return store


@njit_stable
def _gather_equal(arr: npt.NDArray[Any], lo: int, hi: int, pivot: Any) -> int:
    """Move the values equal to the pivot to the front of ``arr[lo:hi]``
    (which holds none below it); returns their end."""
    store = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[store]
        arr[store] = v
        store += not is_less(pivot, v)
    return store


@njit_stable
def _order_by_insertion(arr: npt.NDArray[Any], lo: int, hi: int) -> None:
    """Order ``arr[lo:hi]`` in place by insertion."""
    for i in range(lo + 1, hi):
        v = arr[i]
        j = i - 1
        while j >= lo and is_less(v, arr[j]):
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = v


@njit_stable
def select_value(
    arr: npt.NDArray[np.number],
    lo: int,
    hi: int,
    k: int,
) -> np.number:
    """The k-th smallest of ``arr[lo:hi]`` (``k`` an index into ``arr``),
    reordering the block in place (quickselect).  No nan or NaT in the block.

    An ordered block takes one pass; short ranges use insertion; a block past
    its pass budget goes to the library sort.  numpy's ``np.partition`` would
    copy every block.
    """
    if _is_block_ordered(arr, lo, hi):
        in_place: np.number = arr[k]
        return in_place
    use_hoare = _should_use_hoare(arr, lo, hi)
    budget = _count_pass_budget(hi - lo)
    draw = (hi - lo) & _DRAW_MASK
    while hi - lo > _INSERTION_SPAN:
        budget -= 1
        if budget <= 0:
            arr[lo:hi].sort()
            ordered: np.number = arr[k]
            return ordered
        pivot, draw = _draw_pivot(arr, lo, hi, draw)
        if use_hoare:
            j = _partition_hoare(arr, lo, hi, pivot)
            if k <= j:
                hi = j + 1
            else:
                lo = j + 1
            continue
        store = _partition_below(arr, lo, hi, pivot)
        if k < store:
            hi = store
            continue
        if store - lo < (hi - lo) >> _FEW_BELOW_SHIFT:
            equal_end = _gather_equal(arr, store, hi, pivot)
            if k < equal_end:
                equal: np.number = arr[k]
                return equal
            store = equal_end
        lo = store
    _order_by_insertion(arr, lo, hi)
    element: np.number = arr[k]
    return element


@njit_stable
def sort_block(arr: npt.NDArray[Any], lo: int, hi: int) -> int:
    """Order ``arr[lo:hi]`` ascending in place, nans last (numpy's order);
    returns the number of non-nan values.

    Quicksort on the steps of ``select_value``; faster than numba's library
    sort (10-14 ms against 25 ms per 500,000 values).  Complex blocks that may
    hold a nan belong to the library sort, which orders the nans as numpy does.
    """
    end = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[end]
        arr[end] = v
        end += not is_missing(v)
    hi = end
    n_values = hi - lo
    if n_values <= _INSERTION_SPAN:
        _order_by_insertion(arr, lo, hi)
        return n_values
    if _is_block_ordered(arr, lo, hi):
        return n_values
    use_hoare = _should_use_hoare(arr, lo, hi)
    draw = n_values & _DRAW_MASK
    # the waiting ranges with their pass budget
    stack = np.empty((_SORT_STACK, 3), np.int64)
    stack[0, 0] = lo
    stack[0, 1] = hi
    stack[0, 2] = _count_pass_budget(n_values)
    top = 1
    while top > 0:
        top -= 1
        lo = stack[top, 0]
        hi = stack[top, 1]
        budget = stack[top, 2]
        while hi - lo > _INSERTION_SPAN:
            budget -= 1
            if budget <= 0:
                arr[lo:hi].sort()
                lo = hi
                break
            pivot, draw = _draw_pivot(arr, lo, hi, draw)
            if use_hoare:
                left_end = _partition_hoare(arr, lo, hi, pivot) + 1
                right_start = left_end
            else:
                left_end = _partition_below(arr, lo, hi, pivot)
                right_start = left_end
                if left_end - lo < (hi - lo) >> _FEW_BELOW_SHIFT:
                    right_start = _gather_equal(arr, left_end, hi, pivot)
            if left_end - lo < hi - right_start:
                stack[top, 0] = right_start
                stack[top, 1] = hi
                stack[top, 2] = budget
                hi = left_end
            else:
                stack[top, 0] = lo
                stack[top, 1] = left_end
                stack[top, 2] = budget
                lo = right_start
            top += 1
        _order_by_insertion(arr, lo, hi)
    return n_values


@njit_stable
def has_nat_tick(a_sorted: npt.NDArray[np.number], begin: int, m: int) -> bool:
    """Whether the block holds the NaT tick."""
    for i in range(begin, begin + m):
        if a_sorted[i] == NAT_TICK:
            return True
    return False
