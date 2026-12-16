"""The order inside a group of the placed values: the k-th value of a block
without ordering it, the whole block in order, and the scans for its missing
values.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.temporal import NAT_TICK


@njit_stable
def count_valid_plain(
    g: int,
    a_sorted: npt.NDArray[np.number],
    counts: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
) -> int:
    """the number of usable values of group g, 0 if a nan poisons the group.

    The values stay where they are - the block is contiguous already and the
    selection copies it anyway (copying here as well would write every value
    twice, 1.6ms per 500k); the nans are looked for in a loop, not with a
    temporary array per group.
    """
    begin: int = starts[g]
    size_g: int = counts[g]
    for i in range(size_g):
        v = a_sorted[begin + i]
        if v != v:
            return 0
    return size_g


@functools.lru_cache(maxsize=2)
def count_valid_nan_factory(ticks: bool) -> Callable[..., int]:
    """copy the usable values of group g into buf, returning their number.

    The missing value of the numbers is the nan (not equal to itself), of a
    temporal input the NaT tick -2**63, an ordinary int64 among the others.
    The flag is a constant of the closure, so numba compiles the two branches
    apart and the one that does not belong to the call is not even typed.
    """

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


# The two ways a block is put into order: the selection of the k-th value
# (the median, the quantile, the border of the topk) and the sort of all of
# its values.  A quicksort is a quickselect that goes on into both halves
# instead of one, so the two share their steps: the pivot, the partitions,
# the test for a block that is in order already, the insertion of a short
# range.  The values compare with ``is_less``, the lexicographic order numpy
# uses for complex values - for the real dtypes the call is the plain
# comparison, the branch settles when the kernel is compiled.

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

# the ranges a quicksort has open at most: the larger half waits, the smaller
# one is worked on, so the waiting ranges are fewer than the bits of a length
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
    """Whether the values of the block come in an order - mostly rising or
    mostly falling - by the share of a few neighbours that fall.

    On values in no order the comparison with a pivot is a coin toss, and a
    branch on it is predicted wrong every other time: there the partition
    without a branch on the values pays (``_partition_below``).  On values in
    an order the comparison is predicted well, and the partition that swaps
    only what stands on the wrong side (``_partition_hoare``) leaves most of
    them where they are.  Asked once for a block: the ranges it is cut into
    are partitioned the same way.
    """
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
    """The pivot of a range and the next state of the draw.

    The median of three values at places drawn anew for every pass, and of
    three such medians in a long range: a pattern of the values (two rising
    runs, a rise and a fall) cannot hand it the same bad pivot pass after
    pass.  The draw is a linear congruential one, seeded by the caller with
    the length of the block and nothing else, so the answer of a call is the
    same every time.
    """
    span = hi - lo
    draw = _next_draw(draw)
    first = lo + draw % span
    draw = _next_draw(draw)
    second = lo + draw % span
    draw = _next_draw(draw)
    third = lo + draw % span
    pivot = _middle_of_three(arr[first], arr[second], arr[third])
    if span > _NINTHER_SPAN:
        # two more medians of three, a third of the range and two thirds of it
        # behind the drawn places: neighbours would be of the same rank where
        # the values come in an order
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
    least it; ``j`` is handed back.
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
    """The values below the pivot to the front, without a branch on them.

    Every value is swapped to the border of the small ones, and the border
    moves on by the outcome of the comparison (the Lomuto scheme) - 9ms
    against 30ms over 2 million values in 1000 groups, where a branch on the
    comparison is predicted wrong every other time.  Afterwards
    ``arr[lo:store]`` is below the pivot and ``arr[store:hi]`` is not;
    ``store`` is handed back.
    """
    store = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[store]
        arr[store] = v
        store += is_less(v, pivot)
    return store


@njit_stable
def _gather_equal(arr: npt.NDArray[Any], lo: int, hi: int, pivot: Any) -> int:
    """The values equal to the pivot to the front of ``arr[lo:hi]``, which
    holds none below it - they are in their place.  Where they are many, a
    range would keep them pass after pass.  The end of them is handed back."""
    store = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[store]
        arr[store] = v
        store += not is_less(pivot, v)
    return store


@njit_stable
def _order_by_insertion(arr: npt.NDArray[Any], lo: int, hi: int) -> None:
    """A short range in order, by insertion."""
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
    """The k-th smallest of ``arr[lo:hi]``, the block reordered in place.

    A quickselect.  Afterwards no value in front of ``k`` is larger than the
    one at ``k`` and none behind it is smaller.  ``k`` is an index into ``arr``.
    The block holds no nan and no NaT - the callers take them out before, and
    with one of them among the values the answer means nothing.

    - A block that is ordered already is found in one pass.
    - A range is partitioned without a branch on its values, or with two
      pointers where they come in an order (``_is_block_predictable``).
    - Where few values are below the pivot, the ones equal to it are taken out
      in a pass of their own, so a block of many equal values ends.
    - A short range is ordered by insertion, and a block past its pass budget
      is ordered by the library sort, so the worst case stays at O(n log n).

    Numba's ``np.partition`` would copy every block it is given and hand the
    copy back - the copy is not needed here, the block is a temporary.
    """
    if _is_block_ordered(arr, lo, hi):
        # the value of the block
        in_place: np.number = arr[k]
        return in_place
    is_predictable = _is_block_predictable(arr, lo, hi)
    budget = _count_pass_budget(hi - lo)
    draw = (hi - lo) & _DRAW_MASK
    while hi - lo > _INSERTION_SPAN:
        budget -= 1
        if budget <= 0:
            # the fallback: order the range, take the element from there
            arr[lo:hi].sort()
            ordered: np.number = arr[k]
            return ordered
        pivot, draw = _draw_pivot(arr, lo, hi, draw)
        if is_predictable:
            # arr[lo..j] is at most the pivot, arr[j+1..hi-1] at least it - the
            # wanted element is in one of the two halves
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
            # few values below the pivot: the ones equal to it may be many
            equal_end = _gather_equal(arr, store, hi, pivot)
            if k < equal_end:
                # the value of the block: one of the values equal to the pivot
                equal: np.number = arr[k]
                return equal
            store = equal_end
        lo = store
    _order_by_insertion(arr, lo, hi)
    # the value of the block
    element: np.number = arr[k]
    return element


@njit_stable
def sort_block(arr: npt.NDArray[Any], lo: int, hi: int) -> int:
    """``arr[lo:hi]`` in ascending order, in place; the number of its values
    that are no nan handed back.

    The nans go to the end first - numpy orders them last, and with them out
    of the way every comparison is a plain one.  The rest is a quicksort of
    the steps the selection takes, going on into both halves: a block in
    order is found in one pass, a range is partitioned without a branch on its
    values or with two pointers where they come in an order, the values equal
    to the pivot are taken out where they are many, a short range is ordered
    by insertion and a range past its pass budget by the library sort.

    The library sort of numba is a quicksort with a branch on every
    comparison and a nan check in it: over blocks of 500 random values it
    took 25ms per 500 000 values, this one 10 to 14ms.

    The values that are no nan keep their order in the pass that puts the
    nans last; the nans themselves keep none - they are equal to nothing, and
    numpy promises no order of them either.  Complex values are ordered by
    ``is_less``, numpy's order of the values without a nan: a complex block
    that may hold one goes to the library sort instead, which orders the nans
    among themselves as numpy does (see ``ops.sorting``).
    """
    end = lo
    for i in range(lo, hi):
        v = arr[i]
        arr[i] = arr[end]
        arr[end] = v
        end += v == v
    hi = end
    n_values = hi - lo
    if n_values <= _INSERTION_SPAN:
        # a short block: ordered where it is, without the tests and the stack
        # a long one is worth
        _order_by_insertion(arr, lo, hi)
        return n_values
    if _is_block_ordered(arr, lo, hi):
        return n_values
    is_predictable = _is_block_predictable(arr, lo, hi)
    draw = n_values & _DRAW_MASK
    # the ranges that wait, with the pass budget they have left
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
            if is_predictable:
                left_end = _partition_hoare(arr, lo, hi, pivot) + 1
                right_start = left_end
            else:
                left_end = _partition_below(arr, lo, hi, pivot)
                right_start = left_end
                if left_end - lo < (hi - lo) >> _FEW_BELOW_SHIFT:
                    # few values below the pivot: the ones equal to it may be
                    # many, and they are in their place
                    right_start = _gather_equal(arr, left_end, hi, pivot)
            # the larger half waits, the smaller one is worked on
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


# ---------------------------------------------------------------------------
# the work one group of the placed values needs, at the module level - the
# sequential driver of an order statistic and its parallel driver call the
# ONE compiled body below.  Jitted, disk cached and shared by its callers,
# like ``is_less``: numba cannot resolve an uncached callee from cached
# caller code.


# the nan scan of the numbers - the temporal one is the same scan with the
# NaT tick as the missing value (see ``count_valid_nan_factory``)
@njit_stable
def has_nat_tick(a_sorted: npt.NDArray[np.number], begin: int, m: int) -> bool:
    """Whether the block holds the NaT tick - the block is not ordered, so it is scanned."""
    for i in range(begin, begin + m):
        if a_sorted[i] == NAT_TICK:
            return True
    return False
