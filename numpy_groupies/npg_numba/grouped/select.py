"""The selection inside a group of the placed values: the k-th value of a block
without ordering it, and the scans for its missing values.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.ordering import complex_less
from numpy_groupies.temporal import NAT_TICK


def _group_valid_plain(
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
def valid_nan_scan_factory(ticks: bool) -> Callable[..., int]:
    """copy the usable values of group g into buf, returning their number.

    The missing value of the numbers is the nan (not equal to itself), of a
    temporal input the NaT tick -2**63, an ordinary int64 among the others.
    The flag is a constant of the closure, so numba compiles the two branches
    apart and the one that does not belong to the call is not even typed.
    """

    @njit_stable(name=f"{'tick_' if ticks else ''}valid_nan")
    def valid_nan(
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

    return valid_nan


# partition passes per power of two of the block length, before the block is
# ordered instead - the quickselect is O(n) on average, the fallback keeps
# the worst case at O(n log n)
_SELECT_PASSES = 8


# the ranges up to this length are ordered by insertion instead of partitioned
_SELECT_INSERTION = 24
# the neighbours looked at to tell whether the values come in an order
_SELECT_PROBES = 32
# from this length on the pivot is the median of three medians
_SELECT_NINTHER = 128


@njit_stable
def _middle_of_three(x: Any, y: Any, z: Any) -> Any:
    """The median of three values, with the ordering of the package."""
    if complex_less(x, y):
        small, middle = x, y
    else:
        small, middle = y, x
    if complex_less(middle, z):
        return middle
    if complex_less(small, z):
        return z
    return small


def _select_kth(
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

    The partition is chosen by the values.  On values in no order the
    comparison with the pivot is a coin toss, and a branch on it is predicted
    wrong every other time: there every value is swapped to the border of the
    small ones and the border moves on by the outcome of the comparison (the
    Lomuto scheme without a branch on the values - 9ms against 30ms over 2
    million values in 1000 groups).  On values that mostly rise or mostly fall
    the comparison is predicted well, and the two pointers that swap only
    what stands on the wrong side (the Hoare scheme) leave most values where
    they are.  A few neighbours of the block tell the two apart, once for the
    whole call: the ranges it narrows down to are partitioned the same way.

    - A block that is ordered already is found in one pass, which ends at the
      first pair out of order - a few values into a block in no order.
    - The pivot is the median of three values at places drawn anew for every
      pass, and of three such medians in a long range: a pattern of the values
      (two rising runs, a rise and a fall) cannot hand it the same bad pivot
      pass after pass.  The draw is seeded by the length of the block and
      nothing else, so the answer of a call is the same every time.
    - Where few values are below the pivot, the ones equal to it are taken out
      in a pass of their own, so a block of many equal values ends.
    - A short range is ordered by insertion, and a block past the pass limit
      is ordered as a whole, so the worst case stays at O(n log n).

    Numba's ``np.partition`` would copy every block it is given and hand the
    copy back - the copy is not needed here, the block is a temporary.

    The values compare with ``complex_less``, the lexicographic order numpy
    uses for complex values; for the real dtypes the call is the plain
    comparison - the branch settles when the kernel is compiled.
    """
    is_ordered = True
    for i in range(lo + 1, hi):
        if complex_less(arr[i], arr[i - 1]):
            is_ordered = False
            break
    if is_ordered:
        # the value of the block
        in_place: np.number = arr[k]
        return in_place
    span = hi - lo
    # whether the values come in an order: the share of the neighbours that fall
    is_predictable = False
    if span > 2 * _SELECT_PROBES:
        step = span // _SELECT_PROBES
        falls = 0
        probes = 0
        for i in range(lo + 1, hi, step):
            falls += complex_less(arr[i], arr[i - 1])
            probes += 1
        is_predictable = falls * 8 <= probes or falls * 8 >= probes * 7
    limit = _SELECT_PASSES
    remaining = span
    while remaining > 1:
        remaining >>= 1
        limit += 4
    # the places of the pivot candidates: a linear congruential draw
    draw = span & 0x7FFFFFFF
    while span > _SELECT_INSERTION:
        limit -= 1
        if limit <= 0:
            # the fallback: order the range, take the element from there
            arr[lo:hi].sort()
            # the value of the block
            ordered: np.number = arr[k]
            return ordered
        draw = (draw * 1103515245 + 12345) & 0x7FFFFFFF
        first = lo + draw % span
        draw = (draw * 1103515245 + 12345) & 0x7FFFFFFF
        second = lo + draw % span
        draw = (draw * 1103515245 + 12345) & 0x7FFFFFFF
        third = lo + draw % span
        pivot = _middle_of_three(arr[first], arr[second], arr[third])
        if span > _SELECT_NINTHER:
            # two more medians of three, a third of the range and two thirds
            # of it behind the drawn places: neighbours would be of the same
            # rank where the values come in an order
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
        if is_predictable:
            # two pointers, swapping what stands on the wrong side
            i = lo - 1
            j = hi
            while True:
                i += 1
                while complex_less(arr[i], pivot):
                    i += 1
                j -= 1
                while complex_less(pivot, arr[j]):
                    j -= 1
                if i >= j:
                    break
                arr[i], arr[j] = arr[j], arr[i]
            # arr[lo..j] is at most the pivot, arr[j+1..hi-1] at least it - the
            # wanted element is in one of the two halves
            if k <= j:
                hi = j + 1
            else:
                lo = j + 1
            span = hi - lo
            continue
        # the values below the pivot to the front: arr[lo:store] is below it,
        # arr[store:hi] is not
        store = lo
        for i in range(lo, hi):
            v = arr[i]
            arr[i] = arr[store]
            arr[store] = v
            store += complex_less(v, pivot)
        if k < store:
            hi = store
            span = hi - lo
            continue
        if store - lo < span >> 3:
            # few values below the pivot: the ones equal to it may be many,
            # and they would stay in the range pass after pass - to the front
            # with them, they are in their place
            lo = store
            for i in range(lo, hi):
                v = arr[i]
                arr[i] = arr[store]
                arr[store] = v
                store += not complex_less(pivot, v)
            if k < store:
                # the value of the block: one of the values equal to the pivot
                equal: np.number = arr[k]
                return equal
        lo = store
        span = hi - lo
    # a short range: ordered by insertion
    for i in range(lo + 1, hi):
        v = arr[i]
        j = i - 1
        while j >= lo and complex_less(v, arr[j]):
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = v
    # the value of the block
    element: np.number = arr[k]
    return element


# ---------------------------------------------------------------------------
# the work one group of the placed values needs, at the module level - the
# sequential driver of an order statistic and its parallel driver call the
# ONE compiled body below.  Jitted, disk cached and shared by its callers,
# like ``complex_less``: numba cannot resolve an uncached callee from cached
# caller code.

# the same helpers serve the median and the quantile - one compiled artifact
# for both
valid_plain = njit_stable(_group_valid_plain)


# the nan scan of the numbers - the temporal one is the same scan with the
# NaT tick as the missing value (see ``valid_nan_scan_factory``)
@njit_stable(name="tick_holds_nat")
def holds_nat_tick(a_sorted: npt.NDArray[np.number], begin: int, m: int) -> bool:
    """Whether the block holds the NaT tick - the block is not ordered, so it is scanned."""
    for i in range(begin, begin + m):
        if a_sorted[i] == NAT_TICK:
            return True
    return False


valid_nan = valid_nan_scan_factory(False)
# the selection: one compiled artifact for the median, the quantile and both
# of their variants
select_value = njit_stable(_select_kth)
