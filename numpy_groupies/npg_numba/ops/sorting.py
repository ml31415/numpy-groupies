"""``sort`` orders the block of every group - with the quicksort of
``grouped.select``, which shares its steps with the selection - and scatters
the blocks back to the positions their group occupies in the input.  ``topk``
selects the k largest or smallest values of every group.
"""

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import nan
from numpy_groupies.npg_numba.grouped.place import group_mt_setup, place_values
from numpy_groupies.npg_numba.grouped.select import select_value, sort_block
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.checks import resolve_max_groups
from numpy_groupies.npg_numba.kernel.rules import rule_same
from numpy_groupies.npg_numba.mt import MachineLimits
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.validation import count_groups

# the cost per value of the sequential kernels (see ``grouped.drivers``): the
# sort measured 28 to 45ns a value on one thread, 100 000 to 2 million values
# in 100 to 10 000 groups.  The cautious side of that is the smaller cost: it
# keeps a call sequential the longer
NS_PER_VALUE_SORT = 30.0
# the topk's selection, with the gathering of the values better than the
# border: measured like the selection alone
NS_PER_VALUE_TOPK = 8.0


# the blocks this short are ordered by insertion where they are, without the
# call of ``sort_block``: the groups of a sort are mostly short ones, and at
# five values a group the call and its tests cost more than the ordering
# (100 000 groups: 7ms against 10ms).  The limit is the one of the block of a
# group, measured as such; ``sort_block`` orders the ranges it cuts a long
# block into by insertion from a shorter length on, the one of the selection
_INSERTION_SORT_LIMIT = 32


@njit_stable
def _order_by_nan_insertion(a_sorted: npt.NDArray[np.number], begin: int, size_g: int) -> None:
    """A short block in order where it is, the nans last: a nan shifts right
    and stops only in front of another nan, so the nans keep the order of the
    input.  The nan is compared in place - no pass of its own, no call per
    comparison."""
    for i in range(1, size_g):
        v = a_sorted[begin + i]
        j = i - 1
        while j >= 0:
            w = a_sorted[begin + j]
            if v != v:
                before = False
            elif w != w:
                before = True
            else:
                before = v < w
            if not before:
                break
            a_sorted[begin + j + 1] = a_sorted[begin + j]
            j -= 1
        a_sorted[begin + j + 1] = v


@njit_stable
def _count_ahead_of_nans(a_sorted: npt.NDArray[np.number], begin: int, size_g: int) -> int:
    """The values of an ordered block ahead of its nans."""
    m = size_g
    while m > 0 and a_sorted[begin + m - 1] != a_sorted[begin + m - 1]:
        m -= 1
    return m


@njit_stable
def _order_block(a_sorted: npt.NDArray[np.number], begin: int, size_g: int, reverse: bool) -> npt.NDArray[np.number]:
    """order one group-block of the flat array, descending if ``reverse``.

    ``size_g`` is at least two.  The block is ordered ascending with a nan
    last, as numpy orders it - a short one by insertion where it is, a long
    one by ``sort_block``.  ``reverse`` therefore cannot turn the whole block
    around: only the ordered values ahead of the nans are flipped, which keeps
    the descending order exact - negation is not order reversing for the
    integral dtypes, which is why the python twins invert bitwise or flip the
    group's run instead.

    Complex values go to the library sort: numpy orders the ones with a nan
    among themselves - a nan in the real part behind one in the imaginary
    part - and so does the library sort of numba.
    """
    if isinstance(a_sorted[begin], (complex, np.complex64)):
        a_sorted[begin : begin + size_g].sort()
        m = _count_ahead_of_nans(a_sorted, begin, size_g)
    elif size_g <= _INSERTION_SORT_LIMIT:
        _order_by_nan_insertion(a_sorted, begin, size_g)
        m = _count_ahead_of_nans(a_sorted, begin, size_g)
    else:
        m = sort_block(a_sorted, begin, begin + size_g)
    if reverse:
        lo, hi = begin, begin + m - 1
        while lo < hi:
            v = a_sorted[lo]
            a_sorted[lo] = a_sorted[hi]
            a_sorted[hi] = v
            lo += 1
            hi -= 1
    return a_sorted


def _sort_blocks(
    a_sorted: npt.NDArray[np.number],
    counts: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    reverse: bool,
) -> None:
    """order the values inside every group-block, the singletons left alone.

    ``_order_block`` of one group does not look at the block of another one,
    so the parallel driver of the sort walks the ranges over this - no fold,
    no lock, the blocks it writes are disjoint by construction.
    """
    for g in range(len(counts)):
        if counts[g] > 1:
            _order_block(a_sorted, starts[g], counts[g], reverse)


def _fill_row(out: npt.NDArray[Any], i: int, fill_value: Any) -> None:
    """Write the fill value into the row of a skipped negative index."""
    out[i] = fill_value


@register_overload(_fill_row)
def _fill_row_overload(out: Any, i: Any, fill_value: Any) -> Any:
    """The fill of a row of the sort, of the dtype of the answer: a column of
    strings takes an empty string where the fill is a number - the default
    fill of a kernel called from jitted code, which no string row is filled
    with (the kernel called by its name refuses a negative index)."""
    if isinstance(out.dtype, nb.types.UnicodeCharSeq) and not isinstance(
        fill_value, (nb.types.UnicodeType, nb.types.UnicodeCharSeq, nb.types.StringLiteral)
    ):

        def fill_string(out: Any, i: Any, fill_value: Any) -> None:
            out[i] = ""

        return fill_string

    def fill(out: Any, i: Any, fill_value: Any) -> None:
        out[i] = fill_value

    return fill


def _sort_scatter(
    group_idx: npt.NDArray[np.integer],
    a_sorted: npt.NDArray[np.number],
    starts: npt.NDArray[np.int64],
    out: npt.NDArray[np.number],
    fill_value: Any,
) -> None:
    """write the ordered blocks back to the positions their group occupies in
    the input - the j-th value of a group goes to its j-th appearance, the
    fill value to the position of a skipped negative index"""
    cursor = starts.copy()
    for i in range(len(group_idx)):
        g = group_idx[i]
        if g < 0:
            _fill_row(out, i, fill_value)
            continue
        out[i] = a_sorted[cursor[g]]
        cursor[g] += 1


def _sort_driver_factory(nans: bool) -> Callable[..., npt.NDArray[np.number]]:
    # the ordering and the scatter are the sort's own blocks - the counting
    # sort is the shared one of the module
    _blocks = njit_stable(_sort_blocks)
    _scatter = njit_stable(_sort_scatter)

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        reverse: bool,
    ) -> npt.NDArray[np.number]:
        # sort emits one value per input item, so the group count is of no
        # use here, and the fill value only to the rows of a skipped negative
        # index
        n_groups = resolve_max_groups(group_idx, n_groups_requested)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        _blocks(a_sorted, counts, starts, reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out, fill_value)
        return out

    return njit_stable(driver, name=f"{'nan' if nans else ''}sort_driver")


def _sort_mt_driver_factory(
    nans: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The parallel driver of the sort: the blocks cut into ranges.

    The ordering of the blocks is what the sort spends most of its time on,
    and the block of one group is nowhere near the block of the next one, so
    the ranges need neither a fold nor a lock.  The scatter that writes the
    ordered blocks back to the positions their group occupies in the input
    stays single threaded: it walks the input in order and moves a cursor per
    group, which two threads cannot share without a per-range cursor per
    group.
    """
    _scatter = njit_stable(_sort_scatter)

    def mt_driver(
        n_threads: int,
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: bool,
        machine: MachineLimits,
        state_bytes: int,
    ) -> npt.NDArray[np.number]:
        # the one argument of the sort, in the slot of the parallel driver
        reverse = extra
        # the number of the groups, resolved once for the setup and for the
        # sequential driver behind it
        # the count of the groups is inlined (``count_groups``): in this
        # parallel function the compiler spreads its scan over the threads (5
        # million indices: 0.5 ms against 1.5 ms)
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx)
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_SORT, n_threads, skip_negative_idx)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, reverse)
        # unpacked before the prange - see the note in _group_drivers
        counts, starts, a_sorted, edges, _ = setup
        for c in nb.prange(edges.size - 1):
            for g in range(edges[c], edges[c + 1]):
                # the same step the sequential loop runs, on the block of a
                # group no other thread has touched
                if counts[g] > 1:
                    _order_block(a_sorted, starts[g], counts[g], reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out, fill_value)
        return out

    return njit_stable(mt_driver, name=f"{'nan' if nans else ''}sort_mt_driver", parallel=True)


sort_k = build_custom_kernel(
    "sort",
    driver_factory=_sort_driver_factory,
    mt_driver_factory=_sort_mt_driver_factory,
    rule=rule_same,
    nans=False,
    nton=True,
    doc="Values of every group in ascending, or with reverse=True in descending order",
)


# ---------------------------------------------------------------------------
# the k largest (or the k smallest) values of every group
#
# Selected, not ordered: the quickselect of the module names a border, the
# values better than it are gathered, the order of the few that are left is
# set afterwards.  The missing values are in no selection - the nan and the
# NaT tick compare neither way, so they are pushed to the end of the block
# before the selection runs; a selection over them would name a border that
# is no border at all.
# ---------------------------------------------------------------------------


@njit_stable(name="compact_valid_numbers")
def _compact_valid(block: npt.NDArray[np.number], begin: int, m: int) -> int:
    """The values of the block that are no missing value, pushed to its front;
    their number handed back.  The write index never runs ahead of the read
    index, so no unread value is overwritten.  A NaT is a missing value like
    a nan: ``v == v`` is false for both.
    """
    good = 0
    for i in range(begin, begin + m):
        v = block[i]
        if v == v:
            block[begin + good] = v
            good += 1
    return good


@njit_stable
def _rank_order(values: npt.NDArray[np.number], g: int, k: int, largest: int) -> None:
    """The k values of the row in the order of their rank - largest first when
    ``largest`` is true, smallest otherwise.  The row holds no missing value:
    the selection took them out before.

    The few values - the default is five - are ordered in place by insertion;
    a row longer than ``_INSERTION_SORT_LIMIT`` goes through ``sort_block`` in
    a buffer of its own, where a buffer and a call are worth it.  A complex
    row is ordered by ``is_less`` on both ways, numpy's order of the values
    that hold no nan.
    """
    if k < 2:
        return
    if k > _INSERTION_SORT_LIMIT:
        row = np.empty(k, values.dtype)
        row[:] = values[g, :k]
        sort_block(row, 0, k)
        if largest != 0:
            lo, hi = 0, k - 1
            while lo < hi:
                v = row[lo]
                row[lo] = row[hi]
                row[hi] = v
                lo += 1
                hi -= 1
        values[g, :k] = row
        return
    for i in range(1, k):
        v = values[g, i]
        j = i - 1
        while j >= 0:
            w = values[g, j]
            # the order of the package: the larger value comes first
            before = is_less(w, v) if largest != 0 else is_less(v, w)
            if not before:
                break
            values[g, j + 1] = w
            j -= 1
        values[g, j + 1] = v


@njit_stable
def _topk_group(
    block: npt.NDArray[np.number],
    begin: int,
    m: int,
    out: npt.NDArray[np.number],
    g: int,
    k: int,
    largest: int,
) -> None:
    """The k largest (or smallest) values of the block, into the row ``g``.

    The border of the selection is the k-th value of the group in rank order:
    the (m-k)-th one when the largest are wanted, the (k-1)-th when the
    smallest are.  The values better than the border are the answer, the
    places they leave are filled with the border itself - the group holds
    enough, the border being its k-th value.
    """
    if m == 0:
        return
    if m <= k:
        # every value of the group fits: the row holds them all, ordered
        for i in range(m):
            out[g, i] = block[begin + i]
        _rank_order(out, g, m, largest)
        return
    if largest != 0:
        border_index = begin + m - k
    else:
        border_index = begin + k - 1
    border = select_value(block, begin, begin + m, border_index)
    found = 0
    for i in range(begin, begin + m):
        v = block[i]
        if largest != 0:
            better = is_less(border, v)
        else:
            better = is_less(v, border)
        if better:
            out[g, found] = v
            found += 1
    # the places the better values leave: the border itself
    i = found
    while i < k:
        out[g, i] = border
        i += 1
    _rank_order(out, g, k, largest)


def _topk_driver_factory(nans: bool) -> Callable[..., npt.NDArray[np.number]]:
    """The compiled driver of the topk: the values placed in their blocks, the
    missing values pushed to the block's end, the k wanted ones selected out
    of what is left."""

    compact = _compact_valid

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        k: int,
        largest: bool,
    ) -> npt.NDArray[np.number]:
        n_groups = resolve_max_groups(group_idx, n_groups_requested)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        out = np.full((n_groups, k), fill_value, out_dtype)
        if k == 0:
            # no value is wanted: the answer is a matrix of no columns
            return out
        for g in range(n_groups):
            if counts[g] > 0:
                m = compact(a_sorted, starts[g], counts[g])
                if m > 0:
                    _topk_group(a_sorted, starts[g], m, out, g, k, largest)
        return out

    return njit_stable(driver, name="topk_driver")


def _topk_mt_driver_factory(
    nans: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The parallel driver of the topk: the blocks cut into ranges, one group
    per range - no fold, no lock, the answer of the sequential path bit for
    bit."""

    compact = _compact_valid

    def mt_driver(
        n_threads: int,
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: tuple[int, bool],
        machine: MachineLimits,
        state_bytes: int,
    ) -> npt.NDArray[np.number]:
        k, largest = extra
        # the number of the groups, resolved once for the setup and for the
        # sequential driver behind it
        # the count of the groups is inlined (``count_groups``): in this
        # parallel function the compiler spreads its scan over the threads (5
        # million indices: 0.5 ms against 1.5 ms)
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx)
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_TOPK, n_threads, skip_negative_idx)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, k, largest)
        # unpacked before the prange - see the note in _group_drivers
        counts, starts, a_sorted, edges, _ = setup
        out = np.full((counts.size, k), fill_value, out_dtype)
        if k == 0:
            return out
        for c in nb.prange(edges.size - 1):
            for g in range(edges[c], edges[c + 1]):
                # the sequential loop's step, on the block of a group no
                # other thread has touched
                if counts[g] > 0:
                    m = compact(a_sorted, starts[g], counts[g])
                    if m > 0:
                        _topk_group(a_sorted, starts[g], m, out, g, k, largest)
        return out

    return njit_stable(mt_driver, name="topk_mt_driver", parallel=True)


topk_k = build_custom_kernel(
    "topk",
    driver_factory=_topk_driver_factory,
    mt_driver_factory=_topk_mt_driver_factory,
    rule=rule_same,
    fill_default=nan,
    nans=False,
    doc="The k largest, or with largest=False the k smallest, values of every group",
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "sort": sort_k,
    "topk": topk_k,
}
