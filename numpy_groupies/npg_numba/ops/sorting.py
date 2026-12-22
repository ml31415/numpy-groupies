"""``sort`` orders the block of every group (the quicksort of
``grouped.select``) and scatters it back to the positions of its group;
``topk`` selects the k largest or smallest values of every group.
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
from numpy_groupies.npg_numba.kernel.checks import read_itemsize, resolve_max_groups
from numpy_groupies.npg_numba.kernel.rules import rule_same
from numpy_groupies.npg_numba.mt import MachineLimits
from numpy_groupies.npg_numba.ordering import is_less, is_missing
from numpy_groupies.validation import check_size_fits_memory, count_groups

# ns per value of the sequential sort, measured 28-45 on one thread (100,000 to
# 2 million values in 100 to 10,000 groups); the lower end keeps calls
# sequential longer
NS_PER_VALUE_SORT = 30.0
# topk: the selection plus gathering, measured like the selection alone
NS_PER_VALUE_TOPK = 8.0


# blocks up to this length are ordered by insertion in place: at five values a
# group the sort_block call costs more (100,000 groups: 7 ms against 10 ms)
_INSERTION_SORT_LIMIT = 32


@njit_stable
def _order_by_nan_insertion(a_sorted: npt.NDArray[np.number], begin: int, size_g: int) -> None:
    """Order a short block in place by insertion, the nans last in their input
    order; the nan is compared inline, without a pass or a call of its own."""
    for i in range(1, size_g):
        v = a_sorted[begin + i]
        j = i - 1
        while j >= 0:
            w = a_sorted[begin + j]
            if is_missing(v):
                before = False
            elif is_missing(w):
                before = True
            else:
                before = is_less(v, w)
            if not before:
                break
            a_sorted[begin + j + 1] = a_sorted[begin + j]
            j -= 1
        a_sorted[begin + j + 1] = v


@njit_stable
def _count_ahead_of_nans(a_sorted: npt.NDArray[np.number], begin: int, size_g: int) -> int:
    """The values of an ordered block ahead of its nans."""
    m = size_g
    while m > 0 and is_missing(a_sorted[begin + m - 1]):
        m -= 1
    return m


@njit_stable
def _reverse_block(arr: npt.NDArray[Any], lo: int, hi: int) -> None:
    """``arr[lo:hi]`` reversed in place."""
    hi -= 1
    while lo < hi:
        v = arr[lo]
        arr[lo] = arr[hi]
        arr[hi] = v
        lo += 1
        hi -= 1


@njit_stable
def _order_block(a_sorted: npt.NDArray[np.number], begin: int, size_g: int, reverse: bool) -> npt.NDArray[np.number]:
    """``a_sorted``, with ``a_sorted[begin:begin+size_g]`` ordered in place ascending (descending with
    ``reverse``), nans last; ``size_g`` >= 2.

    Short blocks by insertion, long ones by ``sort_block``, complex ones by
    the library sort (it orders nans as numpy does).  ``reverse`` flips only
    the values ahead of the nans: negation does not reverse the order of
    integers.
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
        _reverse_block(a_sorted, begin, begin + m)
    return a_sorted


def _sort_blocks(
    a_sorted: npt.NDArray[np.number],
    counts: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    reverse: bool,
) -> None:
    """Order every block of more than one value; the blocks are disjoint, so
    the parallel driver walks ranges over them without lock or fold."""
    for g in range(len(counts)):
        if counts[g] > 1:
            _order_block(a_sorted, starts[g], counts[g], reverse)


def _fill_row(out: npt.NDArray[Any], i: int, fill_value: Any) -> None:
    """Write the fill value into the row of a skipped negative index."""
    out[i] = fill_value


@register_overload(_fill_row)
def _fill_row_overload(out: Any, i: Any, fill_value: Any) -> Any:
    """The fill of a skipped row; a string column takes "" for a numeric fill
    (the default of a kernel called from jitted code)."""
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
    """Write the ordered blocks back: the j-th value of a group to its j-th
    position in the input, the fill to a skipped row."""
    cursor = starts.copy()
    for i in range(len(group_idx)):
        g = group_idx[i]
        if g < 0:
            _fill_row(out, i, fill_value)
            continue
        out[i] = a_sorted[cursor[g]]
        cursor[g] += 1


def _sort_driver_factory(nans: bool) -> Callable[..., npt.NDArray[np.number]]:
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
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        _blocks(a_sorted, counts, starts, reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out, fill_value)
        return out

    # (sort has no nan variant)
    return njit_stable(driver, name="sort_driver")


def _sort_mt_driver_factory(
    nans: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The sort over ranges of groups: no fold, no lock.  The scatter back to
    input positions stays single threaded (it moves one cursor per group)."""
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
        reverse = extra
        # count_groups is inlined here so prange spreads its scan (see
        # _count_groups_overload)
        if n_groups_requested >= 0:
            check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype))
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx, read_itemsize(out_dtype))
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_SORT, n_threads, skip_negative_idx)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, reverse)
        # unpacked before the prange (see group_mt_setup)
        counts, starts, a_sorted, edges, _ = setup
        for c in nb.prange(edges.size - 1):
            for g in range(edges[c], edges[c + 1]):
                if counts[g] > 1:
                    _order_block(a_sorted, starts[g], counts[g], reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out, fill_value)
        return out

    return njit_stable(mt_driver, name="sort_mt_driver", parallel=True)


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
# topk: the border is the k-th value (select_value), the better values are
# gathered, the few left are ordered.  Missing values go to the end first: they
# compare neither way and would name a false border.


@njit_stable
def _compact_valid(block: npt.NDArray[np.number], begin: int, m: int) -> int:
    """Push the non-missing values of the block to its front; returns their
    count (NaT and nan fail ``v == v``)."""
    good = 0
    for i in range(begin, begin + m):
        v = block[i]
        if not is_missing(v):
            block[begin + good] = v
            good += 1
    return good


@njit_stable
def _rank_order(values: npt.NDArray[np.number], g: int, k: int, largest: bool) -> None:
    """Order the k values of row ``g`` by rank (largest first if ``largest``);
    no missing values left.  Insertion up to ``_INSERTION_SORT_LIMIT``, else
    ``sort_block`` in a buffer."""
    if k < 2:
        return
    if k > _INSERTION_SORT_LIMIT:
        row = np.empty(k, values.dtype)
        row[:] = values[g, :k]
        sort_block(row, 0, k)
        if largest:
            _reverse_block(row, 0, k)
        values[g, :k] = row
        return
    for i in range(1, k):
        v = values[g, i]
        j = i - 1
        while j >= 0:
            w = values[g, j]
            before = is_less(w, v) if largest else is_less(v, w)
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
    largest: bool,
) -> None:
    """The k best values of the block into row ``g``: those better than the
    k-th value (the border) plus the border for the places left."""
    if m == 0:
        return
    if m <= k:
        for i in range(m):
            out[g, i] = block[begin + i]
        _rank_order(out, g, m, largest)
        return
    if largest:
        border_index = begin + m - k
    else:
        border_index = begin + k - 1
    border = select_value(block, begin, begin + m, border_index)
    found = 0
    for i in range(begin, begin + m):
        v = block[i]
        if largest:
            better = is_less(border, v)
        else:
            better = is_less(v, border)
        if better:
            out[g, found] = v
            found += 1
    i = found
    while i < k:
        out[g, i] = border
        i += 1
    _rank_order(out, g, k, largest)


def _topk_driver_factory(nans: bool) -> Callable[..., npt.NDArray[np.number]]:
    """The sequential driver of the topk."""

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
        # (a row of k values a group)
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype) * k)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        out = np.full((n_groups, k), fill_value, out_dtype)
        if k == 0:
            return out
        for g in range(n_groups):
            if counts[g] > 0:
                m = _compact_valid(a_sorted, starts[g], counts[g])
                if m > 0:
                    _topk_group(a_sorted, starts[g], m, out, g, k, largest)
        return out

    return njit_stable(driver, name="topk_driver")


def _topk_mt_driver_factory(
    nans: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The topk over ranges of groups: no fold, no lock."""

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
        # count_groups is inlined here so prange spreads its scan (see
        # _count_groups_overload)
        if n_groups_requested >= 0:
            check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype) * k)
        n_groups = (
            n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx, read_itemsize(out_dtype) * k)
        )
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_TOPK, n_threads, skip_negative_idx)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, k, largest)
        # unpacked before the prange (see group_mt_setup)
        counts, starts, a_sorted, edges, _ = setup
        out = np.full((counts.size, k), fill_value, out_dtype)
        if k == 0:
            return out
        for c in nb.prange(edges.size - 1):
            for g in range(edges[c], edges[c + 1]):
                if counts[g] > 0:
                    m = _compact_valid(a_sorted, starts[g], counts[g])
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


KERNELS = {
    "sort": sort_k,
    "topk": topk_k,
}
