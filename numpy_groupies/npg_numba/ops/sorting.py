"""``sort`` orders the block of every group - by insertion sort while the block
is small, by ``np.sort`` beyond that - and scatters the blocks back to the
positions their group occupies in the input.  ``topk`` selects the k largest
or smallest values of every group.
"""

import functools
from collections.abc import Callable

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import nan
from numpy_groupies.npg_numba.grouped.place import group_mt_setup, place_values
from numpy_groupies.npg_numba.grouped.select import select_value
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.checks import resolve_max_groups
from numpy_groupies.npg_numba.kernel.rules import rule_int64, rule_same
from numpy_groupies.npg_numba.ordering import complex_less
from numpy_groupies.temporal import NAT_TICK

# the cost per value of the sequential kernels (see ``grouped.drivers``)
NS_PER_VALUE_SORT = 68.0
# the topk's selection, with the gathering of the values better than the
# border: measured like the selection alone
NS_PER_VALUE_TOPK = 8.0


# blocks this small are ordered by insertion sort in the flat array, larger
# ones by ``np.sort``: the array view ``arr.sort()`` builds per group costs
# more than the ordering does once the groups are tiny.  Measured with numba
# 0.68 on 500k float64 values ordered group by group: insertion sort is
# eleven times faster at one value per group, five times at five, still a
# tenth ahead at fifty; from a hundred values upwards the library sort wins,
# by half at a hundred, six times at a thousand - the limit stays well below
# that crossover
_INSERTION_SORT_LIMIT = 32


@njit_stable
def _order_block(a_sorted: npt.NDArray[np.number], begin: int, size_g: int, reverse: bool) -> npt.NDArray[np.number]:
    """order one group-block of the flat array, descending if ``reverse``.

    ``size_g`` is at least two.  Small blocks walk into place where they are,
    beyond that ``np.sort`` of a view is the cheaper of the two (see
    ``_INSERTION_SORT_LIMIT``).  Both passes order ascending and leave a nan
    last: the library sort because that is what numpy does, the insertion pass
    because it shifts a nan right and stops only in front of another nan,
    keeping the nans in input order.  Complex values never take the insertion
    pass - numpy compares them partially, a pass that has to decide every
    pair cannot order that.

    ``reverse`` therefore cannot turn the whole block around - only the
    ordered prefix is flipped, which keeps the descending order exact:
    negation is not order reversing for the integral dtypes, which is why the
    python twins invert bitwise or flip the group's run instead.
    """
    if size_g <= _INSERTION_SORT_LIMIT and not isinstance(a_sorted[begin], (complex, np.complex64)):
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
    else:
        a_sorted[begin : begin + size_g].sort()
    if reverse:
        m = size_g
        while m > 0 and a_sorted[begin + m - 1] != a_sorted[begin + m - 1]:
            m -= 1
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


def _sort_scatter(
    group_idx: npt.NDArray[np.integer],
    a_sorted: npt.NDArray[np.number],
    starts: npt.NDArray[np.int64],
    out: npt.NDArray[np.number],
) -> None:
    """write the ordered blocks back to the positions their group occupies in
    the input - the j-th value of a group goes to its j-th appearance"""
    cursor = starts.copy()
    for i in range(len(group_idx)):
        g = group_idx[i]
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
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        reverse: bool,
    ) -> npt.NDArray[np.number]:
        # sort emits one value per input item, so neither the group count nor
        # the fill value is of any use here
        size = resolve_max_groups(group_idx, size_arg)
        counts, starts, a_sorted = place_values(group_idx, a, size)
        _blocks(a_sorted, counts, starts, reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out)
        return out

    return njit_stable(driver, name=f"{'nan' if nans else ''}sort_driver")


def _sort_mt_driver_factory(
    nans: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The parallel passes of the sort: the blocks cut into ranges.

    The ordering of the blocks is what the sort spends most of its time on,
    and the block of one group is nowhere near the block of the next one, so
    the ranges need neither a fold nor a lock.  The scatter that writes the
    ordered blocks back to the positions their group occupies in the input
    stays single threaded: it walks the input in order and moves a cursor per
    group, which two threads cannot share without a per-range cursor per
    group.
    """
    _scatter = njit_stable(_sort_scatter)

    def mt_passes(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        reverse: bool,
        n_threads: int,
        cache_limit: int = 0,
        state_bytes: int = 8,
    ) -> npt.NDArray[np.number]:
        # the number of the groups, resolved once for the setup and for the
        # sequential driver behind it
        # the scan for the largest index is written out here and not asked of
        # ``resolve_max_groups``: in this parallel function the compiler spreads
        # it over the threads (5 million indices: 0.5 ms against 1.5 ms)
        n_groups = size_arg if size_arg >= 0 else np.max(group_idx) + 1
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_SORT, n_threads)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, reverse)
        # unpacked before the prange - see the note in _group_drivers
        counts, starts, a_sorted, edges, _ = setup
        for c in nb.prange(edges.size - 1):
            for g in range(edges[c], edges[c + 1]):
                # the same step the sequential loop runs, on the block of a
                # group no other thread has touched
                if counts[g] > 1:
                    _order_block(a_sorted, starts[g], counts[g], reverse)
        out = np.empty(group_idx.size, out_dtype)
        _scatter(group_idx, a_sorted, starts, out)
        return out

    return njit_stable(mt_passes, name=f"{'nan' if nans else ''}sort_mt_passes", parallel=True)


sort = build_custom_kernel(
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


@functools.lru_cache(maxsize=2)
def _compact_valid_factory(ticks: bool) -> Callable[..., int]:
    """The values of the block that are no missing value, pushed to its front;
    their number handed back.  The write index never runs ahead of the read
    index, so no unread value is overwritten.

    Numbers and ticks need two bodies: a comparison of a tick with a number
    is no comparison numba has; the closure flag is a compile-time constant,
    so the branch that does not belong to the call is not even typed.
    """

    if ticks:

        @njit_stable(name="compact_valid_ticks")
        def compact_valid(block: npt.NDArray[np.number], begin: int, m: int) -> int:
            good = 0
            for i in range(begin, begin + m):
                v = block[i]
                if v != NAT_TICK:
                    block[begin + good] = v
                    good += 1
            return good

    else:

        @njit_stable(name="compact_valid_numbers")
        def compact_valid(block: npt.NDArray[np.number], begin: int, m: int) -> int:
            good = 0
            for i in range(begin, begin + m):
                v = block[i]
                if v == v:
                    block[begin + good] = v
                    good += 1
            return good

    return compact_valid


@njit_stable
def _rank_order(values: npt.NDArray[np.number], g: int, k: int, largest: int) -> None:
    """The k values of the row in the order of their rank - largest first when
    ``largest`` is true, smallest otherwise.  The few values are ordered in
    place; a row of a hundred values and more goes through the library sort.
    """
    if k < 2:
        return
    if k > _INSERTION_SORT_LIMIT:
        # the library sort of a matrix row is a sort of a copy - the slice of
        # a two dimensional array is a copy in numba - so the values are
        # sorted in a buffer of their own
        row = np.empty(k, values.dtype)
        row[:] = values[g, :k]
        row.sort()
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
            before = complex_less(w, v) if largest != 0 else complex_less(v, w)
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
            better = complex_less(border, v)
        else:
            better = complex_less(v, border)
        if better:
            out[g, found] = v
            found += 1
    # the places the better values leave: the border itself
    i = found
    while i < k:
        out[g, i] = border
        i += 1
    _rank_order(out, g, k, largest)


def _topk_driver_factory(ticks: bool) -> Callable[..., npt.NDArray[np.number]]:
    """The compiled driver of the topk: the values placed in their blocks, the
    missing values pushed to the block's end, the k wanted ones selected out
    of what is left."""

    compact = _compact_valid_factory(ticks)

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        k: int,
        largest: bool,
    ) -> npt.NDArray[np.number]:
        size = resolve_max_groups(group_idx, size_arg)
        counts, starts, a_sorted = place_values(group_idx, a, size)
        out = np.full((size, k), fill_value, out_dtype)
        if k == 0:
            # no value is wanted: the answer is a matrix of no columns
            return out
        for g in range(size):
            if counts[g] > 0:
                m = compact(a_sorted, starts[g], counts[g])
                if m > 0:
                    _topk_group(a_sorted, starts[g], m, out, g, k, largest)
        return out

    return njit_stable(driver, name=f"{'tick_' if ticks else ''}topk_driver")


def _topk_mt_driver_factory(
    ticks: bool, driver: Callable[..., npt.NDArray[np.number]]
) -> Callable[..., npt.NDArray[np.number]]:
    """The parallel passes of the topk: the blocks cut into ranges, one group
    per range - no fold, no lock, the answer of the sequential path bit for
    bit."""

    compact = _compact_valid_factory(ticks)

    def mt_passes(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        extra: tuple[int, bool],
        n_threads: int,
        cache_limit: int = 0,
        state_bytes: int = 8,
    ) -> npt.NDArray[np.number]:
        k, largest = extra
        # the number of the groups, resolved once for the setup and for the
        # sequential driver behind it
        # the scan for the largest index is written out here and not asked of
        # ``resolve_max_groups``: in this parallel function the compiler spreads
        # it over the threads (5 million indices: 0.5 ms against 1.5 ms)
        n_groups = size_arg if size_arg >= 0 else np.max(group_idx) + 1
        setup = group_mt_setup(group_idx, a, n_groups, NS_PER_VALUE_TOPK, n_threads)
        if setup is None:
            return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, k, largest)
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

    return njit_stable(mt_passes, name=f"{'tick_' if ticks else ''}topk_mt_passes", parallel=True)


topk = build_custom_kernel(
    "topk",
    driver_factory=lambda nans: _topk_driver_factory(False),
    mt_driver_factory=lambda nans, driver: _topk_mt_driver_factory(False, driver),
    rule=rule_same,
    fill_default=nan,
    nans=False,
    doc="The k largest, or with largest=False the k smallest, values of every group",
)

# the topk of the ticks of a temporal input - the same selection on the
# int64 ticks, where the NaT is the smallest tick of all
tick_topk = build_custom_kernel(
    "tick_topk",
    driver_factory=lambda nans: _topk_driver_factory(True),
    mt_driver_factory=lambda nans, driver: _topk_mt_driver_factory(True, driver),
    rule=rule_int64,
    fill_default=0,
    nans=False,
    doc="The k largest, or with largest=False the k smallest, ticks of every group",
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "sort": sort,
    "topk": topk,
}
