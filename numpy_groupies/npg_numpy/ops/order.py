"""The order statistics of the numpy implementation: ``median``, ``quantile`` and
``percentile``, and their exact forms on the ticks of temporal values.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import nan_of
from numpy_groupies.functions import QUANTILE_METHODS
from numpy_groupies.npg_numpy.steps import group_order
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.typing import AScalar

# the quantile interpolations between the two values it falls between, under
# the names numpy uses for them
_QUANTILE_METHODS = QUANTILE_METHODS


def median_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.inexact]:
    """
    Aggregate operation of the median within each group.

    An order statistic: the values are gathered group by group and the middle
    of each group is *selected* via partition (O(n) on average) instead of
    sorting the values within the groups.

    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    median_op(group_idx, a, np.max(group_idx) + 1)
    >>> array([0. , 8. , 4.5, 3. , 0. , 0. , 0. , 7.5, 0. ])
    """
    if group_idx.size == 0:
        return np.full(size, fill_value, dtype=dtype or np.result_type(a, np.float64))
    # every group's values in one contiguous block - any argsort kind works,
    # the median is insensitive to the order of equal group labels
    order = group_order(group_idx, a)
    group_idx_srt, a_srt = order.group_idx, order.values
    starts, counts = order.starts, order.counts
    mids = counts // 2
    odd = counts % 2 == 1

    # one kth is enough: partition places the kth element at its sorted
    # position and leaves the rest unsorted, so the lower middle of an even
    # group is the max of the part before it (np.partition orders complex
    # values lexicographically, so the dtype is kept); two kths nest the
    # selections, 10.1ms against 3.6ms for 1000 groups
    vals = np.empty(starts.size, dtype=np.result_type(a_srt, np.float64))
    # the two middles add in float64 for integral input: their own dtype
    # overflows (int8 100 + 100) and bool adds as or - np.median promotes first
    promote = np.issubdtype(a_srt.dtype, np.integer) or np.issubdtype(a_srt.dtype, np.bool_)
    for grp in range(starts.size):
        start, mid = starts[grp], mids[grp]
        part = np.partition(a_srt[start : start + counts[grp]], mid)
        if odd[grp]:
            vals[grp] = part[mid]
        elif promote:
            vals[grp] = (part[:mid].max().astype(np.float64) + part[mid]) / 2
        else:
            vals[grp] = (part[:mid].max() + part[mid]) / 2
    if np.issubdtype(a_srt.dtype, np.inexact):
        # like np.median, any nan poisons its whole group - partition does not
        # order nans, so a per-group reduction finds them, and the poison is
        # shaped like the result (a plain nan would leave a complex part at 0)
        nan_groups = np.logical_or.reduceat(np.isnan(a_srt), starts)
        vals[nan_groups] = nan_of(vals.dtype)

    ret = np.full(size, fill_value, dtype=dtype or vals.dtype)
    ret[group_idx_srt[starts]] = vals
    return ret


def _interpolate(lower: Any, upper: Any, gamma: float) -> Any:
    """The value a fraction ``gamma`` of the way from ``lower`` to ``upper``,
    the way numpy's own ``_lerp`` takes it: grown from the lower value below a
    half, shrunk from the upper one from a half on - so that the answer is the
    upper value at a gamma of one.  Two floats further apart than the largest
    float, or an infinite one, overflow their difference: their weighted sum
    does not, and it is the infinite one where one is (numpy answers a nan for
    the quantile between a number and an infinity).  The numba backend and the
    pure python one interpolate the same way.  The caller ignores the overflow
    of the difference, which is the case taken care of here."""
    diff = upper - lower
    if not np.isfinite(diff):
        return lower * (1.0 - gamma) + upper * gamma
    if gamma < 0.5:
        return lower + diff * gamma
    return upper - diff * (1.0 - gamma)


def quantile_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
    q: float = 0.5,
    method: str = "linear",
) -> npt.NDArray[np.inexact]:
    """
    The quantile of the values within each group.

    An order statistic like the median: the values are gathered group by group
    and the wanted quantile is *selected* via partition (O(n) on average)
    instead of sorting the values within the groups, interpolated between its
    two neighbours as numpy does it.

    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    quantile_op(group_idx, a, np.max(group_idx) + 1, q=0.5)
    >>> array([0. , 8. , 4.5, 3. , 0. , 0. , 0. , 7.5, 0. ])
    """
    if method not in _QUANTILE_METHODS:
        raise ValueError(f"unknown interpolation method '{method}' - use one of {sorted(_QUANTILE_METHODS)}")
    if not 0.0 <= q <= 1.0:
        raise ValueError("Quantiles must be in the range [0, 1]")
    if group_idx.size == 0:
        return np.full(size, fill_value, dtype=dtype or np.result_type(a, np.float64))
    # every group's values in one contiguous block - any argsort kind works,
    # the quantile is insensitive to the order of equal group labels
    order = group_order(group_idx, a)
    group_idx_srt, a_srt = order.group_idx, order.values
    starts, counts = order.starts, order.counts

    vals = np.empty(starts.size, dtype=np.result_type(a_srt, np.float64))
    # the two neighbours of integral input are taken as python integers: their
    # sum and their difference are exact then, where their own dtype wraps
    # (int8 100 + 100, int64 max - min) and a bool adds as an or
    promote = np.issubdtype(a_srt.dtype, np.integer) or np.issubdtype(a_srt.dtype, np.bool_)
    # the difference of two neighbours may overflow - the interpolation takes
    # care of it, once per call and not once per group
    with np.errstate(over="ignore", invalid="ignore"):
        for grp in range(starts.size):
            start, count = starts[grp], counts[grp]
            # the virtual index of the quantile, in fractions of the way from
            # 0 to n - 1 of the sorted group
            pos = q * (count - 1)
            if method == "nearest":
                # numpy rounds the index to the nearest element, halves to even
                # (np.round), and takes that element as it is
                index = min(int(np.round(pos)), count - 1)
                part = np.partition(a_srt[start : start + count], index)
                vals[grp] = part[index]
                continue
            lower_index = int(np.floor(pos))
            upper_index = int(np.ceil(pos))
            # the element at upper_index lands sorted, the ones before it stay
            # unsorted - their max is the one below (np.partition orders complex
            # values lexicographically, so the dtype is kept)
            part = np.partition(a_srt[start : start + count], upper_index)
            upper = part[upper_index]
            if lower_index == upper_index:
                # the quantile is one of the values of the group - the middle of
                # it and itself would double it first, which wraps an integer,
                # overflows the largest float and makes a True a half
                vals[grp] = upper
                continue
            if promote:
                lower = int(part[:upper_index].max())
                upper = int(upper)
            else:
                lower = part[:upper_index].max()
            gamma = 0.5 if method == "midpoint" else pos - lower_index
            if method == "lower":
                vals[grp] = lower
            elif method == "higher":
                vals[grp] = upper
            elif promote and gamma == 0.5:
                # the middle of two integers: their exact sum, rounded once
                vals[grp] = (lower + upper) / 2
            else:
                vals[grp] = _interpolate(lower, upper, gamma)
    if np.issubdtype(a_srt.dtype, np.inexact):
        # like np.quantile, any nan poisons its whole group - partition does
        # not order nans, so a per-group reduction finds them, and the poison
        # is shaped like the result (a plain nan would leave a complex part at 0)
        nan_groups = np.logical_or.reduceat(np.isnan(a_srt), starts)
        vals[nan_groups] = nan_of(vals.dtype)

    ret = np.full(size, fill_value, dtype=dtype or vals.dtype)
    ret[group_idx_srt[starts]] = vals
    return ret


def percentile_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
    q: float = 50.0,
    method: str = "linear",
) -> npt.NDArray[np.inexact]:
    """The percentile of the values within each group - the quantile in percent."""
    if not 0.0 <= q <= 100.0:
        raise ValueError("Percentiles must be in the range [0, 100]")
    return quantile_op(group_idx, a, size, fill_value, dtype=dtype, q=q / 100.0, method=method)


# ---------------------------------------------------------------------------
# the order statistics of the ticks of a temporal input
#
# computed on the int64 ticks, and exactly: the middle of an even group
# averages its two middles as python integers, where a float64 would round
# the answer off the tick grid, and the quantile scales a tick difference by
# a fraction - a product no int64 arithmetic holds


def _round_half_even(total: int, count: int) -> int:
    """The exact integer division of ``total`` by ``count``, half to even."""
    q, r = divmod(total, count)
    if 2 * r > count or (2 * r == count and q % 2 == 1):
        q += 1
    return q


def _temporal_group_quantile(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_tick: int,
    q: float,
    method: str = "linear",
) -> npt.NDArray[np.int64]:
    """The quantile of the ticks of every group, tick for tick like numpy:
    the difference of the two neighbours scaled by the fraction, the product
    truncated towards zero like numpy's multiplication of a duration and a
    float (the two branches of its ``_lerp``) - below a half the answer grows
    from the lower neighbour, from a half on it shrinks from the upper one.
    """
    order = np.argsort(group_idx, kind="stable")
    values = ticks[order]
    counts = np.bincount(group_idx, minlength=size)
    starts = np.zeros(size, dtype=np.intp)
    np.cumsum(counts[:-1], out=starts[1:])
    ret = np.full(size, NAT_TICK, dtype=np.int64)
    if method not in _QUANTILE_METHODS:
        raise ValueError(f"unknown interpolation method '{method}' - use one of {sorted(_QUANTILE_METHODS)}")
    for grp in np.flatnonzero(counts):
        count = int(counts[grp])
        block = values[starts[grp] : starts[grp] + count]
        position = q * (count - 1)
        low = min(int(np.floor(position)), count - 1)
        high = min(int(np.ceil(position)), count - 1)
        if method == "nearest":
            # numpy rounds the position half to even and takes that element
            index = min(int(np.round(position)), count - 1)
            ret[grp] = np.partition(block, index)[index]
            continue
        if method == "lower":
            ret[grp] = np.partition(block, low)[low]
            continue
        if method == "higher":
            ret[grp] = np.partition(block, high)[high]
            continue
        # the two neighbours it falls between: the midpoint takes their mean,
        # the fraction of a half in numpy's interpolation
        gamma = 0.5 if method == "midpoint" else position - low
        if low == high:
            ret[grp] = np.partition(block, high)[high]
            continue
        # the element at the upper index lands sorted, the ones before it
        # stay unsorted - their largest is the one below
        part = np.partition(block, high)
        difference = int(part[high]) - int(part[:high].max())
        if gamma < 0.5:
            # the product truncates towards zero, like numpy's duration
            # times float
            ret[grp] = int(part[:high].max()) + int(np.float64(difference) * np.float64(gamma))
        else:
            ret[grp] = int(part[high]) - int(np.float64(difference) * np.float64(1 - gamma))
    ret[counts == 0] = fill_tick
    return ret


def _temporal_group_median(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_tick: int,
) -> npt.NDArray[np.int64]:
    """The median of the ticks of every group, exact: the two middles of an
    even group add up as python integers and round half to even, so even
    ticks at the edges of int64 cannot wrap the sum.
    """
    order = np.argsort(group_idx, kind="stable")
    values = ticks[order]
    counts = np.bincount(group_idx, minlength=size)
    starts = np.zeros(size, dtype=np.intp)
    np.cumsum(counts[:-1], out=starts[1:])
    ret = np.full(size, NAT_TICK, dtype=np.int64)
    for grp in np.flatnonzero(counts):
        count = int(counts[grp])
        part = np.partition(values[starts[grp] : starts[grp] + count], count // 2)
        if count % 2 == 1:
            ret[grp] = part[count // 2]
        else:
            ret[grp] = _round_half_even(int(part[: count // 2].max()) + int(part[count // 2]), 2)
    ret[counts == 0] = fill_tick
    return ret


def temporal_median(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_value: int | None = None,
    dtype: npt.DTypeLike | None = None,
    nan: bool = False,
    **kwargs: object,
) -> npt.NDArray[np.int64]:
    """The exact median of the ticks, behind the signature the temporal
    wrapper calls with.  The nan form drops the rows of the NaT ticks before
    the selection, like the nan median of the numba backend does inside its
    kernel; the answer is a tick, and the median takes none.
    """
    fill_tick = NAT_TICK if fill_value is None else int(fill_value)
    if nan:
        good = ticks != NAT_TICK
        if not good.all():
            group_idx, ticks = group_idx[good], ticks[good]
    return _temporal_group_median(group_idx, ticks, size, fill_tick)


def temporal_quantile(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_tick: int,
    fraction: float,
    method: str = "linear",
) -> npt.NDArray[np.int64]:
    """The quantile of the ticks, behind the signature the temporal wrapper
    calls with - the interpolation scales a tick difference by a fraction, a
    product no int64 arithmetic holds, the way numpy runs it on the durations
    of the values.
    """
    return _temporal_group_quantile(group_idx, ticks, size, fill_tick, fraction, method)


# the operations of the module by the name of their function: the table the
# backend is put together from
OPS = {
    "median": median_op,
    "quantile": quantile_op,
    "percentile": percentile_op,
}
