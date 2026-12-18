"""The order statistics of the numpy implementation: ``median``, ``quantile`` and
``percentile``, and their exact forms on the ticks of temporal values.
"""

import numpy as np
import numpy.typing as npt

from numpy_groupies.exact import divide_towards_zero, interpolate_ticks
from numpy_groupies.fills import nan_of
from numpy_groupies.interpolation import interpolate
from numpy_groupies.npg_numpy.steps import gather_groups
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import check_quantile_arguments


def median_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.inexact]:
    """The median of every group, by a partition per group (no sort); a nan poisons its group."""
    if group_idx.size == 0:
        return np.full(size, fill_value, dtype=dtype or np.result_type(a, np.float64))
    order = gather_groups(group_idx, a)
    group_idx_srt, a_srt = order.group_idx, order.values
    starts, counts = order.starts, order.counts
    mids = counts // 2
    odd = counts % 2 == 1

    # one partition is enough: the lower middle of an even group is the max of the part before it
    vals = np.empty(starts.size, dtype=np.result_type(a_srt, np.float64))
    for grp in range(starts.size):
        start, mid = starts[grp], mids[grp]
        part = np.partition(a_srt[start : start + counts[grp]], mid)
        if odd[grp]:
            vals[grp] = part[mid]
        else:
            # the middle of the two middles, exact for integers (``interpolation``)
            vals[grp] = interpolate(part[:mid].max(), part[mid], 0.5)
    if np.issubdtype(a_srt.dtype, np.inexact):
        # a nan poisons its group, shaped like the answer (a complex nan in both parts)
        nan_groups = np.logical_or.reduceat(np.isnan(a_srt), starts)
        vals[nan_groups] = nan_of(vals.dtype)

    ret = np.full(size, fill_value, dtype=dtype or vals.dtype)
    ret[group_idx_srt[starts]] = vals
    return ret


def quantile_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
    q: float = 0.5,
    method: str = "linear",
) -> npt.NDArray[np.inexact]:
    """The quantile of every group, by a partition per group, interpolated as numpy does; a nan poisons its group."""
    check_quantile_arguments("quantile", q, method)
    if group_idx.size == 0:
        return np.full(size, fill_value, dtype=dtype or np.result_type(a, np.float64))
    order = gather_groups(group_idx, a)
    group_idx_srt, a_srt = order.group_idx, order.values
    starts, counts = order.starts, order.counts

    vals = np.empty(starts.size, dtype=np.result_type(a_srt, np.float64))
    for grp in range(starts.size):
        start, count = starts[grp], counts[grp]
        pos = q * (count - 1)
        if method == "nearest":
            # numpy rounds the index half to even
            index = min(int(np.round(pos)), count - 1)
            part = np.partition(a_srt[start : start + count], index)
            vals[grp] = part[index]
            continue
        lower_index = int(np.floor(pos))
        upper_index = int(np.ceil(pos))
        # the element at upper_index lands sorted; the max of the part before it is the one below
        part = np.partition(a_srt[start : start + count], upper_index)
        upper = part[upper_index]
        if lower_index == upper_index:
            # a value of the group as it is: interpolating it with itself would wrap or overflow
            vals[grp] = upper
            continue
        lower = part[:upper_index].max()
        if method == "lower":
            vals[grp] = lower
        elif method == "higher":
            vals[grp] = upper
        else:
            # exact for integers (``interpolation``)
            vals[grp] = interpolate(lower, upper, 0.5 if method == "midpoint" else pos - lower_index)
    if np.issubdtype(a_srt.dtype, np.inexact):
        # a nan poisons its group, shaped like the answer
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
    """The percentile of every group: the quantile with ``q`` in percent."""
    check_quantile_arguments("percentile", q, method)
    return quantile_op(group_idx, a, size, fill_value, dtype=dtype, q=q / 100.0, method=method)


# tick versions: exact on int64 ticks


def _gather_ticks(
    group_idx: npt.NDArray[np.integer], ticks: npt.NDArray[np.int64], size: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """The ticks ordered by group, the count of every group and the start of its block."""
    values = ticks[np.argsort(group_idx, kind="stable")]
    counts = np.bincount(group_idx, minlength=size)
    starts = np.zeros(size, dtype=np.intp)
    np.cumsum(counts[:-1], out=starts[1:])
    return values, counts, starts


def temporal_median(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_tick: int,
) -> npt.NDArray[np.int64]:
    """The exact median of the ticks of every group: the middles add as python ints, the half cut towards zero."""
    values, counts, starts = _gather_ticks(group_idx, ticks, size)
    ret = np.full(size, fill_tick, dtype=np.int64)
    for grp in np.flatnonzero(counts):
        count = int(counts[grp])
        part = np.partition(values[starts[grp] : starts[grp] + count], count // 2)
        if count % 2 == 1:
            ret[grp] = part[count // 2]
        else:
            ret[grp] = divide_towards_zero(int(part[: count // 2].max()) + int(part[count // 2]), 2)
    return ret


def temporal_quantile(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_tick: int,
    q: float,
    method: str = "linear",
) -> npt.NDArray[np.int64]:
    """The exact quantile of the ticks of every group (``exact.interpolate_ticks``), cut towards zero, so
    ``q=0.5`` is the median; ``lower``, ``higher`` and ``nearest`` pick a tick as numpy does. Deviates from
    numpy's quantile of durations on purpose (numpy/numpy#33692).
    """
    check_quantile_arguments("quantile", q, method)
    values, counts, starts = _gather_ticks(group_idx, ticks, size)
    ret = np.full(size, fill_tick, dtype=np.int64)
    for grp in np.flatnonzero(counts):
        count = int(counts[grp])
        block = values[starts[grp] : starts[grp] + count]
        position = q * (count - 1)
        low = min(int(np.floor(position)), count - 1)
        high = min(int(np.ceil(position)), count - 1)
        if method == "nearest":
            index = min(int(np.round(position)), count - 1)
            ret[grp] = np.partition(block, index)[index]
            continue
        if method == "lower":
            ret[grp] = np.partition(block, low)[low]
            continue
        if method == "higher":
            ret[grp] = np.partition(block, high)[high]
            continue
        if low == high:
            ret[grp] = np.partition(block, high)[high]
            continue
        gamma = 0.5 if method == "midpoint" else position - low
        part = np.partition(block, high)
        ret[grp] = interpolate_ticks(int(part[:high].max()), int(part[high]), float(gamma))
    return ret


OPS = {
    "median": median_op,
    "quantile": quantile_op,
    "percentile": percentile_op,
}
