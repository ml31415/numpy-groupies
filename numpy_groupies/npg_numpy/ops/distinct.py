"""The number of the distinct values of every group (``nunique``) and the most
frequent one (``mode``).
"""

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numpy.steps import gather_groups
from numpy_groupies.typing import AScalar


def nunique_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.int64]:
    """The number of distinct values of every group; all nans (either part of a complex value) count as one."""
    if group_idx.size == 0:
        return np.full(size, fill_value, dtype=dtype or np.intp)
    if a.dtype.kind in "fc":
        nans = np.isnan(a)
    else:
        nans = np.zeros(a.size, dtype=bool)
    good = ~nans
    ret = np.full(size, fill_value, dtype=dtype or np.intp)
    has_other = np.zeros(size, dtype=bool)
    if good.any():
        order = gather_groups(group_idx, a, good)
        group_idx_srt, a_srt = order.group_idx, order.values
        starts, counts = order.starts, order.counts
        vals = np.empty(starts.size, dtype=np.int64)
        for grp in range(starts.size):
            start, count = starts[grp], counts[grp]
            block = np.sort(a_srt[start : start + count])
            vals[grp] = 1 + np.count_nonzero(block[1:] != block[:-1])
        ret[group_idx_srt[starts]] = vals
        has_other[group_idx_srt[starts]] = True
    if nans.any():
        # the nans are one more value, the only one of a group of only nans
        has_nan = np.bincount(group_idx[nans], minlength=size) > 0
        ret[has_nan & has_other] += 1
        ret[has_nan & ~has_other] = 1
    return ret


def mode_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.generic]:
    """The most frequent value of every group, the smallest on a tie (as ``scipy.stats.mode``); nans are
    never selected.
    """
    out_dtype = np.dtype(dtype) if dtype is not None else a.dtype
    ret = np.full(size, fill_value, dtype=out_dtype)
    if group_idx.size == 0:
        return ret
    # nans left out; temporal values arrive as ticks without NaT
    good: npt.NDArray[np.bool_] | None = None
    if a.dtype.kind in "fc":
        good = ~np.isnan(a)
        if not good.any():
            return ret
    order = gather_groups(group_idx, a, good)
    values, starts, counts = order.values, order.starts, order.counts
    labels = order.group_idx
    vals = np.empty(starts.size, dtype=out_dtype)
    for grp in range(starts.size):
        begin, count = starts[grp], counts[grp]
        block = np.sort(values[begin : begin + count])
        # the first maximal run of equal values is the smallest of the most frequent
        bounds = np.flatnonzero(np.concatenate(([True], block[1:] != block[:-1])))
        lengths = np.diff(np.append(bounds, block.size))
        vals[grp] = block[bounds[int(np.argmax(lengths))]]
    ret[labels[starts]] = vals
    return ret


OPS = {
    "nunique": nunique_op,
    "mode": mode_op,
}
