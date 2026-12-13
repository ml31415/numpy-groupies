"""The cumulative operations of the numpy implementation: the running sum,
product, minimum and maximum of every group, and their nan-skipping variants."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numpy.steps import GroupOrder, group_order
from numpy_groupies.typing import AScalar

# the running value of an array along an axis, in the signature of np.cumsum:
# (values, axis=..., dtype=..., out=...) - np.cumsum, np.cumprod and the
# accumulate of a ufunc
Accumulate = Callable[..., npt.NDArray[np.number]]


def _accumulate_sorted(
    order: GroupOrder, accumulate: Accumulate, dtype: npt.DTypeLike | None
) -> npt.NDArray[np.number]:
    """The running value within each contiguous group of the sorted values,
    with an independent accumulator per group - subtracting offsets from a
    global cumsum loses small increments after large groups, and nonfinite
    values contaminate subsequent groups; the same holds for an offset that
    separates the groups of a global running extreme, which wraps the
    integers on top."""
    starts, counts, a_srt = order.starts, order.counts, order.values
    # the dtype of the accumulation, the integer promotion of np.cumsum and
    # np.cumprod included - for singleton groups as well
    result_dtype = accumulate(a_srt[:0], dtype=dtype).dtype
    ret_srt = a_srt.astype(result_dtype, copy=True)
    # batch equal-length groups into rows, one accumulator each, without a
    # python call per short group - singleton groups are done
    for count in np.unique(counts[counts > 1]):
        selected = starts[counts == count]
        if selected.size == starts.size:
            accumulate(a_srt.reshape(-1, count), axis=1, dtype=dtype, out=ret_srt.reshape(-1, count))
        elif selected.size == 1:
            start = selected[0]
            accumulate(a_srt[start : start + count], axis=0, dtype=dtype, out=ret_srt[start : start + count])
        else:
            positions = selected[:, None] + np.arange(count)
            ret_srt[positions] = accumulate(a_srt[positions], axis=1, dtype=dtype)
    return ret_srt


def _group_accumulate(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    accumulate: Accumulate,
    dtype: npt.DTypeLike | None,
) -> npt.NDArray[np.number]:
    """The running value of every group, at the positions of the input."""
    order = group_order(group_idx, a)
    ret_srt = _accumulate_sorted(order, accumulate, dtype)
    ret = np.empty_like(ret_srt)
    ret[order.sortidx] = ret_srt
    return ret


def _group_running_extreme_skipping_nans(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    accumulate: Accumulate,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None,
) -> npt.NDArray[np.number]:
    """The running extreme of every group, the nans left out by ``np.fmax`` or
    ``np.fmin``: a nan neither wins nor resets it, and the rows before the
    first value of a group hold the fill value.

    The extreme has no identity to put in for a nan, so the nan stays in the
    values: the accumulation keeps the dtype of the input, where the running
    extreme of nothing but nans is still a nan, and that marks the rows before
    the first value - the dtype of the answer is taken after.  Integers and
    bools hold no nan; numpy's isnan refuses objects, as for the nancumsum.
    """
    ret = _group_accumulate(group_idx, a, accumulate, None)
    leading = np.isnan(ret) if a.dtype.kind not in "iub" else None
    if dtype is not None:
        # the only nans left are the marks of the leading rows, which take
        # the fill value right after: their cast to an integer is no loss
        with np.errstate(invalid="ignore"):
            ret = ret.astype(dtype, copy=False)
    if leading is not None:
        ret[leading] = fill_value
    return ret


def cumsum_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """
    N to N aggregate operation of cumsum. Perform cumulative sum for each group.

    NaNs propagate within their own group only (issue #91): entries of other
    groups and entries before the group's first NaN are unaffected.

    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    cumsum_op(group_idx, a, np.max(group_idx) + 1)
    >>> array([ 3,  4,  5,  6, 15,  9, 15, 22,  7,  0, 15, 17,  6, 14, 31, 39])
    """
    return _group_accumulate(group_idx, a, np.cumsum, dtype)


def nancumsum_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    a_nonans = np.where(np.isnan(a), 0, a)
    group_idx_nonans = np.where(np.isnan(group_idx), np.nanmax(group_idx) + 1, group_idx)
    return cumsum_op(group_idx_nonans, a_nonans, size, fill_value=fill_value, dtype=dtype)


def cumprod_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running product of every group; a nan carries through to the end
    of its group, and no further."""
    return _group_accumulate(group_idx, a, np.cumprod, dtype)


def nancumprod_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running product of every group, the nans left out: a nan counts as
    the identity, so its row holds the product of the values before it.
    Integers and bools hold no nan; numpy's isnan refuses objects, as for the
    nancumsum."""
    if a.dtype.kind not in "iub":
        a = np.where(np.isnan(a), 1, a)
    return _group_accumulate(group_idx, a, np.cumprod, dtype)


def cummax_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running maximum of every group; a nan carries through to the end
    of its group, and no further."""
    return _group_accumulate(group_idx, a, np.maximum.accumulate, dtype)


def nancummax_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar = 0,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running maximum of every group, the nans left out: the rows before
    the first value of a group hold the fill value."""
    return _group_running_extreme_skipping_nans(group_idx, a, np.fmax.accumulate, fill_value, dtype)


def cummin_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running minimum of every group; a nan carries through to the end
    of its group, and no further."""
    return _group_accumulate(group_idx, a, np.minimum.accumulate, dtype)


def nancummin_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar = 0,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running minimum of every group, the nans left out: the rows before
    the first value of a group hold the fill value."""
    return _group_running_extreme_skipping_nans(group_idx, a, np.fmin.accumulate, fill_value, dtype)


# the operations of the module by the name of their function: the table the
# backend is put together from - every nan form is named, or the backend
# answers it with the plain operation (``dispatching``), which a nan poisons
OPS = {
    "cumsum": cumsum_op,
    "nancumsum": nancumsum_op,
    "cumprod": cumprod_op,
    "nancumprod": nancumprod_op,
    "cummax": cummax_op,
    "nancummax": nancummax_op,
    "cummin": cummin_op,
    "nancummin": nancummin_op,
}
