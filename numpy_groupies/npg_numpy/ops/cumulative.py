"""The cumulative operations of the numpy implementation: the running sum,
product, minimum and maximum of every group, and their nan-skipping variants."""

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import object_nan_mask
from numpy_groupies.npg_numpy.steps import GroupOrder, gather_groups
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
    order = gather_groups(group_idx, a)
    ret_srt = _accumulate_sorted(order, accumulate, dtype)
    ret = np.empty_like(ret_srt)
    ret[order.sortidx] = ret_srt
    return ret


def _group_cumprod_leaving_nans_out(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    nans: npt.NDArray[np.bool_],
    dtype: npt.DTypeLike | None,
) -> npt.NDArray[np.number]:
    """The running product of every group over the values that are no nan:
    the first of them starts it as it is, a nan row holds the product of the
    rows before it, and the rows before the first value hold the 1.

    The rows that are no nan form contiguous groups of their own within the
    group order, accumulated on their own; every row takes the running
    product of the latest of them up to it in its group - counted by a
    cumsum of the rows that are no nan, the 1 where there is none.
    """
    order = gather_groups(group_idx, a)
    kept_srt = ~nans[order.sortidx]
    kept_counts = np.add.reduceat(kept_srt, order.starts, dtype=np.intp)
    kept_starts = np.cumsum(kept_counts) - kept_counts
    # the order of the kept rows alone; the accumulation reads its values and
    # bounds, the positions and labels keep it a true order of those rows
    kept_order = GroupOrder(
        order.sortidx[kept_srt], order.group_idx[kept_srt], order.values[kept_srt], kept_starts, kept_counts
    )
    kept_ret_srt = _accumulate_sorted(kept_order, np.cumprod, dtype)
    # the position of the latest kept row up to each row in the products
    # after a leading 1, which the rows before the first value of a group take
    kept_through = np.cumsum(kept_srt)
    position_srt = np.where(kept_through > np.repeat(kept_starts, order.counts), kept_through, 0)
    position = np.empty_like(position_srt)
    position[order.sortidx] = position_srt
    return np.concatenate((np.ones(1, dtype=kept_ret_srt.dtype), kept_ret_srt))[position]


def _mask_nans(a: npt.NDArray[np.number]) -> npt.NDArray[np.bool_] | None:
    """The nans of the values, None for integers and bools, which hold none -
    numpy's isnan knows no object dtype, an object is a nan when it is not
    equal to itself."""
    if a.dtype.kind in "iub":
        return None
    if a.dtype.kind == "O":
        return object_nan_mask(cast("npt.NDArray[np.object_]", a))
    nans: npt.NDArray[np.bool_] = np.isnan(a)
    return nans


def _find_first_rows(
    group_idx: npt.NDArray[np.integer], held: npt.NDArray[np.bool_], size: int
) -> npt.NDArray[np.intp]:
    """The first row of every group that the mask holds, the number of rows
    for a group without one."""
    rows = np.flatnonzero(held)[::-1]
    first = np.full(size, held.size, dtype=np.intp)
    # assigned last to first: the first row of a group is the one that stays
    first[group_idx[rows]] = rows
    return first


def _accumulate_object_extreme(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    accumulate: Accumulate,
    leading_fill: AScalar | None,
    dtype: npt.DTypeLike | None,
) -> npt.NDArray[np.number]:
    """The running extreme of every group of an object column; ``leading_fill``
    is the fill value of the nan form, None asks for the plain form.

    numpy's object maximum and minimum compare a nan like any other value: a
    value after it replaces it, and it replaces the running extreme of the
    numbers it follows (a text it raises for).  So no nan is compared: every
    nan stands in as the first value of its group that is no nan, a value the
    running extreme holds already wherever it counts.  Then the plain form
    carries the first nan of a group to its end, as for floats - a nan of a
    group wins, as in its extremes - and the nan form leaves the nans out, the
    rows before the first value of a group hold the fill value.
    """
    nans = object_nan_mask(cast("npt.NDArray[np.object_]", a))
    rows = np.arange(a.size)
    first_value = _find_first_rows(group_idx, ~nans, size)[group_idx]
    stand_in = nans & (first_value < a.size)
    values = a.copy()
    values[stand_in] = a[first_value[stand_in]]
    ret = _group_accumulate(group_idx, values, accumulate, None)
    if leading_fill is not None:
        ret[rows < first_value] = leading_fill
    else:
        first_nan = _find_first_rows(group_idx, nans, size)[group_idx]
        carried = rows >= first_nan
        ret[carried] = a[first_nan[carried]]
    if dtype is not None:
        ret = ret.astype(dtype, copy=False)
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
    bools hold no nan; an object column takes ``_accumulate_object_extreme``.
    """
    ret = _group_accumulate(group_idx, a, accumulate, None)
    leading = _mask_nans(ret)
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
    """The running sum of every group, a nan counted as 0 - as numpy's
    nancumsum counts it."""
    nans = _mask_nans(a)
    a_nonans = a if nans is None else np.where(nans, 0, a)
    return cumsum_op(group_idx, a_nonans, size, fill_value=fill_value, dtype=dtype)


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
    """The running product of every group, the nans left out: a nan row holds
    the product of the values before it.  Integers and bools hold no nan.

    In a real product 1 is the identity, so it stands in for a nan.  In a
    complex one it is not - (1+0j) * (inf+infj) is nan+nanj, and (1+0j) *
    (-0-2j) loses the sign of the zero - so where the product runs in a
    complex dtype, the values' own or the one asked for, and for an object,
    which may hold a complex value, the nans are left out of it instead."""
    nans = _mask_nans(a)
    if nans is None:
        return _group_accumulate(group_idx, a, np.cumprod, dtype)
    accumulation_dtype = a.dtype if dtype is None else np.dtype(dtype)
    if a.dtype.kind == "O" or accumulation_dtype.kind == "c":
        return _group_cumprod_leaving_nans_out(group_idx, a, nans, dtype)
    return _group_accumulate(group_idx, np.where(nans, 1, a), np.cumprod, dtype)


def cummax_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """The running maximum of every group; a nan carries through to the end
    of its group, and no further."""
    if a.dtype.kind == "O":
        return _accumulate_object_extreme(group_idx, a, size, np.maximum.accumulate, None, dtype)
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
    if a.dtype.kind == "O":
        return _accumulate_object_extreme(group_idx, a, size, np.maximum.accumulate, fill_value, dtype)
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
    if a.dtype.kind == "O":
        return _accumulate_object_extreme(group_idx, a, size, np.minimum.accumulate, None, dtype)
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
    if a.dtype.kind == "O":
        return _accumulate_object_extreme(group_idx, a, size, np.minimum.accumulate, fill_value, dtype)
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
