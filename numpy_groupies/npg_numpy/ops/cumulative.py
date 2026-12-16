"""The cumulative operations of the numpy implementation: the running sum,
product, minimum and maximum of every group, and their nan-skipping variants."""

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import object_nan_mask
from numpy_groupies.npg_numpy.steps import GroupOrder, gather_groups
from numpy_groupies.typing import AScalar

# np.cumsum, np.cumprod or a ufunc's accumulate: (values, axis=..., dtype=..., out=...)
Accumulate = Callable[..., npt.NDArray[np.number]]


def _accumulate_sorted(
    order: GroupOrder, accumulate: Accumulate, dtype: npt.DTypeLike | None
) -> npt.NDArray[np.number]:
    """The running value within each group of the sorted values, one accumulator per group.

    A global cumsum minus offsets would lose small increments after large groups and carry non-finite
    values into the next group.
    """
    starts, counts, a_srt = order.starts, order.counts, order.values
    # the dtype of numpy's accumulation, its integer promotion included
    result_dtype = accumulate(a_srt[:0], dtype=dtype).dtype
    ret_srt = a_srt.astype(result_dtype, copy=True)
    # groups of one length accumulated as rows of a matrix; single values are done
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
    """The running product of every group over the values that are no nan.

    The first value starts it; a nan row holds the product before it, rows before the first value hold 1.
    """
    order = gather_groups(group_idx, a)
    kept_srt = ~nans[order.sortidx]
    kept_counts = np.add.reduceat(kept_srt, order.starts, dtype=np.intp)
    kept_starts = np.cumsum(kept_counts) - kept_counts
    kept_order = GroupOrder(
        order.sortidx[kept_srt], order.group_idx[kept_srt], order.values[kept_srt], kept_starts, kept_counts
    )
    kept_ret_srt = _accumulate_sorted(kept_order, np.cumprod, dtype)
    # the latest kept row up to every row, 0 (the leading 1) before the first
    kept_through = np.cumsum(kept_srt)
    position_srt = np.where(kept_through > np.repeat(kept_starts, order.counts), kept_through, 0)
    position = np.empty_like(position_srt)
    position[order.sortidx] = position_srt
    return np.concatenate((np.ones(1, dtype=kept_ret_srt.dtype), kept_ret_srt))[position]


def _mask_nans(a: npt.NDArray[np.number]) -> npt.NDArray[np.bool_] | None:
    """Mask of the nans, None for integers and flags; an object is a nan where it is not equal to itself."""
    if a.dtype.kind in "iub":
        return None
    if a.dtype.kind == "O":
        return object_nan_mask(cast("npt.NDArray[np.object_]", a))
    nans: npt.NDArray[np.bool_] = np.isnan(a)
    return nans


def _find_first_rows(
    group_idx: npt.NDArray[np.integer], held: npt.NDArray[np.bool_], size: int
) -> npt.NDArray[np.intp]:
    """The first row of every group the mask holds; the number of rows for a group without one."""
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
    """The running extreme of every group of an object column; ``leading_fill`` is the fill of the nan form,
    None asks for the plain form.

    numpy's object maximum and minimum let a later value replace a nan, so no nan is compared: it stands
    in as the first value of its group that is no nan. The plain form then carries the first nan to the
    end of its group; the nan form fills the rows before the first value.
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
    """The running extreme of every group with nans skipped (``np.fmax``/``np.fmin`` accumulate); rows before
    the first value hold the fill.

    The accumulation runs in the input dtype, where a leading run of nans stays nan and marks those rows.
    """
    ret = _group_accumulate(group_idx, a, accumulate, None)
    leading = _mask_nans(ret)
    if dtype is not None:
        # the only nans left mark the leading rows, which take the fill next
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
    """Running sum per group; a nan propagates within its own group only."""
    return _group_accumulate(group_idx, a, np.cumsum, dtype)


def nancumsum_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """Running sum per group, a nan counted as 0 (as ``np.nancumsum``)."""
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
    """Running product per group; a nan carries to the end of its group."""
    return _group_accumulate(group_idx, a, np.cumprod, dtype)


def nancumprod_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    """Running product per group, nans left out: a nan row holds the product before it.

    1 stands in for a nan in a real product; in a complex one (or objects) the nans are left out instead,
    as ``(1+0j) * (inf+infj)`` is ``nan+nanj``.
    """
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
    """Running maximum per group; a nan carries to the end of its group."""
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
    """Running maximum per group, nans left out; rows before the first value hold the fill."""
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
    """Running minimum per group; a nan carries to the end of its group."""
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
    """Running minimum per group, nans left out; rows before the first value hold the fill."""
    if a.dtype.kind == "O":
        return _accumulate_object_extreme(group_idx, a, size, np.minimum.accumulate, fill_value, dtype)
    return _group_running_extreme_skipping_nans(group_idx, a, np.fmin.accumulate, fill_value, dtype)


# every nan form is named: a missing one would be answered by the plain operation, which a nan poisons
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
