"""The streaming reductions of the numpy implementation: one number per group,
without the values in any particular order."""

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    is_complex_input,
    maxval,
    minval,
    object_nan_mask,
    scalar_dtype,
)
from numpy_groupies.fills import check_boolean
from numpy_groupies.functions import nan
from numpy_groupies.typing import AFillScalar, AResult, AScalar
from numpy_groupies.validation import EXACT_FLOAT64_INTEGER_LIMIT, is_scalar_input, is_string_dtype


def fold_at(
    ufunc: np.ufunc, ret: npt.NDArray[np.generic], group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any] | AScalar
) -> None:
    """Fold the values into the answer of their groups in place, by
    ``ufunc.at(ret, group_idx, a)``.

    ``ufunc.at`` takes its fast loop only for values of the dtype of the
    answer; values it has to cast on the way (``int8`` into an ``int64``
    answer) cost many times as much.  Where the dtype of the answer holds
    every value, they are cast once before - the cast ``ufunc.at`` makes of
    each of them.  The cast is a copy of the values in the dtype of the
    answer (eight times the memory of ``int8`` values in ``int64``), where
    ``ufunc.at`` casts in buffers.  A python number (a scalar input) is one
    value and is folded as it is, a weak scalar to numpy.
    """
    values_dtype = getattr(a, "dtype", None)
    if values_dtype is not None and np.can_cast(values_dtype, ret.dtype):
        a = cast("npt.NDArray[Any]", a).astype(ret.dtype, copy=False)
    ufunc.at(ret, group_idx, a)


def sum_complex_groups(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], size: int, dtype: npt.DTypeLike | None
) -> npt.NDArray[np.inexact]:
    """The sum of the complex values of every group, in ``dtype``: ``np.bincount``
    takes no complex weights, so the real and imaginary parts are summed apart."""
    ret = np.empty(size, dtype=dtype)
    ret.real = np.bincount(group_idx, weights=cast("npt.NDArray[np.floating]", a.real), minlength=size)
    ret.imag = np.bincount(group_idx, weights=cast("npt.NDArray[np.floating]", a.imag), minlength=size)
    return ret


def sum_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    # the dtype of the answer holds the fill: the caller's, or the derived one
    # widened for it (``dtypes.widen_for_fill``)
    dtype = scalar_dtype(a) if dtype is None else np.dtype(dtype)

    if is_scalar_input(a):
        ret = np.bincount(group_idx, minlength=size).astype(dtype, copy=False)
        if a != 1:
            ret *= a
    else:
        exact_integer = False
        if a.dtype.kind in "iu" and np.dtype(dtype).kind in "iu":
            # the kind test above established an integer dtype
            limits = np.iinfo(cast("np.dtype[np.integer]", a.dtype))
            bound = max(abs(int(limits.min)), int(limits.max))
            if a.size * bound > EXACT_FLOAT64_INTEGER_LIMIT:
                bound = max(abs(int(a.min(initial=0))), abs(int(a.max(initial=0))))
                exact_integer = a.size * bound > EXACT_FLOAT64_INTEGER_LIMIT
        if is_complex_input(a):
            ret = sum_complex_groups(group_idx, a, size, dtype)
        elif exact_integer:
            # bincount converts weights to float64 - keep integer accumulation
            # while the partial sums are not exactly representable there
            ret = np.zeros(size, dtype=dtype)
            np.add.at(ret, group_idx, a.astype(dtype, copy=False))
        else:
            # integer input, per the kind test above; the stubs want the union
            # of all bincount-legal dtypes
            ret = np.bincount(group_idx, weights=cast("npt.NDArray[np.integer]", a), minlength=size).astype(
                dtype, copy=False
            )

    if fill_value != 0:
        fill_untouched(group_idx, ret, fill_value)
    return ret


def prod_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    dtype = scalar_dtype(a) if dtype is None else np.dtype(dtype)
    ret = np.full(size, fill_value, dtype=dtype)
    if fill_value != 1:
        ret[group_idx] = 1  # product starts from 1
    fold_at(np.multiply, ret, group_idx, a)
    return ret


def len_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.int64]:
    # the count is as wide as a pointer
    ret = np.bincount(group_idx, minlength=size).astype(dtype or np.intp, copy=False)
    if fill_value != 0:
        fill_untouched(group_idx, ret, fill_value)
    return ret


def last_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    ret = np.full(size, fill_value, dtype=dtype)
    # repeated indexing leaves behind the last value (numpy tutorial,
    # wiki.scipy.org)
    ret[group_idx] = a
    return ret


def first_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    ret = np.full(size, fill_value, dtype=dtype)
    ret[group_idx[::-1]] = a[::-1]  # same trick as last_op, but in reverse
    return ret


def all_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.bool_],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.bool_]:
    check_boolean(fill_value)
    ret = np.full(size, fill_value, dtype=bool)
    if not fill_value:
        ret[group_idx] = True
    ret[group_idx.compress(np.logical_not(a))] = False
    return ret


def any_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.bool_],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.bool_]:
    check_boolean(fill_value)
    ret = np.full(size, fill_value, dtype=bool)
    if fill_value:
        ret[group_idx] = False
    # convert to bool explicitly - ndarray.compress on a float mask is slow
    mask = np.asarray(a, dtype=bool)
    # numpy quirk: compress wins for sparse masks, fancy indexing for dense
    # ones (up to ~3x either way) - pick by mask density
    if np.count_nonzero(mask) < mask.size / 2:
        ret[group_idx.compress(mask)] = True
    else:
        ret[group_idx[mask]] = True
    return ret


def object_extreme(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[Any],
    size: int,
    fill_value: AFillScalar,
    is_min: bool,
) -> npt.NDArray[Any]:
    """The extreme of every group of an object column.

    The values of an object column are ordered the way python orders them,
    and a nan of the group wins over its other values, like numpy's min and
    max do.  The nan is not compared with the other values - numpy's object
    loop raises for a text and a nan - it is placed over the group instead.
    """
    ret = np.full(size, fill_value, dtype=object)
    nans = object_nan_mask(a)
    keep = ~nans
    groups = group_idx[keep]
    values = a[keep]
    if values.size:
        # the first value of every group is the seed, the others are folded in
        ret[groups[::-1]] = values[::-1]
        op = np.minimum if is_min else np.maximum
        op.at(ret, groups, values)
    if nans.any():
        ret[np.unique(group_idx[nans])] = nan
    return ret


def string_extreme(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.str_],
    size: int,
    fill_value: AFillScalar,
    is_min: bool,
) -> npt.NDArray[np.str_]:
    """The first or the last string of every group, in the order of the strings.

    numpy has no minimum of two strings to reduce with, so the values are
    ordered inside their groups and the ends of the groups are the answer.
    """
    order = np.lexsort((a, group_idx))
    groups = group_idx[order]
    is_start = np.empty(groups.size, dtype=bool)
    is_start[:1] = True
    is_start[1:] = groups[1:] != groups[:-1]
    starts = np.flatnonzero(is_start)
    picked = starts if is_min else np.append(starts[1:], groups.size) - 1
    ret = np.full(size, fill_value, dtype=a.dtype)
    ret[groups[picked]] = a[order[picked]]
    return ret


def _extreme_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None,
    is_min: bool,
) -> AResult:
    """The smallest (or largest) value of every group."""
    if is_string_dtype(a.dtype):
        return string_extreme(group_idx, cast("Any", a), size, fill_value, is_min=is_min)
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    if a.dtype.kind == "O":
        # the values of an object column have no dtype of their own: the seed
        # of the reduction would be a finfo of a dtype that is not there
        ret = object_extreme(group_idx, a, size, fill_value, is_min=is_min)
        return cast("AResult", ret if dtype.kind == "O" else ret.astype(dtype))
    # the minimum starts from the largest value, the maximum from the smallest
    seed = maxval(dtype) if is_min else minval(dtype)
    with np.errstate(invalid="ignore"):
        ret = np.full(size, fill_value, dtype=dtype)
    if fill_value != seed:
        ret[group_idx] = seed
    with np.errstate(invalid="ignore"):
        fold_at(np.minimum if is_min else np.maximum, ret, group_idx, a)
    return ret


def min_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    return _extreme_op(group_idx, a, size, fill_value, dtype, is_min=True)


def max_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    return _extreme_op(group_idx, a, size, fill_value, dtype, is_min=False)


def allnan_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = bool,
) -> npt.NDArray[np.bool_]:
    return all_op(group_idx, np.isnan(a), size, fill_value=fill_value, dtype=dtype)


def anynan_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = bool,
) -> npt.NDArray[np.bool_]:
    return any_op(group_idx, np.isnan(a), size, fill_value=fill_value, dtype=dtype)


def sumofsquares_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
) -> npt.NDArray[np.floating]:
    if np.issubdtype(a.dtype, np.integer):
        a = a.astype(dtype, copy=False)
    if is_complex_input(a):
        # the squared magnitude |a|^2 - a real result like np.var, not the
        # complex a*a; a square is real, so bincount takes it as weight
        sq = a.real**2
        sq += a.imag**2
        ret = np.bincount(group_idx, weights=sq, minlength=size)
    elif np.dtype(dtype).kind in "iu":
        # the squares accumulate in the integral dtype the resolution chose -
        # the float64 weights of bincount would round and wrap on the way back
        ret = np.zeros(size, dtype=np.dtype(dtype))
        np.add.at(ret, group_idx, a.astype(np.dtype(dtype)) ** 2)
    else:
        # the square of the values, in the dtype of the input itself
        sq = a * a
        ret = np.bincount(group_idx, weights=cast("npt.NDArray[np.floating]", sq), minlength=size)
    if fill_value != 0:
        counts = np.bincount(group_idx, minlength=size)
        ret[counts == 0] = fill_value
    return ret.astype(dtype, copy=False)


def fill_untouched(idx: npt.NDArray[np.integer], ret: npt.NDArray[np.generic], fill_value: AScalar) -> None:
    """any elements of ret not indexed by idx are set to fill_value."""
    untouched = np.ones_like(ret, dtype=bool)
    untouched[idx] = False
    ret[untouched] = fill_value


# the operations of the module by the name of their function: the table the
# backend is put together from
OPS = {
    "sum": sum_op,
    "prod": prod_op,
    "len": len_op,
    "last": last_op,
    "first": first_op,
    "all": all_op,
    "any": any_op,
    "min": min_op,
    "max": max_op,
    "allnan": allnan_op,
    "anynan": anynan_op,
    "sumofsquares": sumofsquares_op,
}
