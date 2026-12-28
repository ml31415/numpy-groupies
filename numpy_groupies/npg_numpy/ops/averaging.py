"""The averaging operations of the numpy implementation: the mean, the variance
and the standard deviation."""

from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import has_wide_longdouble, is_complex_input, resolve_sum_dtype
from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.npg_numpy.ops.reductions import first_op, sum_complex_groups, sum_real_groups
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    MEAN_OF_SCALAR,
    VARIANCE_OF_SCALAR,
    check_integer_variance_span_overflow,
    is_scalar_input,
)


def _integer_bound(a: npt.NDArray[np.number]) -> int:
    """The largest magnitude in the non-empty integer array ``a``."""
    return max(int(a.max()), -int(a.min()))


def is_integer_sum_beyond_floats(a: npt.NDArray[np.number]) -> bool:
    """Whether float64 may round a sum of the integer values ``a``: their number times their largest magnitude
    passes 2**53."""
    return a.dtype.kind in "iu" and a.size > 0 and a.size * _integer_bound(a) > EXACT_FLOAT64_INTEGER_LIMIT


def mean_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
) -> npt.NDArray[np.inexact]:
    if is_scalar_input(a):
        raise ValueError(MEAN_OF_SCALAR)
    # integer sums beyond 2**53 round in float64: the limb sums answer the mean exactly
    if is_integer_sum_beyond_floats(a):
        return cast(
            "npt.NDArray[np.inexact]",
            exact_integer_group_mean(
                group_idx,
                cast("npt.NDArray[np.integer]", a),
                size,
                fill_value,
                np.dtype(dtype),
            ),
        )
    counts = np.bincount(group_idx, minlength=size)
    sums: npt.NDArray[np.number]
    if is_complex_input(a):
        sums = sum_complex_groups(group_idx, a, size, resolve_sum_dtype(np.dtype(dtype)))
    else:
        # (the mean of integers and of flags rounds through float64)
        sums = sum_real_groups(group_idx, a, size, dtype if a.dtype.kind == "f" else None)

    # (numpy divides a complex sum by the count as a complex number, so a nan in one part spreads to the
    # other, numpy/numpy#20332: an accepted deviation of this implementation from the part by part division)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = (sums / counts).astype(dtype, copy=False)
    # an empty group divides to nan; the fill is written in the dtype of the answer
    if ret.dtype.kind == "c" or not np.isnan(fill_value):
        ret[counts == 0] = fill_value
    return ret


def var_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
    sqrt: bool = False,
    ddof: int = 0,
) -> npt.NDArray[np.floating]:
    if is_scalar_input(a):
        raise ValueError(VARIANCE_OF_SCALAR)
    if a.dtype.kind in "iu" and a.size:
        # centered on the first value, the deviations stay exact in int64
        low = int(a.min())
        high = int(a.max())
        if a.size * max(high, -low) > EXACT_FLOAT64_INTEGER_LIMIT:
            check_integer_variance_span_overflow(low, high)
            origins = first_op(group_idx, a, size, 0, dtype=a.dtype)
            if a.dtype == np.dtype(np.uint64):
                # uint64 subtraction wraps modulo 2**64: exact as int64 bits while |deviation| < 2**63
                a = (a - origins[group_idx]).astype(np.int64)
            else:
                a = a.astype(np.int64) - origins.astype(np.int64)[group_idx]
    counts = np.bincount(group_idx, minlength=size)
    sums: npt.NDArray[np.number]
    if is_complex_input(a):
        sums = sum_complex_groups(
            group_idx, a, size, np.clongdouble if has_wide_longdouble(a.dtype, dtype) else np.complex128
        )
    else:
        sums = sum_real_groups(group_idx, a, size, dtype)
    # no degrees of freedom: the group takes the fill
    has_degrees_of_freedom = (counts > 0) & (counts > ddof)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / counts
        counts = np.where(has_degrees_of_freedom, counts - ddof, 0)
        devs = a - means[group_idx]
        if is_complex_input(a):
            # |dev|^2 is real, like np.var
            devs_sq = devs.real**2
            devs_sq += devs.imag**2
        else:
            devs_sq = devs
            devs_sq *= devs
        ret = sum_real_groups(group_idx, devs_sq, size) / counts
    if sqrt:
        ret = np.sqrt(ret)
    # the fill is set after the square root, which would turn a negative fill into nan, and in the
    # dtype of the result: a complex one keeps its imaginary part
    result = ret.astype(dtype, copy=False)
    result[~has_degrees_of_freedom] = fill_value
    return result


def std_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
    ddof: int = 0,
) -> npt.NDArray[np.floating]:
    return var_op(group_idx, a, size, fill_value, dtype=dtype, sqrt=True, ddof=ddof)


OPS = {
    "mean": mean_op,
    "std": std_op,
    "var": var_op,
}
