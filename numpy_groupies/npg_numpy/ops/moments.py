"""The moments of the numpy implementation: the skewness and the excess kurtosis
of every group.  Of floats from the deviations from the group mean, taken first
from the first value of the group; of integers whose sums float64 may round,
from ``n`` times their exact deviations from the mean."""

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_complex_input
from numpy_groupies.exact import exact_integer_group_sums
from numpy_groupies.npg_numpy.ops.averaging import is_integer_sum_beyond_floats
from numpy_groupies.npg_numpy.ops.reductions import first_op, sum_real_groups
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import INT64_MAX, MOMENTS_NOT_FOR_COMPLEX

# the sign bit of an int64 as a uint64: flipped, it orders int64 values as uint64
_SIGN_BIT = np.uint64(2**63)


def _central_moments(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """The counts, and the sums of the 2nd, 3rd and 4th powers of the deviations from the group mean;
    the deviations are first taken from the first value of the group.
    """
    counts = np.bincount(group_idx, minlength=size)
    origins = first_op(group_idx, a, size, 0, dtype=a.dtype)
    # deviations in float64: in a narrow integer dtype they would wrap
    devs = a.astype(np.float64, copy=False) - origins[group_idx].astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sum_real_groups(group_idx, devs, size) / counts
    devs = devs - means[group_idx]
    squares = devs * devs
    s2 = sum_real_groups(group_idx, squares, size)
    s3 = sum_real_groups(group_idx, squares * devs, size)
    s4 = sum_real_groups(group_idx, squares * devs * devs, size)
    return counts, s2, s3, s4


def _order_as_unsigned(values: npt.NDArray[np.integer]) -> npt.NDArray[np.uint64]:
    """64-bit integers as uint64 in the same order, so that the distance of two is an exact uint64: int64 with
    the sign bit flipped, uint64 as they are."""
    if values.dtype.kind == "u":
        return cast("npt.NDArray[np.uint64]", values)
    return values.view(np.uint64) ^ _SIGN_BIT


def _scaled_deviations(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.integer], size: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]:
    """``t = n * x - S`` of every integer value, ``n`` the count and ``S`` the exact sum of its group, rounded to
    float64 once, and the counts: ``n`` times the deviation of the value from the mean of its group.

    With ``S = n * q + r`` (``q`` the floor of the mean, ``0 <= r < n``), ``t = n * (x - q) - r`` is formed in
    int64 where it holds it, in python integers for the other values.
    """
    wide = a.astype(np.uint64 if a.dtype.kind == "u" else np.int64, copy=False)
    totals, counts = exact_integer_group_sums(group_idx, wide, size)
    divisors = np.maximum(counts, 1).astype(object)
    floors = totals // divisors
    remainders = (totals - floors * divisors).astype(np.int64)[group_idx]
    # (the floor of a mean lies between the values: their dtype holds it)
    values_order = _order_as_unsigned(wide)
    floors_order = _order_as_unsigned(floors.astype(wide.dtype))[group_idx]
    is_above = values_order >= floors_order
    distances = np.where(is_above, values_order - floors_order, floors_order - values_order)
    n = counts[group_idx]
    fits = distances <= ((INT64_MAX - remainders) // n).astype(np.uint64)
    scaled = distances[fits].astype(np.int64) * n[fits]
    t = np.empty(a.size, dtype=np.float64)
    t[fits] = np.where(is_above[fits], scaled, -scaled) - remainders[fits]
    rest = ~fits
    if rest.any():
        rest_groups = group_idx[rest]
        t[rest] = (n[rest].astype(object) * wide[rest].astype(object) - totals[rest_groups]).astype(np.float64)
    return t, counts


def _moment_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None,
    order: int,
    formula: Callable[[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]], np.ndarray],
) -> npt.NDArray[np.floating]:
    """``formula(n, s2, s_order)`` of every group of at least ``order`` values,
    ``s_k`` the sum of the k-th powers of the deviations; nan below, 0.0 for a
    group without spread."""
    if is_complex_input(a):
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    if is_integer_sum_beyond_floats(a):
        # float64 would round the deviations: their powers from the exact ones, ``n`` times the deviations, in
        # which the scale of the moments cancels
        t, counts = _scaled_deviations(group_idx, cast("npt.NDArray[np.integer]", a), size)
        squares = t * t
        s2 = sum_real_groups(group_idx, squares, size)
        s_order = sum_real_groups(group_idx, squares * t if order == 3 else squares * squares, size)
    else:
        counts, s2, s3, s4 = _central_moments(group_idx, a, size)
        s_order = s3 if order == 3 else s4
    present = counts > 0
    enough = counts >= order
    with np.errstate(divide="ignore", invalid="ignore"):
        values = formula(counts.astype(np.float64), s2, s_order)
    # a group without spread answers zero, as in pandas
    values = np.where(enough & (s2 == 0), 0.0, values)
    values = np.where(enough, values, np.nan)
    # the fill is set in the dtype of the result: a complex one keeps its imaginary part
    ret = np.full(size, fill_value, dtype=dtype)
    ret[present] = values[present]
    return ret


def _skewness(n: npt.NDArray[np.floating], s2: npt.NDArray[np.floating], s3: npt.NDArray[np.floating]) -> np.ndarray:
    skewness: npt.NDArray[np.floating] = n * np.sqrt(n - 1) / (n - 2) * s3 / s2**1.5
    return skewness


def _excess_kurtosis(
    n: npt.NDArray[np.floating], s2: npt.NDArray[np.floating], s4: npt.NDArray[np.floating]
) -> np.ndarray:
    kurtosis: npt.NDArray[np.floating] = n * (n + 1) * (n - 1) * s4 / ((n - 2) * (n - 3) * s2**2) - 3 * (n - 1) ** 2 / (
        (n - 2) * (n - 3)
    )
    return kurtosis


def skew_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
) -> npt.NDArray[np.floating]:
    """The skewness of the values of every group, pandas-corrected for size."""
    return _moment_op(group_idx, a, size, fill_value, dtype, 3, _skewness)


def kurt_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
) -> npt.NDArray[np.floating]:
    """The excess kurtosis of the values of every group, pandas-corrected."""
    return _moment_op(group_idx, a, size, fill_value, dtype, 4, _excess_kurtosis)


OPS = {
    "skew": skew_op,
    "kurt": kurt_op,
}
