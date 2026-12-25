"""The exact sum and mean of integers where float64 would round them, the cut of an exact quotient towards zero
that the mean, median and quantile of temporal values take, and the tick between two ticks
(``interpolate_ticks``)."""

from typing import Any, TypeVar, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import nan_of
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    INTERPOLATION_FRACTION_OUT_OF_RANGE,
    DefaultFillMarker,
)

_Quotient = TypeVar("_Quotient", int, npt.NDArray[np.object_])


def cut_towards_zero(floor_quotient: _Quotient, has_remainder: bool | npt.NDArray[np.bool_]) -> _Quotient:
    """The exact quotient with its fraction cut towards zero, from its floor and whether a remainder
    was left.  Plain operators only, so python integers, object arrays and the numba kernels (which
    compile this function) cut alike."""
    return floor_quotient + (has_remainder & (floor_quotient < 0))  # type: ignore[return-value, no-any-return]


def divide_towards_zero(total: int, count: int) -> int:
    """The exact quotient of two python integers of any sign, cut towards zero."""
    quotient, remainder = divmod(total, count)
    return cut_towards_zero(quotient, remainder != 0)


def interpolate_ticks(lower: int, upper: int, gamma: float) -> int:
    """The tick a fraction ``gamma`` of the way from ``lower`` to ``upper``: the exact
    ``lower + (upper - lower) * gamma``, cut towards zero (the rule of the mean and the median of
    temporal values).  Exact for any span, as a float is a dyadic fraction.  ``gamma`` outside [0, 1]
    or nan is refused.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(INTERPOLATION_FRACTION_OUT_OF_RANGE)
    if gamma == 0.0:
        return lower
    if gamma == 1.0:
        return upper
    numerator, denominator = gamma.as_integer_ratio()
    quotient, remainder = divmod((upper - lower) * numerator, denominator)
    return cut_towards_zero(lower + quotient, remainder != 0)


def exact_integer_group_sums(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.integer | np.bool_], size: int
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.intp]]:
    """The exact sum of every group of integer or flag values, as python integers, and the count of every group.

    The values are widened to 64 bits of their sign first.  32-bit limbs (16-bit above 2**21 values, so that limb
    sums stay exact in float64) are summed with ``bincount`` and combined as python integers.  Example: the sum of
    ``[2**63 - 1, 2**63 - 1]`` is ``2**64 - 2``.
    """
    wide = a.astype(np.int64 if a.dtype.kind == "i" else np.uint64, copy=False)
    u = np.ascontiguousarray(wide).view(np.uint64)
    width = 32 if len(group_idx) * (2**32 - 1) <= EXACT_FLOAT64_INTEGER_LIMIT else 16
    mask = np.uint64((1 << width) - 1)
    shifts = tuple(range(0, 64, width))
    limb_sums = [
        np.bincount(
            group_idx,
            # (small masked limbs cast far quicker than the whole bit patterns)
            weights=((u >> np.uint64(shift)) & mask).astype(np.float64),
            minlength=size,
        ).astype(np.int64)
        for shift in shifts
    ]
    counts = np.bincount(group_idx, minlength=size)
    total: npt.NDArray[Any] = limb_sums[-1].astype(object)
    for limb in reversed(limb_sums[:-1]):
        total = (total << width) + limb.astype(object)
    if a.dtype.kind == "i":
        # two's complement: one 2**64 too many per negative value
        negatives = np.bincount(group_idx, weights=u >= np.uint64(2**63), minlength=size)
        total -= negatives.astype(np.int64).astype(object) << 64
    return total, counts


def exact_integer_group_mean(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.integer | np.bool_],
    size: int,
    fill_value: AScalar | DefaultFillMarker,
    dtype: np.dtype,
) -> npt.NDArray[np.inexact] | npt.NDArray[np.integer]:
    """The mean of every group of integer or flag values, exact where float64 would round it (e.g. datetime64 ticks
    beyond +/-2**53).

    The sums are exact (``exact_integer_group_sums``).  An integer dtype (the ticks of dates and durations)
    gets the exact quotient cut towards zero (``cut_towards_zero``); any other dtype the quotient rounded
    once to float64 and cast.  Example: the mean of ``[2**60 + 128] * 16 + [2**60 + 129]`` is
    ``2**60 + 128 + 1/17``, which rounds to ``2**60 + 256``.
    """
    total, counts = exact_integer_group_sums(group_idx, a, size)
    present = counts > 0
    if not np.issubdtype(dtype, np.integer):
        is_default_fill = fill_value is None or isinstance(fill_value, DefaultFillMarker)
        # python's int / int is the float nearest to the exact quotient
        means = np.empty(size, dtype=np.float64)
        means[present] = total[present] / counts[present].astype(object)
        ret = means.astype(dtype, copy=False)
        ret[~present] = nan_of(dtype) if is_default_fill else fill_value
        return ret
    quotients = np.zeros(size, dtype=object)
    remainders = np.zeros(size, dtype=object)
    quotients[present], remainders[present] = (
        np.floor_divide(total[present], counts[present].astype(object)),
        np.remainder(total[present], counts[present].astype(object)),
    )
    ret = cut_towards_zero(quotients, remainders != 0).astype(np.int64)
    # (an integer dtype is the one of the ticks, whose fill is a tick)
    ret[~present] = cast("int", fill_value)
    return ret
