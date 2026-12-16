"""The mean of integers where float64 would round it: the sums of the groups as
python integers, shared by the backends and the temporal operations - and the
one cut of an exact quotient into an integer, towards zero like numpy's mean,
which the mean, the median and the quantile of temporal values all take."""

from typing import Any, SupportsFloat, TypeVar, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import nan_of
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    INTERPOLATION_FRACTION_OUT_OF_RANGE,
    DefaultFillMarker,
)

# a python integer, the int64 of compiled code, or an object array of them
_Quotient = TypeVar("_Quotient", int, npt.NDArray[np.object_])


def cut_towards_zero(floor_quotient: _Quotient, has_remainder: bool | npt.NDArray[np.bool_]) -> _Quotient:
    """The exact quotient of two integers with its fraction cut towards zero,
    from its floor and whether the division left a remainder.

    The tick of a mean and of the middle of two values of dates and
    durations, the one numpy gives for the mean of durations: below zero the
    floor lies one under the cut where a fraction was left.  Plain operators
    only, so python integers, object arrays of them and the compiled kernels
    of the numba backend (which compile this very function) cut alike.
    """
    # (mypy reads the sum once per form of the quotient: the int may meet a
    # bool array there, and the object array sums to Any)
    return floor_quotient + (has_remainder & (floor_quotient < 0))  # type: ignore[return-value, no-any-return]


def divide_towards_zero(total: int, count: int) -> int:
    """The exact quotient of two python integers, cut towards zero - of
    either sign, the count not zero (python refuses a zero itself): divmod
    answers the floor and the remainder for every sign of the two."""
    quotient, remainder = divmod(total, count)
    return cut_towards_zero(quotient, remainder != 0)


def interpolate_ticks(lower: int, upper: int, gamma: float) -> int:
    """The tick a fraction ``gamma`` of the way from ``lower`` to ``upper``:
    the exact ``lower + (upper - lower) * gamma`` of the python integers and
    the float, its fraction of a tick cut towards zero - the rule of the mean
    and the median of temporal values, so the quantile at a half is the
    median's middle, ``divide_towards_zero(lower + upper, 2)``, for every
    pair of ticks.  A float is a dyadic fraction, so the product is an
    exact quotient of integers: no tick is lost to a float64 product, however
    far apart the two ticks lie.  The two ticks may come in either order -
    the floor of divmod holds for a negative span as well.  ``gamma`` is in
    [0, 1]; one outside, a nan among them, is refused in the words of the
    compiled twin (``npg_numba.ops.order._interpolate_ticks``).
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


def exact_integer_group_mean(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.integer],
    size: int,
    fill_value: AScalar | DefaultFillMarker,
    dtype: np.dtype,
) -> npt.NDArray[np.inexact] | npt.NDArray[np.integer]:
    """Per-group mean of integer values, exact where float64 would round (e.g.
    datetime64 ticks summing beyond +/-2**53).

    Values are split into 32-bit limbs (16-bit where the input holds more than
    2**21 values, so that no sum of limbs leaves what float64 holds exactly),
    each limb is summed exactly via ``bincount`` and the totals are combined
    as python integers; the division is exact.  The int64 ticks of dates and
    durations (an integer dtype) get the exact quotient cut towards zero
    (``cut_towards_zero``), as numpy's mean of durations cuts it, for every
    size of value - a float answer takes no integer dtype otherwise (#344).
    Any other dtype gets the exact quotient rounded once to the nearest
    float64 and cast into that dtype: a ``float32`` or a ``complex64`` answer
    is rounded twice, through float64 (#312).  The mean of ``[2**60 + 128] *
    16 + [2**60 + 129]`` is ``2**60 + 128 + 1/17``, which rounds to ``2**60 +
    256``.
    """
    u = np.ascontiguousarray(a).view(np.uint64)
    # limb width: the limb sum must stay inside the exact-float64 window
    width = 32 if len(group_idx) * (2**32 - 1) <= EXACT_FLOAT64_INTEGER_LIMIT else 16
    mask = np.uint64((1 << width) - 1)
    shifts = tuple(range(0, 64, width))
    limb_sums = [
        np.bincount(
            group_idx,
            # explicit cast: masked limbs (small numbers) cast far quicker
            # than the whole bit patterns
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
        # two's-complement limb sums count one 2**64 per negative value;
        # correct by the count of negatives per group
        negatives = np.bincount(group_idx, weights=u >= np.uint64(2**63), minlength=size)
        total -= negatives.astype(np.int64).astype(object) << 64
    present = counts > 0
    if not np.issubdtype(dtype, np.integer):
        # python divides two integers into the float nearest to their exact
        # quotient, rounded once for every size of them (#331)
        means = np.empty(size, dtype=np.float64)
        means[present] = total[present] / counts[present].astype(object)
        ret = means.astype(dtype, copy=False)
        # the fill is written in the dtype of the answer, a complex one too;
        # the marker asks for the nan of that dtype
        is_default_fill = fill_value is None or isinstance(fill_value, DefaultFillMarker)
        ret[~present] = nan_of(dtype) if is_default_fill else fill_value
        return ret
    quotients = np.zeros(size, dtype=object)
    remainders = np.zeros(size, dtype=object)
    quotients[present], remainders[present] = (
        np.floor_divide(total[present], counts[present].astype(object)),
        np.remainder(total[present], counts[present].astype(object)),
    )
    # empty groups: the dtype's default unless the caller asked for a
    # number - nan and the sentinel both mean "default"
    fill: int | float | None
    if isinstance(fill_value, (float, np.floating)) and fill_value != fill_value:
        fill = None  # a nan asks for the default
    elif isinstance(fill_value, (bool, np.bool_, int, np.integer)):
        fill = int(fill_value)
    elif fill_value is None or isinstance(fill_value, DefaultFillMarker):
        fill = None  # the marker of the call asks for the default
    else:
        fill = float(cast("SupportsFloat", fill_value))
    ret = cut_towards_zero(quotients, remainders != 0).astype(np.int64)
    if fill is not None and fill != 0:
        ret[~present] = fill
    return ret
