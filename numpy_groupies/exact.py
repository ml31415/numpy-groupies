"""The mean of integers where float64 would round it: the sums of the groups as
python integers, shared by the backends and the temporal operations."""

from typing import Any, SupportsFloat, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import DefaultFillMarker
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import EXACT_FLOAT64_INTEGER_LIMIT


def exact_integer_group_mean(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.integer],
    size: int,
    fill_value: AScalar,
    dtype: np.dtype,
) -> npt.NDArray[np.floating] | npt.NDArray[np.integer]:
    """Per-group mean of integer values, exact where float64 would round (e.g.
    datetime64 ticks summing beyond +/-2**53).

    Values are split into 32-bit limbs (16-bit where the input holds more than
    2**21 values, so that no sum of limbs leaves what float64 holds exactly),
    each limb is summed exactly via ``bincount`` and the totals are combined
    as python integers; the division is exact, the remainder rounds half to
    even. An integer dtype gets the exact rounded quotient, otherwise the
    exact float64 quotient.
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
    if np.issubdtype(dtype, np.integer):
        rounded = quotients.copy()
        bump = (2 * remainders > counts) | ((2 * remainders == counts) & (quotients % 2 == 1))
        rounded[bump] += 1
        ret = rounded.astype(np.int64)
    else:
        # long double holds every int64 quotient exactly, so the assembled
        # float64 stays within half an ulp of the exact quotient
        quotients = quotients.astype(np.longdouble)
        with np.errstate(divide="ignore", invalid="ignore"):
            fractions = np.true_divide(remainders.astype(np.longdouble), counts.astype(np.longdouble))
        ret = (quotients + fractions).astype(np.float64)
        if fill is not None:
            ret[~present] = fill
        return ret
    if fill is not None and fill != 0:
        ret[~present] = fill
    return ret
