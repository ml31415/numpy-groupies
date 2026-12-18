"""``trapezoid``: the trapezoidal integral of every group."""

from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_complex_input
from numpy_groupies.npg_numpy.ops.reductions import first_op, last_op, sum_op
from numpy_groupies.typing import AScalar


def trapezoid_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
    dx: float = 1.0,
) -> npt.NDArray[np.number]:
    """The trapezoidal integral of every group in input order: with a constant ``dx`` it is
    ``dx * (sum(y) - (y[0] + y[-1]) / 2)``, so no sort is needed. Groups of one value give 0, empty groups the fill.
    """
    # complex samples integrate to complex values, real ones stay float64
    dtype = dtype or (a.dtype if is_complex_input(a) else np.float64)
    total = sum_op(group_idx, a, size, 0, dtype=dtype)
    first = cast("npt.NDArray[np.number]", first_op(group_idx, a, size, 0, dtype=dtype))
    last = cast("npt.NDArray[np.number]", last_op(group_idx, a, size, 0, dtype=dtype))
    ret = (total - 0.5 * (first + last)) * dx

    counts = np.bincount(group_idx, minlength=size)
    if np.any(counts < 2):
        ret[counts < 2] = 0.0
    if np.any(counts == 0):
        ret[counts == 0] = fill_value
    return ret


OPS = {
    "trapezoid": trapezoid_op,
}
