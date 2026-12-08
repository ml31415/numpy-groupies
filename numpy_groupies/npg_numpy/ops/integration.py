"""``trapezoid`` integrates the consecutive sample pairs of every group."""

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
    """
    Trapezoidal integration of each group, keeping the order of the input.

    With the constant sample spacing dx, the integral of a group collapses to
    dx * (sum(y) - (y[0] + y[n-1]) / 2), which spares the grouping sort and
    the pairwise products - the endpoints come from "first" and "last".

    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    trapezoid_op(group_idx, a, np.max(group_idx) + 1)
    >>> array([ 0. , 30.5,  0. ,  8. , 14.5,  0. ,  0. ,  7.5,  0. ])
    """
    # complex samples integrate to complex values, real ones stay float64
    dtype = dtype or (a.dtype if is_complex_input(a) else np.float64)
    # the helpers answer in the dtype of their own signature - the policy
    # above decides between the complex dtype of the samples and float64
    total = sum_op(group_idx, a, size, 0, dtype=dtype)
    # the ends of the groups of numbers are numbers
    first = cast("npt.NDArray[np.number]", first_op(group_idx, a, size, 0, dtype=dtype))
    last = cast("npt.NDArray[np.number]", last_op(group_idx, a, size, 0, dtype=dtype))
    ret = (total - 0.5 * (first + last)) * dx

    counts = np.bincount(group_idx, minlength=size)
    if np.any(counts < 2):
        # without a whole pair there is no extent, the group integrates to zero
        ret[counts < 2] = 0.0
    if np.any(counts == 0):
        ret[counts == 0] = fill_value
    return ret


# the operations of the module by the name of their function: the table the
# backend is put together from
OPS = {
    "trapezoid": trapezoid_op,
}
