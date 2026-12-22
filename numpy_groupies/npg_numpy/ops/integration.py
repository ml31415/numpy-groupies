"""``trapezoid``: the trapezoidal integral of every group."""

from typing import cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_complex_input, resolve_output_dtype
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
    dtype = np.dtype(dtype or (a.dtype if is_complex_input(a) else np.float64))
    # integer samples of a float64 result add up in the integer dtype of their sum, which wraps in 64 bits as
    # numpy's does, and turn into floats once; another dtype, asked for or widened for the fill, takes the
    # samples themselves, as in the reference
    should_add_as_integers = a.dtype.kind in "iu" and dtype == np.float64
    # a float16 result is computed in float32 and rounded once, as numba computes it; real samples in a
    # complex dtype in the float dtype of its parts, so that the imaginary part of a nan or an infinity is 0
    if dtype == np.float16:
        computing_dtype: np.dtype = np.dtype(np.float32)
    elif dtype.kind == "c" and not is_complex_input(a):
        computing_dtype = np.finfo(dtype).dtype
    else:
        computing_dtype = dtype
    adding_dtype = resolve_output_dtype(None, "sum", a.dtype, a.size) if should_add_as_integers else computing_dtype
    total = sum_op(group_idx, a, size, 0, dtype=adding_dtype)
    first = cast("npt.NDArray[np.number]", first_op(group_idx, a, size, 0, dtype=adding_dtype))
    last = cast("npt.NDArray[np.number]", last_op(group_idx, a, size, 0, dtype=adding_dtype))
    computed = total.astype(computing_dtype, copy=False) - 0.5 * (first + last).astype(computing_dtype, copy=False)
    ret = (computed * dx).astype(dtype, copy=False)

    counts = np.bincount(group_idx, minlength=size)
    if np.any(counts < 2):
        ret[counts < 2] = 0.0
    if np.any(counts == 0):
        ret[counts == 0] = fill_value
    return ret


OPS = {
    "trapezoid": trapezoid_op,
}
