"""The value between the two neighbours of a median or a quantile, the way the
numpy backend and the pure python one take it.

The rule is numpy's own ``_lerp``, made exact where numpy's arithmetic is not:

- the neighbours are taken as python numbers - two integers then neither wrap
  in their own dtype (int8 100 + 100, int64 max - min) nor round in float64
  before their sum or their difference is taken, and a bool adds as a number;
- the middle of two integers is their exact sum, halved and rounded once;
- the value a fraction of the way is grown from the lower neighbour below a
  half and shrunk from the upper one from a half on, as numpy's ``_lerp`` does,
  so that a fraction of one answers the upper neighbour itself;
- two floats further apart than the largest float, or a number and an
  infinity, overflow their difference: their weighted sum does not, and it is
  the infinity where there is one (numpy answers ``inf`` or a nan).

The numba backend carries the same rule compiled (``npg_numba.ops.order``).
The module knows no numpy: the pure python backend runs without it.
"""

import cmath
from typing import Any


def as_python_number(value: Any) -> Any:
    """A number of numpy as the python number of its kind - an integer or a
    bool as the python integer, a float as the python float, a complex value
    as the python complex one; every other value as it is, and so is a float
    wider than the python one (a long double), whose bits it would cut."""
    dtype: Any = getattr(value, "dtype", None)
    kind = getattr(dtype, "kind", None)
    if kind in ("b", "i", "u"):
        return int(value)
    if kind == "f" and dtype.itemsize <= 8:
        return float(value)
    if kind == "c" and dtype.itemsize <= 16:
        return complex(value)
    return value


def interpolate(lower: Any, upper: Any, gamma: float) -> Any:
    """The value a fraction ``gamma`` of the way from ``lower`` to ``upper``,
    the two neighbours of the position of a median or a quantile (see the
    module docstring).  ``cmath`` asks a complex difference whether it is
    finite without its magnitude, which overflows of its own."""
    lower, upper = as_python_number(lower), as_python_number(upper)
    # (a fraction of numpy, which the position of a group may hand in, would
    # take the arithmetic back to the numbers of numpy)
    gamma = float(gamma)
    if isinstance(lower, int) and isinstance(upper, int) and gamma == 0.5:
        return (lower + upper) / 2
    diff = upper - lower
    if not cmath.isfinite(diff):
        return lower * (1.0 - gamma) + upper * gamma
    if gamma < 0.5:
        return lower + diff * gamma
    return upper - diff * (1.0 - gamma)
