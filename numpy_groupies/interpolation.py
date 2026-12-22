"""The value between the two neighbours of a median or a quantile, for the numpy and the pure python
implementation: numpy's ``_lerp``, made exact.

- the neighbours are python numbers: integers neither wrap nor round before their sum or difference
- the middle of two integers is their exact sum, halved and rounded once
- where python ints leave the floats on the way (the pure python implementation), the exact value is rounded once,
  and a value beyond the floats is the infinity of its sign
- below a half the value grows from the lower neighbour, from a half on it shrinks from the upper one
- where the difference overflows (an infinity, floats too far apart), the weighted sum is taken
- complex neighbours part by part (C99 Annex G, mixed-mode arithmetic): a nan or an infinity stays in its part,
  on every python version

The numba counterpart is ``npg_numba.ops.order``.  No numpy import: the pure python implementation runs without it.
"""

import cmath
from fractions import Fraction
from typing import TYPE_CHECKING, Any, SupportsFloat, SupportsInt, TypeAlias, cast

from numpy_groupies.npg_purepy.helpers import divide

if TYPE_CHECKING:
    import numpy as np

# a value of a group: a python or numpy number (a type for the checker only)
Number: TypeAlias = "int | float | complex | np.number | np.bool_"
# the value to compute with: the python number of its kind, or a numpy float wider than python's
PythonNumber: TypeAlias = "int | float | complex | np.floating | np.complexfloating"


def _as_python_number(value: Number) -> PythonNumber:
    """A numpy number as the python number of its kind; a long double and other values as they are."""
    dtype: Any = getattr(value, "dtype", None)
    kind = getattr(dtype, "kind", None)
    if kind in ("b", "i", "u"):
        return int(cast("SupportsInt", value))
    if kind == "f" and dtype.itemsize <= 8:
        return float(cast("SupportsFloat", value))
    if kind == "c" and dtype.itemsize <= 16:
        return complex(value)
    return cast("PythonNumber", value)


def _is_complex(value: PythonNumber) -> bool:
    """Whether the number is a complex one, also of a numpy dtype wider than python's."""
    return isinstance(value, complex) or getattr(getattr(value, "dtype", None), "kind", None) == "c"


def _compose_complex(like: PythonNumber, real: PythonNumber, imag: PythonNumber) -> PythonNumber:
    """The complex number of the type of ``like`` with the two parts, set apart: an addition of them would
    turn a nan or an infinity of one part into a nan of the other."""
    if not hasattr(like, "dtype"):
        return complex(cast("float", real), cast("float", imag))
    # a numpy complex wider than python's
    number = cast("np.complexfloating", like).__array__().copy()
    number.real = real
    number.imag = imag
    return cast("np.complexfloating", number[()])


def interpolate(lower: Number, upper: Number, gamma: float) -> PythonNumber:
    """The value a fraction ``gamma`` of the way from ``lower`` to ``upper`` (see the module docstring)."""
    low, high = _as_python_number(lower), _as_python_number(upper)
    # (a numpy fraction would take the arithmetic back to numpy)
    gamma = float(gamma)
    if _is_complex(low) or _is_complex(high):
        real = interpolate(low.real, high.real, gamma)
        imag = interpolate(low.imag, high.imag, gamma)
        return _compose_complex(low if _is_complex(low) else high, real, imag)
    if isinstance(low, int) and isinstance(high, int):
        if gamma == 0.5:
            return cast("float", divide(low + high, 2))
        try:
            return _lerp(low, high, gamma)
        except OverflowError:
            exact = low + (high - low) * Fraction(gamma)
            return cast("float", divide(exact.numerator, exact.denominator))
    return _lerp(low, high, gamma)


def _lerp(low: PythonNumber, high: PythonNumber, gamma: float) -> PythonNumber:
    """numpy's ``_lerp`` of two real numbers: from the lower one below a half, from the upper one from a half on;
    where their difference is not finite, the weighted sum."""
    diff = high - low
    if not cmath.isfinite(diff):
        return low * (1.0 - gamma) + high * gamma
    if gamma < 0.5:
        return low + diff * gamma
    return high - diff * (1.0 - gamma)
