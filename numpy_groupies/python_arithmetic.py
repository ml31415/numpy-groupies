"""The arithmetic of python numbers that more than one implementation needs: a quotient and a float of python ints
beyond the floats as the infinity of their sign, where python raises an OverflowError, and a python complex divided
by a real number part by part.  No numpy import: the pure python implementation runs without it."""

import math
from typing import Any


def is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float))


def divide(value: Any, divisor: Any) -> Any:
    """``value / divisor``, alike on every python version: a python complex by a real number part by part. A
    quotient of python ints beyond the floats is the infinity of its sign, as a float overflow gives it, where
    python raises an OverflowError: ``divide(2**1100 + 1, 2)`` is ``inf``."""
    if type(value) is complex and is_real_number(divisor):
        return complex(value.real / divisor, value.imag / divisor)
    try:
        return value / divisor
    except OverflowError:
        return -math.inf if (value < 0) != (divisor < 0) else math.inf


def round_to_float(value: Any) -> float:
    """``float(value)``, rounded as a float overflow rounds: a python int beyond the floats is the infinity of its
    sign, where python raises an OverflowError. ``round_to_float(-(2**1100))`` is ``-inf``."""
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf
