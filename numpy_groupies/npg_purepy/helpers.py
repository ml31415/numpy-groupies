"""The helpers of the operations of the pure python implementation: what a value is, the order of values
python cannot compare, and the arithmetic of complex numbers, alike on every python version."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

from numpy_groupies.python_arithmetic import divide, is_real_number, round_to_float

OrderKey = Callable[[Any], Any]
Ordered = TypeVar("Ordered")


# the order of values python cannot compare: numpy's order of complex values


def is_complex(value: Any) -> bool:
    """Whether the value is complex, a numpy complex long double included."""
    return isinstance(value, complex) or getattr(getattr(value, "dtype", None), "kind", None) == "c"


def compose_complex_order(value: Any) -> tuple[Any, Any]:
    """numpy's order key of a complex value: (real, imag)."""
    return value.real, value.imag


def retry_in_numpy_order(
    ordered: Callable[[Any, OrderKey | None], Ordered], values_of: Callable[[Any], Iterable[Any]] | None = None
) -> Callable[[Any], Ordered]:
    """Wrap ``ordered(x, key)`` so that a group with complex values, which python cannot compare, is retried
    with numpy's (real, imag) key.
    """

    def in_numpy_order(x: Any) -> Ordered:
        try:
            return ordered(x, None)
        except TypeError:
            values = x if values_of is None else values_of(x)
            if not any(is_complex(val) for val in values):
                raise
            return ordered(x, compose_complex_order)

    return in_numpy_order


def is_preceding(value: Any, other: Any, order: OrderKey | None) -> bool:
    """Whether ``value`` comes before ``other``, by the key ``order`` where there is one."""
    if order is None:
        return bool(value < other)
    return bool(order(value) < order(other))


def compose_value_key(order: OrderKey | None) -> Callable[[tuple[Any, Any]], Any]:
    """The key ordering (position, value) pairs by the value, through ``order`` where there is one."""
    if order is None:
        return operator.itemgetter(1)
    return lambda pair: order(pair[1])


def extract_values_of_pairs(x_and_idx: Sequence[tuple[Any, Any]]) -> Iterable[Any]:
    return (val for _, val in x_and_idx)


# arithmetic


def compute_deviations(values: Sequence[Any]) -> list[float]:
    """The deviations of real values from their mean as floats, centered on the first value so equal values give
    exact zeros. Of python ints each deviation is exact and rounded to a float once, ``(n * dev - sum) / n`` of
    python ints, so values beyond 2**53 that float64 does not tell apart keep their deviations; a deviation
    beyond the floats is the infinity of its sign. Other values are rounded to floats first.
    ``compute_deviations([2**62, 2**62 + 1, 2**62 + 3, 2**62 + 7])`` is ``[-2.75, -1.75, 0.25, 4.25]``.
    """
    n = len(values)
    if all(isinstance(val, int) for val in values):
        int_devs = [val - values[0] for val in values]
        total = sum(int_devs)
        return [divide(n * dev - total, n) for dev in int_devs]
    floats = [round_to_float(val) for val in values]
    devs = [val - floats[0] for val in floats]
    mean = sum(devs) / n
    return [dev - mean for dev in devs]


def sum_squared_magnitudes(values: Iterable[Any]) -> Any:
    """The sum of the squared magnitudes of the values, exact for python ints; a complex value is squared as
    numpy squares it, ``re * re + im * im``. A square beyond the floats is an infinity, where python's ``**``
    raises an OverflowError.
    """
    return sum(val * val if is_real_number(val) else val.real * val.real + val.imag * val.imag for val in values)


def select_sum_start(values: Sequence[Any], real_zero: Any = 0) -> Any:
    """The zero a sum of the values starts at, alike on every python version: the complex zero for python
    complex values, so that a negative zero part stays as in numpy's sum (python adds a real and a complex
    number part by part from 3.14 on); ``real_zero`` for any other values."""
    return 0j if values and type(values[0]) is complex else real_zero


def multiply(value: Any, factor: Any) -> Any:
    """``value * factor``, alike on every python version: a python complex by a real factor part by part, two
    python complex numbers by numpy's plain formula ``(ac - bd) + (ad + bc)j``; a real value by any factor (a
    complex ``dx`` of a real group) as python multiplies them, a python int beyond the floats by a float as the
    infinity of its sign (``round_to_float``)."""
    if type(value) is not complex:
        try:
            return value * factor
        except OverflowError:
            return round_to_float(value) * factor
    if type(factor) is complex:
        return complex(
            value.real * factor.real - value.imag * factor.imag,
            value.real * factor.imag + value.imag * factor.real,
        )
    if is_real_number(factor):
        return complex(value.real * factor, value.imag * factor)
    return value * factor


def round_to_complex(value: Any) -> complex:
    """``complex(value)``, a python int rounded into its real part by ``round_to_float``."""
    if isinstance(value, int):
        return complex(round_to_float(value))
    return complex(value)


def power(value: float, exponent: float) -> float:
    """``value ** exponent`` of a python float as numpy's power gives it: an infinity where the power leaves the
    floats (negative for an odd power of a negative value), where python's ``**`` raises an OverflowError.
    ``power(1e120, 3)`` is ``inf``."""
    try:
        return math.pow(value, exponent)
    except OverflowError:
        return -math.inf if value < 0 and exponent % 2 == 1 else math.inf


def divide_floats(value: float, divisor: float) -> float:
    """``value / divisor`` of python floats as numpy divides them: by a zero an infinity of the sign of the
    quotient, a nan for a zero or a nan, where python raises a ZeroDivisionError.  ``divide_floats(0.0, 0.0)``
    is ``nan``."""
    if divisor != 0:
        return value / divisor
    if value == 0 or value != value:
        return math.nan
    return math.copysign(math.inf, value) * math.copysign(1.0, divisor)


def propagate_nan(reduction: Callable[[Sequence[Any]], Any]) -> Callable[[Sequence[Any]], Any]:
    """A reduction that returns the first nan of the group, if there is one (as np.min and np.max do), else the
    reduction."""

    def reduction_with_nan(values: Sequence[Any]) -> Any:
        for val in values:
            if val != val:
                return val
        return reduction(values)

    return reduction_with_nan
