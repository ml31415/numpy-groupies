"""The helpers of the operations of the pure python implementation: what a value is, the order of values
python cannot compare, and the arithmetic python numbers and numpy scalars do not share."""

from __future__ import annotations

import numbers
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

OrderKey = Callable[[Any], Any]
Ordered = TypeVar("Ordered")


# integers and flags: python ints do not wrap


def is_integer(value: Any) -> bool:
    """Whether the value is an integer; a numpy bool counts as one although it is no ``numbers.Integral``."""
    return isinstance(value, numbers.Integral) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def extract_exact_integers(x: Sequence[Any]) -> list[int] | None:
    """The values as python ints where all are integers or flags, else None: python ints do not wrap,
    and a sum, a running sum or a product of flags is an integer."""
    if all(is_integer(val) for val in x):
        return [int(val) for val in x]
    return None


def widen_integers(x: Sequence[Any]) -> list[Any]:
    """The values of the group, integers and flags as python ints."""
    ints = extract_exact_integers(x)
    return list(x) if ints is None else ints


# the order of values python cannot compare: numpy's order of complex values


def is_complex(value: Any) -> bool:
    """Whether the value is complex, a numpy complex64 included."""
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


def compute_deviations(values: list[float]) -> list[float]:
    """Deviations from the mean, centered on the first value so equal values give exact zeros."""
    origin = values[0]
    devs = [val - origin for val in values]
    mean = sum(devs) / len(devs)
    return [dev - mean for dev in devs]


_PYTHON_NUMBERS = (int, float, complex)


def multiply(left: Any, right: Any) -> Any:
    """Product of two values; python complex numbers use numpy's plain formula ``(ac - bd) + (ad + bc)j``,
    where python 3.14 and later multiply differently. 1 is no identity of that product:
    ``(1+0j) * (inf+infj)`` is ``nan+nanj``.
    """
    if type(left) is not complex and type(right) is not complex:
        return left * right
    if hasattr(right, "dtype"):
        return right * left
    if hasattr(left, "dtype") or not isinstance(left, _PYTHON_NUMBERS) or not isinstance(right, _PYTHON_NUMBERS):
        # a fraction or a decimal keeps python's multiplication
        return left * right
    left, right = complex(left), complex(right)
    return complex(
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real,
    )


def resolve_multiplication(values: Sequence[Any]) -> Callable[[Any, Any], Any]:
    """``multiply`` where a python complex is among the values, ``operator.mul`` otherwise."""
    return multiply if complex in map(type, values) else operator.mul


def propagate_nan(reduction: Callable[[Sequence[Any]], Any]) -> Callable[[Sequence[Any]], Any]:
    """A reduction that returns the first nan of the group, if there is one (as np.min and np.max do), else the
    reduction."""

    def reduction_with_nan(values: Sequence[Any]) -> Any:
        for val in values:
            if val != val:
                return val
        return reduction(values)

    return reduction_with_nan
