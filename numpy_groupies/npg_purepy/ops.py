"""The operations of the pure python implementation, one per function, computed with python numbers."""

from __future__ import annotations

import functools
import itertools
import math
import numbers
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

from numpy_groupies.interpolation import interpolate
from numpy_groupies.validation import MOMENTS_NOT_FOR_COMPLEX, check_quantile_arguments

_OrderKey = Callable[[Any], Any]
_Ordered = TypeVar("_Ordered")

# the warnings of numpy scalars about a nan or an infinity their arithmetic makes (#291)
ARITHMETIC_WARNINGS = "(invalid value|overflow|divide by zero) encountered"


def _exact_integers(x: Sequence[Any]) -> list[int] | None:
    """The values as python ints where all are integers or flags, else None: python ints do not wrap,
    and a sum, a running sum or a product of flags is an integer (#302)."""
    if all(_is_integer(val) for val in x):
        return [int(val) for val in x]
    return None


def _sum(x: Sequence[Any]) -> Any:
    ints = _exact_integers(x)
    return sum(x) if ints is None else sum(ints)


def _nunique(x: Sequence[Any]) -> int:
    """The number of distinct values of the group; all nans count as one."""
    distinct: set[Any] = set()
    nans = 0
    for val in x:
        if val != val:
            nans = 1
        else:
            distinct.add(val)
    return len(distinct) + nans


def _last(x: Sequence[Any]) -> Any:
    return x[-1]


def _first(x: Sequence[Any]) -> Any:
    return x[0]


def _array(x: Sequence[Any]) -> Sequence[Any]:
    return x


def _mean(x: Sequence[Any]) -> Any:
    ints = _exact_integers(x)
    return sum(x) / len(x) if ints is None else sum(ints) / len(x)


def _median(x: Sequence[Any]) -> Any:
    if any(v != v for v in x):
        # a nan poisons the group, shaped like the values (complex for a complex group)
        return x[0] * math.nan
    srt = _sorted_values(x)
    mid = len(srt) // 2
    if len(srt) % 2 == 1:
        return srt[mid]
    # the middle of the two middles, exact for integers (``interpolation``)
    return interpolate(srt[mid - 1], srt[mid], 0.5)


def _deviations(values: list[float]) -> list[float]:
    """Deviations from the mean, centered on the first value so equal values give exact zeros."""
    origin = values[0]
    devs = [val - origin for val in values]
    mean = sum(devs) / len(devs)
    return [dev - mean for dev in devs]


def _is_complex(value: Any) -> bool:
    """Whether the value is complex, a numpy complex64 included."""
    return isinstance(value, complex) or getattr(getattr(value, "dtype", None), "kind", None) == "c"


def _complex_order(value: Any) -> tuple[Any, Any]:
    """numpy's order key of a complex value: (real, imag)."""
    return value.real, value.imag


def _in_numpy_order(
    ordered: Callable[[Any, _OrderKey | None], _Ordered], values_of: Callable[[Any], Iterable[Any]] | None = None
) -> Callable[[Any], _Ordered]:
    """Wrap ``ordered(x, key)`` so that a group with complex values, which python cannot compare, is retried
    with numpy's (real, imag) key.
    """

    def in_numpy_order(x: Any) -> _Ordered:
        try:
            return ordered(x, None)
        except TypeError:
            values = x if values_of is None else values_of(x)
            if not any(_is_complex(val) for val in values):
                raise
            return ordered(x, _complex_order)

    return in_numpy_order


def _precedes(value: Any, other: Any, order: _OrderKey | None) -> bool:
    """Whether ``value`` comes before ``other``, by the key ``order`` where there is one."""
    if order is None:
        return bool(value < other)
    return bool(order(value) < order(other))


def _skew(x: Sequence[Any]) -> Any:
    """The skewness of the values of one group, pandas-corrected for size."""
    if any(_is_complex(val) for val in x):
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    n = len(x)
    if n < 3:
        return float("nan")
    devs = _deviations([float(val) for val in x])
    s2 = sum(dev * dev for dev in devs)
    if s2 == 0:
        return 0.0
    s3 = sum(dev**3 for dev in devs)
    return n * math.sqrt(n - 1) / (n - 2) * s3 / s2**1.5


def _kurt(x: Sequence[Any]) -> Any:
    """The excess kurtosis of the values of one group, pandas-corrected."""
    if any(_is_complex(val) for val in x):
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    n = len(x)
    if n < 4:
        return float("nan")
    devs = _deviations([float(val) for val in x])
    s2 = sum(dev * dev for dev in devs)
    if s2 == 0:
        return 0.0
    s4 = sum(dev**4 for dev in devs)
    return n * (n + 1) * (n - 1) * s4 / ((n - 2) * (n - 3) * s2**2) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))


def _trapezoid(x: Sequence[Any], dx: float = 1.0) -> float:
    s = 0.0
    for prev, cur in itertools.pairwise(x):
        s += 0.5 * (prev + cur)
    return s * dx


def _var(x: Sequence[Any], ddof: int = 0) -> Any:
    # squared magnitudes give a real result like np.var; integers are centered on their first value, exactly
    if len(x) - ddof <= 0:
        # no degrees of freedom: the group takes the fill
        return None
    ints = _exact_integers(x)
    if ints is not None:
        origin = ints[0]
        devs = [val - origin for val in ints]
        mean = sum(devs) / len(devs)
        return sum(abs(dev - mean) ** 2 for dev in devs) / (len(x) - ddof)
    mean = _mean(x)
    return sum(abs(xx - mean) ** 2 for xx in x) / (len(x) - ddof)


def _std(x: Sequence[Any], ddof: int = 0) -> Any:
    var = _var(x, ddof=ddof)
    if var is None:
        return None
    return math.sqrt(var)


def _sum_of_squares(x: Sequence[Any]) -> Any:
    """The sum of the squared magnitudes of the group, exact for python ints."""
    ints = _exact_integers(x)
    if ints is not None:
        return sum(val * val for val in ints)
    return sum(abs(xx) ** 2 for xx in x)


_PYTHON_NUMBERS = (int, float, complex)


def _multiply(left: Any, right: Any) -> Any:
    """Product of two values; python complex numbers use numpy's plain formula ``(ac - bd) + (ad + bc)j``
    (#306), since python 3.14 multiplies them differently. 1 is no identity of that product:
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


def _multiplication_of(values: Sequence[Any]) -> Callable[[Any, Any], Any]:
    """``_multiply`` where a python complex is among the values, ``operator.mul`` otherwise."""
    return _multiply if complex in map(type, values) else operator.mul


def _prod(x: Sequence[Any]) -> Any:
    # python ints do not wrap
    ints = _exact_integers(x)
    if ints is not None:
        return math.prod(ints)
    # numpy's complex product starts at 1+0j (``_multiply``)
    if any(_is_complex(val) for val in x):
        return functools.reduce(_multiply, x, 1 + 0j)
    return functools.reduce(operator.mul, x)


def _anynan(x: Sequence[Any]) -> bool:
    return any(xx != xx for xx in x)


def _allnan(x: Sequence[Any]) -> bool:
    return all(xx != xx for xx in x)


def _min_in(x: Sequence[Any], order: _OrderKey | None) -> Any:
    return min(x, key=order)


def _max_in(x: Sequence[Any], order: _OrderKey | None) -> Any:
    return max(x, key=order)


def _by_value(order: _OrderKey | None) -> Callable[[tuple[Any, Any]], Any]:
    """The key ordering (position, value) pairs by the value, through ``order`` where there is one."""
    if order is None:
        return operator.itemgetter(1)
    return lambda pair: order(pair[1])


def _argmax_in(x_and_idx: Sequence[tuple[Any, Any]], order: _OrderKey | None) -> Any:
    return max(x_and_idx, key=_by_value(order))[0]


def _argmin_in(x_and_idx: Sequence[tuple[Any, Any]], order: _OrderKey | None) -> Any:
    return min(x_and_idx, key=_by_value(order))[0]


def _values_of_pairs(x_and_idx: Sequence[tuple[Any, Any]]) -> Iterable[Any]:
    return (val for _, val in x_and_idx)


_min = _in_numpy_order(_min_in)
_max = _in_numpy_order(_max_in)
_argmax = _in_numpy_order(_argmax_in, _values_of_pairs)
_argmin = _in_numpy_order(_argmin_in, _values_of_pairs)


# the position functions take (position, value) pairs
_TAKES_INDEX_FIRST = (_argmax, _argmin)


def _sort(group_idx: Sequence[int], a: Sequence[Any], reverse: bool = False) -> list[Any]:
    def _argsort(unordered: Sequence[Any]) -> list[int]:
        return sorted(range(len(unordered)), key=lambda k: unordered[k])

    # sorted ascending, each group's run reversed after; the nan flag is asked before the value (a nan
    # compares neither smaller nor greater), which moves the nans behind the values of their group
    poisoned = [val != val for val in a]

    def _argsort_in(values: Sequence[Any], order: _OrderKey | None) -> list[int]:
        keyed = values if order is None else [order(val) for val in values]
        return _argsort(list(zip(group_idx, poisoned, keyed)))

    sortidx = _in_numpy_order(_argsort_in)(a)
    revidx = _argsort(_argsort(group_idx))
    a_srt = [a[si] for si in sortidx]
    if reverse:
        labels = [group_idx[si] for si in sortidx]
        trailing = [poisoned[si] for si in sortidx]
        begin = 0
        while begin < len(a_srt):
            end = begin
            while end + 1 < len(a_srt) and labels[end + 1] == labels[begin]:
                end += 1
            # the nans stay last
            last = end + 1
            while last > begin and trailing[last - 1]:
                last -= 1
            a_srt[begin:last] = reversed(a_srt[begin:last])
            begin = end + 1
    return [a_srt[ri] for ri in revidx]


def _topk(x: Sequence[Any], k: int, largest: bool, fill_value: Any) -> list[Any]:
    """The k largest (or smallest) values of the group, nans left out; places beyond its values hold the fill."""
    values = [val for val in x if val == val]
    ordered = _sorted_values(values)
    if largest:
        ordered = ordered[::-1]
    if len(ordered) < k:
        ordered = ordered + [fill_value] * (k - len(ordered))
    return ordered[:k]


def _mode(x: Sequence[Any]) -> Any:
    """The most frequent value of the group, the smallest on a tie, nans left out; None (the fill) for only nans."""
    counts: dict[Any, int] = {}
    for val in x:
        if val != val:
            continue
        counts[val] = counts.get(val, 0) + 1
    return _most_frequent(counts)


def _most_frequent_in(counts: dict[Any, int], order: _OrderKey | None) -> Any:
    """The value counted most often, the smallest on a tie."""
    best_value = None
    best_count = 0
    for value, count in counts.items():
        if count > best_count or (count == best_count and _precedes(value, best_value, order)):
            best_value, best_count = value, count
    return best_value


_most_frequent = _in_numpy_order(_most_frequent_in)


def _propagate_nan(reduction: Callable[[Sequence[Any]], Any]) -> Callable[[Sequence[Any]], Any]:
    """A reduction whose answer is the first nan of the group, if any (as np.min and np.max)."""

    def reduction_with_nan(values: Sequence[Any]) -> Any:
        for val in values:
            if val != val:
                return val
        return reduction(values)

    return reduction_with_nan


def _sorted_values_in(x: Sequence[Any], order: _OrderKey | None) -> list[Any]:
    return sorted(x, key=order)


# the values of a group in numpy's order
_sorted_values = _in_numpy_order(_sorted_values_in)


def _quantile_neighbours(count: int, q: float, method: str) -> tuple[int, int, float]:
    """The indices of the two sorted values a quantile falls between and the fraction between them; one index
    twice where the method picks a value.
    """
    pos = q * (count - 1)
    lower_index = math.floor(pos)
    upper_index = math.ceil(pos)
    if method == "nearest":
        # numpy rounds half to even
        nearest = min(round(pos), count - 1)
        return nearest, nearest, 0.0
    if method == "lower":
        return lower_index, lower_index, 0.0
    if method == "higher":
        return upper_index, upper_index, 0.0
    return lower_index, upper_index, 0.5 if method == "midpoint" else pos - lower_index


def _quantile(x: Sequence[Any], q: float = 0.5, method: str = "linear") -> Any:
    """The quantile of the group as numpy computes it; a nan poisons the group."""
    check_quantile_arguments("quantile", q, method)
    if any(val != val for val in x):
        # any nan poisons the whole group, shaped like the values
        return x[0] * math.nan
    values = _sorted_values(x)
    lower_index, upper_index, gamma = _quantile_neighbours(len(values), q, method)
    if lower_index == upper_index:
        # a value of the group, as a float like the other backends answer it
        return values[lower_index] * 1.0
    # exact for integers (``interpolation``)
    return interpolate(values[lower_index], values[upper_index], gamma)


def _percentile(x: Sequence[Any], q: float = 50.0, method: str = "linear") -> Any:
    """The quantile in percent."""
    return _quantile(x, q / 100.0, method=method)


def _is_integer(value: Any) -> bool:
    """Whether the value is an integer, a numpy bool included (no Integral, adds as a logical or)."""
    return isinstance(value, numbers.Integral) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def _widened(x: Sequence[Any]) -> list[Any]:
    """The values of the group, integers and flags as python ints."""
    ints = _exact_integers(x)
    return list(x) if ints is None else ints


def _cumsum(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running sum of the group; a nan carries."""
    # the first value starts the sum as it is (0 + -0.0 is 0.0)
    return list(itertools.accumulate(_widened(x)))


def _nancumsum(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running sum of the group, a nan counted as 0 (as ``np.nancumsum``)."""
    return list(itertools.accumulate(val if val == val else 0 for val in _widened(x)))


def _cumprod(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running product of the group, started by its first value (``_multiply``)."""
    values = _widened(x)
    return list(itertools.accumulate(values, _multiplication_of(values)))


def _nancumprod(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running product of the group, nans left out; places before the first value hold 1."""
    out: list[Any] = []
    running: Any = 1
    seen = False
    values = _widened(x)
    multiply = _multiplication_of(values)
    for val in values:
        if val == val:
            running = multiply(running, val) if seen else val
            seen = True
        out.append(running)
    return out


def _cum_extreme(kind: str, skip_nan: bool) -> Callable[..., list[Any]]:
    """The running extreme of a group, started by the fill value; the nan form skips nans, so places before
    the first value hold the fill.
    """

    def one_group(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
        return running_extremes((x, fill_value))

    def running_extremes_in(x_and_fill: tuple[Sequence[Any], Any], order: _OrderKey | None) -> list[Any]:
        x, fill_value = x_and_fill
        is_max = kind == "max"
        out: list[Any] = []
        running: Any = fill_value
        seen = False
        for val in x:
            if seen and running != running:
                # a nan carries: 3+0j > 2+nanj in numpy's complex order
                out.append(running)
                continue
            if val != val:
                if skip_nan:
                    out.append(running)
                    continue
                running = val
                seen = True
                out.append(running)
                continue
            if not seen:
                running = val
            elif order is None:
                if val > running if is_max else val < running:
                    running = val
            elif order(val) > order(running) if is_max else order(val) < order(running):
                running = val
            seen = True
            out.append(running)
        return out

    running_extremes = _in_numpy_order(running_extremes_in, operator.itemgetter(0))
    one_group.__name__ = f"{'nan' if skip_nan else ''}cum{kind}"
    return one_group


_cummin = _cum_extreme("min", skip_nan=False)
_cummax = _cum_extreme("max", skip_nan=False)
_nancummin = _cum_extreme("min", skip_nan=True)
_nancummax = _cum_extreme("max", skip_nan=True)


# the operations by function name
OPS: dict[str, Callable[..., Any]] = {
    "min": _propagate_nan(_min),
    "max": _propagate_nan(_max),
    "sum": _sum,
    "prod": _prod,
    "last": _last,
    "first": _first,
    "all": all,
    "any": any,
    "mean": _mean,
    "median": _median,
    "quantile": _quantile,
    "percentile": _percentile,
    "trapezoid": _trapezoid,
    "std": _std,
    "var": _var,
    "sumofsquares": _sum_of_squares,
    "cumsum": _cumsum,
    "nancumsum": _nancumsum,
    "cumprod": _cumprod,
    "nancumprod": _nancumprod,
    "cummin": _cummin,
    "nancummin": _nancummin,
    "cummax": _cummax,
    "nancummax": _nancummax,
    "skew": _propagate_nan(_skew),
    "kurt": _propagate_nan(_kurt),
    "anynan": _anynan,
    "allnan": _allnan,
    "sort": _sort,
    "topk": _topk,
    "array": _array,
    "argmax": _argmax,
    "argmin": _argmin,
    "len": len,
    "nunique": _nunique,
    "mode": _mode,
}

# the running functions: one value per input item, in input order
_ONE_PER_ITEM = (_cumsum, _nancumsum, _cumprod, _nancumprod, _cummin, _cummax, _nancummin, _nancummax)
