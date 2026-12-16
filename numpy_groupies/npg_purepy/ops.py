"""The operations of the pure python implementation: one per function of the
package, computed with python numbers and sequences - no numpy in sight."""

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

# the key of an order of values, and what is computed in it
_OrderKey = Callable[[Any], Any]
_Ordered = TypeVar("_Ordered")

# the warnings the scalars of numpy give where their arithmetic makes a nan or
# an infinity - the answer of a group, and no fault of the call (#291)
ARITHMETIC_WARNINGS = "(invalid value|overflow|divide by zero) encountered"


def _sum(x: Sequence[Any]) -> Any:
    # python ints do not wrap, numpy integer scalars do (np.bool_ is not Integral)
    if all(isinstance(val, numbers.Integral) for val in x):
        return sum(int(val) for val in x)
    return sum(x)


def _nunique(x: Sequence[Any]) -> int:
    """The number of distinct values of the group, the nans as one value."""
    distinct: set[Any] = set()
    nans = 0
    for val in x:
        if val != val:  # val != val - np.isnan does not cover ints and objects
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
    # python ints stay exact, numpy integer scalars would wrap (NEP 50)
    if all(isinstance(val, numbers.Integral) for val in x):
        return sum(int(val) for val in x) / len(x)
    return sum(x) / len(x)


def _median(x: Sequence[Any]) -> Any:
    if any(v != v for v in x):
        # any nan poisons the whole group, shaped like the values (x[0] * nan
        # answers a complex group with a complex nan, as np.median does)
        return x[0] * math.nan
    # (the complex values in numpy's lexicographic order, as the quantile orders them)
    srt = _sorted_values(x)
    mid = len(srt) // 2
    if len(srt) % 2 == 1:
        return srt[mid]
    # the middle of the two middles, as the quantile takes it (exact for the
    # integers, no overflow at the ends of the floats)
    return interpolate(srt[mid - 1], srt[mid], 0.5)


def _deviations(values: list[float]) -> list[float]:
    """The deviations of the values of one group from their mean.

    The group is centered on its first value first, the mean of those
    deviations is taken off as well - the raw mean would leave the moments
    of a group without spread as the noise of an ulp instead of zero.
    """
    origin = values[0]
    devs = [val - origin for val in values]
    mean = sum(devs) / len(devs)
    return [dev - mean for dev in devs]


def _is_complex(value: Any) -> bool:
    """Whether the value is a complex one - of numpy's as well, whose narrow
    complex64 is no python complex."""
    return isinstance(value, complex) or getattr(getattr(value, "dtype", None), "kind", None) == "c"


def _complex_order(value: Any) -> tuple[Any, Any]:
    """The place of a number among complex ones, as numpy orders them: by the
    real part, the imaginary part breaking the tie - a real number is one
    without an imaginary part."""
    return value.real, value.imag


def _in_numpy_order(
    ordered: Callable[[Any, _OrderKey | None], _Ordered], values_of: Callable[[Any], Iterable[Any]] | None = None
) -> Callable[[Any], _Ordered]:
    """The function of a group that ``ordered`` computes in the order numpy
    gives its values.

    ``ordered(x, order)`` takes the key to order the values by: first
    none, the values compared as python compares them.  Python compares no
    complex number of its own, and refuses with a ``TypeError``; where one
    is among the values of ``x`` (``values_of(x)``, ``x`` itself by
    default), ``ordered`` is asked again with the lexicographic key of numpy
    (``_complex_order``).  Any other refusal is python's own.  The values
    numpy orders itself - real numbers, numpy's complex ones - pay for no
    key, and the call of a group no packing of arguments.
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
    """Whether the value comes before the other one in the order of their
    group, by the key ``order`` where there is one."""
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
    # trapezoidal integration over the group, in array order
    s = 0.0
    for prev, cur in itertools.pairwise(x):
        s += 0.5 * (prev + cur)
    return s * dx


def _var(x: Sequence[Any], ddof: int = 0) -> Any:
    # squared magnitude, so complex values give a real result like np.var;
    # integer input is centered on its first value in python ints, which
    # keeps the deviations exact
    if len(x) - ddof <= 0:
        # no degrees of freedom - the group takes the fill value
        return None
    if all(isinstance(val, numbers.Integral) for val in x):
        origin = int(x[0])
        devs = [int(val) - origin for val in x]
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
    """The sum of the squared values of one group, exact for python ints."""
    if all(isinstance(val, numbers.Integral) for val in x):
        return sum(int(val) * int(val) for val in x)
    return sum(abs(xx) ** 2 for xx in x)


# the numbers of python the formula of numpy takes - a bool is an int
_PYTHON_NUMBERS = (int, float, complex)


def _multiply(left: Any, right: Any) -> Any:
    """The product of two values, a complex one by numpy's plain formula
    ``(ac - bd) + (ad + bc)j`` (#306).

    Python multiplies its complex numbers by a formula of its own, which from
    3.14 on recovers an infinity: ``2 * (inf+infj)`` is ``inf+infj`` there and
    ``nan+nanj`` in numpy.  Two python numbers are multiplied by numpy's
    formula here; a scalar of numpy is asked first, since it multiplies by that
    formula itself (python would ask a complex number of its own first, which
    takes a float of numpy for one of python's).  A product without a complex
    number of python is no business of python's complex arithmetic.
    """
    if type(left) is not complex and type(right) is not complex:
        return left * right
    if hasattr(right, "dtype"):
        return right * left
    if hasattr(left, "dtype") or not isinstance(left, _PYTHON_NUMBERS) or not isinstance(right, _PYTHON_NUMBERS):
        # (a number of another kind - a fraction, a decimal - keeps the
        # multiplication python gives it, or its refusal)
        return left * right
    left, right = complex(left), complex(right)
    return complex(
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real,
    )


def _multiplication_of(values: Sequence[Any]) -> Callable[[Any, Any], Any]:
    """The multiplication of the values of a group: ``_multiply`` where a
    complex number of python is among them, python's own otherwise - asked
    once per group, not per product."""
    return _multiply if complex in map(type, values) else operator.mul


def _prod(x: Sequence[Any]) -> Any:
    # the multiplicative counterpart of _sum: python ints do not wrap
    if all(isinstance(val, numbers.Integral) for val in x):
        r = 1
        for xx in x:
            r *= int(xx)
        return r
    # numpy's product of a group starts at the identity 1+0j and multiplies
    # every value into it, unlike its running product.  For a complex value
    # multiplying the 1+0j in changes it - (1+0j) * (inf+infj) is nan+nanj,
    # (1+0j) * (-0-2j) is 0-2j; for a real one it does not, and the first
    # value keeps its type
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
    """The key that orders pairs of a position and a value by the value, in
    the order of the key ``order`` where there is one."""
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


# the two that name a position take the index of the value as their first
# argument - the aggregate asks for it
_TAKES_INDEX_FIRST = (_argmax, _argmin)


def _sort(group_idx: Sequence[int], a: Sequence[Any], reverse: bool = False) -> list[Any]:
    def _argsort(unordered: Sequence[Any]) -> list[int]:
        return sorted(range(len(unordered)), key=lambda k: unordered[k])

    # a descending key is not order reversing for the integral dtypes, and
    # plain lists cannot be negated at all - so sort ascending and flip
    # each group's run afterwards
    # a nan compares neither smaller nor greater, so sorted() would leave it
    # wherever it sits; asking for the nan before the value settles every
    # comparison and moves the nans behind the values of the group
    poisoned = [val != val for val in a]

    def _argsort_in(values: Sequence[Any], order: _OrderKey | None) -> list[int]:
        keyed = values if order is None else [order(val) for val in values]
        return _argsort(list(zip(group_idx, poisoned, keyed)))

    sortidx = _in_numpy_order(_argsort_in)(a)
    revidx = _argsort(_argsort(group_idx))
    a_srt = [a[si] for si in sortidx]
    if reverse:
        # flip each group's run of values (the labels are sorted, so every
        # group is one contiguous run)
        labels = [group_idx[si] for si in sortidx]
        trailing = [poisoned[si] for si in sortidx]
        begin = 0
        while begin < len(a_srt):
            end = begin
            while end + 1 < len(a_srt) and labels[end + 1] == labels[begin]:
                end += 1
            # only the ordered part of the run is flipped: the nan stays
            # where the ascending order put it
            last = end + 1
            while last > begin and trailing[last - 1]:
                last -= 1
            a_srt[begin:last] = reversed(a_srt[begin:last])
            begin = end + 1
    return [a_srt[ri] for ri in revidx]


def _topk(x: Sequence[Any], k: int, largest: bool, fill_value: Any) -> list[Any]:
    """The k largest (or the k smallest) values of the group.

    The nans are in no selection; a group with fewer than k values fills
    the places it has none with the fill value.
    """
    values = [val for val in x if val == val]
    ordered = _sorted_values(values)
    if largest:
        ordered = ordered[::-1]
    if len(ordered) < k:
        ordered = ordered + [fill_value] * (k - len(ordered))
    return ordered[:k]


def _mode(x: Sequence[Any]) -> Any:
    """The most frequent value of the group - the smallest on a tie, nans aside.

    A group of nothing but nans has no mode: the None leaves it at the fill
    value.
    """
    counts: dict[Any, int] = {}
    for val in x:
        if val != val:  # val != val - np.isnan does not cover ints and objects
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
    """Let a nan of the group win over its other values, like np.min and np.max do.

    The builtin reductions only do that when the nan is the first value.
    """

    def reduction_with_nan(values: Sequence[Any]) -> Any:
        for val in values:
            if val != val:  # val != val - np.isnan does not cover ints and objects
                return val
        return reduction(values)

    return reduction_with_nan


def _sorted_values_in(x: Sequence[Any], order: _OrderKey | None) -> list[Any]:
    return sorted(x, key=order)


# the values of a group, ordered like numpy does - complexes lexicographically
_sorted_values = _in_numpy_order(_sorted_values_in)


def _quantile_neighbours(count: int, q: float, method: str) -> tuple[int, int, float]:
    """The positions of the two values of a sorted group of ``count`` values
    a quantile falls between, and the fraction of the way from the one to the
    other - one position twice where the method picks a value of the group.

    The position is the virtual index ``q * (n - 1)``, interpolated per
    method (linear, lower, higher, midpoint, nearest), the way numpy takes it.
    """
    pos = q * (count - 1)
    lower_index = math.floor(pos)
    upper_index = math.ceil(pos)
    if method == "nearest":
        # numpy rounds to the nearest element, halves to even
        nearest = min(round(pos), count - 1)
        return nearest, nearest, 0.0
    if method == "lower":
        return lower_index, lower_index, 0.0
    if method == "higher":
        return upper_index, upper_index, 0.0
    return lower_index, upper_index, 0.5 if method == "midpoint" else pos - lower_index


def _quantile(x: Sequence[Any], q: float = 0.5, method: str = "linear") -> Any:
    """The quantile of the values of one group, the way numpy computes it:

    sorted values, the position ``q * (n - 1)`` interpolated per method
    (linear, lower, higher, midpoint, nearest).  A nan poisons the whole
    group, like it poisons the median.
    """
    check_quantile_arguments("quantile", q, method)
    if any(val != val for val in x):
        # any nan poisons the whole group, shaped like the values
        return x[0] * math.nan
    values = _sorted_values(x)
    lower_index, upper_index, gamma = _quantile_neighbours(len(values), q, method)
    if lower_index == upper_index:
        # an element of the group is answered as a float, as the other
        # backends answer it - the middle of it and itself would double it
        # first, which overflows the largest float
        return values[lower_index] * 1.0
    # the value between the two, exact for the integers (see
    # ``numpy_groupies.interpolation``)
    return interpolate(values[lower_index], values[upper_index], gamma)


def _percentile(x: Sequence[Any], q: float = 50.0, method: str = "linear") -> Any:
    """The percentile is the quantile in percent."""
    return _quantile(x, q / 100.0, method=method)


def _is_integer(value: Any) -> bool:
    """Whether the value is an integer - a bool of numpy's as well, which is
    no Integral and whose addition is a logical or."""
    return isinstance(value, numbers.Integral) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def _widened(x: Sequence[Any]) -> list[Any]:
    """the values of a group, the integers and bools as python integers, which
    do not wrap and add up."""
    if all(_is_integer(val) for val in x):
        return [int(val) for val in x]
    return list(x)


def _cumsum(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running sum of the values of one group; a nan poisons from there on."""
    # the first value starts the sum as it is - 0 + -0.0 is 0.0; the addition
    # carries the poison: a nan in one part of a complex value poisons that
    # part alone, the way numpy's cumsum carries it
    return list(itertools.accumulate(_widened(x)))


def _nancumsum(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running sum of the values of one group, a nan counted as 0 - as
    numpy's nancumsum counts it."""
    return list(itertools.accumulate(val if val == val else 0 for val in _widened(x)))


def _cumprod(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running product of the values of one group."""
    # the first value starts the product as it is - 1 is no identity of the
    # complex product: (1+0j) * (inf+infj) is nan+nanj, and (1+0j) * (-0-2j)
    # loses the sign of the zero
    values = _widened(x)
    return list(itertools.accumulate(values, _multiplication_of(values)))


def _nancumprod(x: Sequence[Any], fill_value: Any = 0, **kwargs: Any) -> list[Any]:
    """The running product of the values of one group, the nans left out: a
    nan is in no product, the places before the first value hold the 1."""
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
    """The running extreme of the values of one group, starting at the fill value.

    The nan variant leaves the nan out: it neither wins nor clears the
    "seen" flag, so the places before the first value hold the fill value.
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
                # a nan carries to the end of the group - the comparison
                # alone would not keep it: numpy orders complex values by
                # their real parts first, and 3+0j > 2+nanj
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

    # (the values of a group and its fill handed over as one, as an order
    # statistic takes its group)
    running_extremes = _in_numpy_order(running_extremes_in, operator.itemgetter(0))
    one_group.__name__ = f"{'nan' if skip_nan else ''}cum{kind}"
    return one_group


_cummin = _cum_extreme("min", skip_nan=False)
_cummax = _cum_extreme("max", skip_nan=False)
_nancummin = _cum_extreme("min", skip_nan=True)
_nancummax = _cum_extreme("max", skip_nan=True)


# the operations under the names of their functions, the table the dispatch is
# built from; the reductions hand out a scalar, the sorting and the collecting
# function a sequence - hence Any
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

# one value per input item, in the order of the input - not one per group
_ONE_PER_ITEM = (_cumsum, _nancumsum, _cumprod, _nancumprod, _cummin, _cummax, _nancummin, _nancummax)
