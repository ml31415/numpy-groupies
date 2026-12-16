"""``aggregate`` spelled out as the slow, obvious group loop.

One computation per group, no bincount, no ufunc trick and no compiled kernel -
the code is the specification the backends are measured against.  It exists so
that a test can compare a backend against something it does not share code
with: comparing ``npg_numpy`` against ``npg_numpy`` (or against its
own group loop) proves nothing about the paths that differ between them.

What the reference does not do is guess dtypes: a group reduction hands its
values to the numpy function of the same name and takes the dtype that comes
out of it.  The length dependent widening the package applies is its own
policy, pinned by explicit expectations in the tests of the dtypes, and a reference
that copied it would no longer be independent of the implementation.  An
answer of dates or durations is computed in their own dtype and takes no other.

What it does share with the package is the rule book of a call
(``numpy_groupies.validation``): which fill a result holds, which dtype an
answer takes, which arguments a function takes, and the words of every
refusal.  A refused call is refused for the same reason and in the same
words as by the backends, so the refusals are measured against the loop as
well as the answers.

The module is no backend: the package does not export it, picks it for no
call and promises nothing about its speed.  It is part of the package because
the benchmarks measure against it (the ``grouploop`` column) and are installed
with the package, where the tests are not.  Reference implementations carry
the ``_ref`` suffix, which keeps them next to the function they mirror when
sorted.
"""

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_result_fill_value,
    default_fill_value,
    unwrap_scalar_fill,
)
from numpy_groupies.registry import FuncName
from numpy_groupies.typing import RavelOrder

# the rule book of the package: the checks of a call and their words, which
# the loop shares with the backends - what it computes it computes itself
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    FILL_NOT_POSITION,
    FILL_TEMPORAL_NAMES_NO_ANSWER,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    ONE_PER_ITEM_NO_PLACE,
    OUTPUT_SIZE_NOT_SCALAR,
    REFERENCE_FUNCTION_UNKNOWN,
    REFERENCE_NEEDS_SIZE,
    TEMPORAL_FUNCTION_REFUSED,
    TEMPORAL_KINDS,
    TOO_LARGE_FOR_SIZE,
    TOPK_NEEDS_FLAT_GROUP_IDX,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_function_arguments,
    check_integer_answers,
    check_position_or_count_fill,
    check_requested_dtype,
    check_string_function,
    check_temporal_dtype,
    fill_unit_refusal,
    position_or_count_refusal,
    resolve_result_fill_number,
    resolve_topk_count,
    temporal_fill_refusal,
    temporal_kind,
    tick_range_refusal,
)


def trapezoid_ref(*args: Any, **kwargs: Any) -> Any:
    """``np.trapezoid``, under whichever name this numpy provides it.

    ``np.trapz`` was renamed to ``np.trapezoid`` in numpy 2.0.
    """
    for name in ("trapezoid", "trapz"):
        func: Callable[..., Any] | None = getattr(np, name, None)
        if func is not None:
            return func(*args, **kwargs)
    raise AttributeError("numpy has neither a trapezoid nor a trapz")


def _mask_missing(values: np.ndarray) -> npt.NDArray[np.bool_]:
    """where the values miss: a nan - in either part, for a complex one - and
    a NaT.  A string is never missing"""
    if values.dtype.kind == "U":
        return np.zeros(values.shape, dtype=bool)
    missing: npt.NDArray[np.bool_] = np.isnan(values)
    return missing


def _drop_nans(values: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """the values a nan function may see: for a complex one, a nan in either part is a nan"""
    kept: npt.NDArray[np.floating] = values[~_mask_missing(values)]
    return kept


def _ignore_positions(numpy_function: Callable[..., Any]) -> Callable[[np.ndarray, np.ndarray], Any]:
    """a function of the values of one group, ignoring where they sit"""

    def one_group(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer]) -> Any:
        return numpy_function(values)

    one_group.__name__ = getattr(numpy_function, "__name__", "one_group")
    return one_group


def _at_a_position(numpy_function: Callable[..., Any]) -> Callable[[np.ndarray, np.ndarray], Any]:
    """a function that reports which value won, as the position it sits at in
    the input - numpy reports the position inside the group instead"""

    def one_group(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer]) -> Any:
        return pos[numpy_function(values)]

    one_group.__name__ = f"at_{numpy_function.__name__}"
    return one_group


def _extreme_ref(numpy_function: Callable[..., Any], python_function: Callable[..., Any]) -> Callable[..., Any]:
    """the smallest or the largest value of a group: numpy's, which carries a
    nan and a NaT - and of strings, which numpy's minimum and maximum take
    none of, python's, which orders them by their characters as numpy's sort
    does"""

    def one_group(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
        if values.dtype.kind == "U":
            return python_function(values)
        return numpy_function(values)

    one_group.__name__ = numpy_function.__name__
    return one_group


def _exact_mean_of_ticks(values: npt.NDArray[np.generic]) -> Fraction | None:
    """the exact mean of the ticks of one group of dates or durations, summed
    as python integers - numpy adds no dates, and the sum of durations would
    wrap in their int64.  None where a NaT is among the values: it is the
    answer of the group"""
    if np.isnat(values).any():
        return None
    ticks = [int(tick) for tick in values.view(np.int64)]
    return Fraction(sum(ticks), len(ticks))


def _temporal_mean_ref(values: npt.NDArray[np.generic], pos: npt.NDArray[np.integer]) -> Any:
    """the mean of one group of dates or durations: the exact mean of their
    ticks, its fraction of a tick cut towards zero"""
    mean = _exact_mean_of_ticks(values)
    if mean is None:
        return np.array("NaT", dtype=values.dtype)[()]
    # int() of a fraction cuts it towards zero
    return np.array(int(mean), dtype=np.int64).view(values.dtype)[()]


def _mean_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    """the mean of one group: numpy's - of integers and flags the exact
    quotient of their sum as python integers, rounded once to a float64
    (numpy adds their floats, which round beyond 2**53), and of dates and
    durations the one of ``_temporal_mean_ref``"""
    if values.dtype.kind in TEMPORAL_KINDS:
        return _temporal_mean_ref(values, pos)
    if values.dtype.kind in "biu":
        # python divides two integers into the float nearest to their quotient
        return np.float64(sum(values.tolist()) / len(values))
    return np.mean(values)


def _median_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    """the median of one group: numpy's - and of dates and durations the
    quantile at a half, the rule of their mean (``_temporal_quantile_ref``)"""
    if values.dtype.kind in TEMPORAL_KINDS:
        return _temporal_quantile_ref(values, 0.5, "linear")
    return np.median(values)


def _temporal_quantile_ref(values: npt.NDArray[np.generic], q: float, method: str) -> Any:
    """the quantile of one group of dates or durations: the exact value on the
    ticks between the two neighbours, its fraction of a tick cut towards zero.

    The rule of the mean and the median of temporal values, so the quantile
    at a half is the median.  numpy's own quantile of durations does not keep
    it - it anchors at the upper neighbour from a half on and truncates a
    float product there (numpy/numpy#33692) - so it is spelled out here on the
    python integers instead.  A NaT among the values is the answer.
    """
    if np.isnat(values).any():
        return np.array("NaT", dtype=values.dtype)[()]
    ticks = sorted(int(tick) for tick in values.view(np.int64))
    pos = q * (len(ticks) - 1)
    lower = int(np.floor(pos))
    upper = min(int(np.ceil(pos)), len(ticks) - 1)
    if method == "nearest":
        index = min(int(np.round(pos)), len(ticks) - 1)
    elif method == "lower" or lower == upper:
        index = lower
    elif method == "higher":
        index = upper
    else:
        fraction = Fraction(1, 2) if method == "midpoint" else Fraction(pos - lower)
        # int() of a fraction cuts it towards zero
        tick = int(ticks[lower] + (ticks[upper] - ticks[lower]) * fraction)
        return np.array(tick, dtype=np.int64).view(values.dtype)[()]
    return np.array(ticks[index], dtype=np.int64).view(values.dtype)[()]


def _quantile_ref(values: npt.NDArray[np.number], q: float = 0.5, method: str = "linear") -> Any:
    """the quantile of one group, the way numpy computes it - but for dates
    and durations, whose rule is spelled out in ``_temporal_quantile_ref``.

    numpy's own quantile takes real values only, so a group of complex values
    is ordered the way numpy orders complex values in its median - the real
    part first, the imaginary part breaking the tie - and the quantile
    interpolates between the two values it falls between as it does for the
    real ones.
    """
    if values.dtype.kind in "mM":
        return _temporal_quantile_ref(values, q, method)
    if values.dtype.kind != "c":
        # the method is one of the names numpy knows - numpy says so where it is not
        quantile: Callable[..., Any] = np.quantile
        return quantile(values, q, method=method)
    if np.isnan(values).any():
        # a nan in either part makes the value incomparable, and the group
        # answers with a nan, like the median of a complex group does
        return values[0] * np.nan
    ordered = np.sort(values)
    pos = q * (len(ordered) - 1)
    lower = int(np.floor(pos))
    upper = int(np.ceil(pos))
    if method == "nearest":
        return ordered[min(int(np.round(pos)), len(ordered) - 1)]
    if lower == upper:
        return ordered[lower]
    low, high = ordered[lower], ordered[upper]
    if method == "lower":
        return low
    if method == "higher":
        return high
    if method == "midpoint":
        return (low + high) / 2
    return low + (high - low) * (pos - lower)


def _skip_nans(one_group: Callable[..., Any]) -> Callable[..., Any]:
    """turn a function of a group into its nan counterpart.

    The same computation over the values that are left, at the positions they
    sit at - and a group of nothing but nans has nothing left, which is handled
    like an empty group: it takes the fill value rather than whatever numpy
    reports for a reduction over nothing.
    """

    def nan_variant(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], **kwargs: Any) -> Any:
        keep = ~_mask_missing(values)
        if not keep.any():
            return None
        return one_group(values[keep], pos[keep], **kwargs)

    nan_variant.__name__ = f"nan_{one_group.__name__}"
    return nan_variant


def _poisoned_by_a_nan(one_group: Callable[..., Any]) -> Callable[..., Any]:
    """the plain counterpart of a nan function, for those that report a position
    rather than a value.

    A nan reaches the answer of a sum or a mean on its own, a position cannot be
    poisoned: a group holding one has no extreme to name and no index to report,
    so it is handled like an empty group and takes the fill value.
    """

    def one_group_or_nothing(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], **kwargs: Any) -> Any:
        if _mask_missing(values).any():
            return None
        return one_group(values, pos, **kwargs)

    one_group_or_nothing.__name__ = f"poisoned_{one_group.__name__}"
    return one_group_or_nothing


def _as_numbers(values: npt.NDArray[np.floating]) -> np.ndarray:
    """the values as numbers to integrate over: numpy adds booleans as a
    logical or, which would make the trapezoid of a bool group nonsense"""
    return values.astype(np.float64) if values.dtype.kind == "b" else values


def _trapezoid_of(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], dx: float = 1.0) -> Any:
    return trapezoid_ref(_as_numbers(values), dx=dx)


def _sum_of_squares(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], skip_nan: bool = False) -> Any:
    """the sum of the squared values of one group.

    For a complex group that is the sum of the squared magnitudes - the real
    one, which is why ``a * a`` would be the wrong product here.  Integers are
    squared wide, so the total cannot wrap in the dtype of the input.
    """
    if skip_nan:
        values = _drop_nans(values)
    if values.dtype.kind in "iub":
        return np.sum(values.astype(np.int64) ** 2)
    return np.sum(np.abs(values) ** 2)


def _var_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], ddof: int = 0) -> Any:
    """the variance of one group.

    A group without degrees of freedom - fewer values than the ``ddof``
    asks for - has no answer, and takes the fill value: the doctrine of the
    package for a group it cannot compute.
    """
    if len(values) - ddof <= 0:
        return None
    return np.var(values, ddof=ddof)


def _std_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], ddof: int = 0) -> Any:
    """the standard deviation of one group - no answer without degrees of freedom."""
    if len(values) - ddof <= 0:
        return None
    return np.std(values, ddof=ddof)


def _nunique_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> int:
    """the number of distinct values of one group.

    Equal values count once (zero and minus zero are one value, an integer and
    the float of the same number are one value).  The nans count once among
    themselves - a nan in either part of a complex value is a nan - as pandas
    and polars count them.
    """
    if values.dtype.kind in "fc":
        nans = np.isnan(values)
        usable = values[~nans]
    else:
        nans = None
        usable = values
    distinct = len(np.unique(usable))
    if nans is not None and nans.any():
        distinct += 1
    return distinct


def _deviations(values: npt.NDArray[np.number]) -> npt.NDArray[np.floating]:
    """the deviations of the values of a group from their mean.

    The group is centered on its first value first - the same centering the
    package does for the variance of integers, so the deviations of a group
    of equal values are exactly zero - and the mean of those deviations is
    taken off as well.  The subtraction runs in float64, like numpy's own var
    and std of integer values do: in the dtype of the values the deviations
    of an unsigned one would wrap, and the moments are floats anyway.
    """
    values = values.astype(np.float64, copy=False)
    devs = values - values[0]
    centered: npt.NDArray[np.floating] = devs - devs.mean()
    return centered


def _skew_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> float:
    """the skewness of the values of one group.

    The third central moment over the second one to the three-halves power,
    with the correction for the size of the group that pandas applies: the
    factor sqrt(n(n-1))/(n-2) makes the estimator unbiased for a normal
    distribution.  A group of fewer than three values has no skewness, and a
    group whose values are all the same has none either - its spread is zero,
    and the answer is zero as well.
    """
    n = len(values)
    if n < 3:
        return float("nan")
    devs = _deviations(values)
    s2 = float((devs**2).sum())
    if s2 == 0:
        return 0.0
    s3 = float((devs**3).sum())
    skewness: float = n * (n - 1) ** 0.5 / (n - 2) * s3 / s2**1.5
    return skewness


def _kurt_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> float:
    """the excess kurtosis of the values of one group.

    The fourth central moment over the square of the second one, minus the
    three of a normal distribution, with the correction for the size of the
    group that pandas applies.  A group of fewer than four values has no
    kurtosis, and a group whose values are all the same has none either.
    """
    n = len(values)
    if n < 4:
        return float("nan")
    devs = _deviations(values)
    s2 = float((devs**2).sum())
    if s2 == 0:
        return 0.0
    s4 = float((devs**4).sum())
    return n * (n + 1) * (n - 1) * s4 / ((n - 2) * (n - 3) * s2**2) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))


def _cum_extreme(accumulate: Callable[..., Any]) -> Callable[..., Any]:
    """the running extreme of a group, a nan carried to the end of it.

    numpy's extremes of numbers carry a nan on their own; its object maximum
    and minimum let the next value replace it.  A nan of a group wins over
    every value after it, as it wins in the extremes of the group.
    """

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
        out = accumulate(values)
        nans = np.flatnonzero(values != values)
        if nans.size:
            out[nans[0] :] = values[nans[0]]
        return out

    return one_group


def _is_rounded_to_infinity(number: Any, dtype: np.dtype) -> bool:
    """whether a finite real number is an infinity as a float of ``dtype`` (of
    the width of the parts of a complex one) - an integer of python too large
    for any float of python is one of every float"""
    try:
        value = float(number)
    except OverflowError:
        return True
    with np.errstate(over="ignore"):
        return bool(np.isfinite(value)) and bool(np.isinf(np.finfo(dtype).dtype.type(value)))


def _is_fill_held(dtype: np.dtype, fill: Any) -> bool:
    """whether an answer of numbers of ``dtype`` holds the number ``fill`` as it
    is: integers a whole number of their range, floats any number that is no
    infinity as one of them (a nan and an infinity are floats, a number that
    rounds is held)"""
    if dtype.kind in "iu":
        if isinstance(fill, (float, np.floating)) and not (np.isfinite(fill) and float(fill).is_integer()):
            return False
        info = np.iinfo(dtype)
        return int(info.min) <= int(fill) <= int(info.max)
    parts = (fill.real, fill.imag) if isinstance(fill, (complex, np.complexfloating)) else (fill,)
    return not any(_is_rounded_to_infinity(part, dtype) for part in parts)


# the wider dtypes an answer of numbers takes for a fill it does not hold, in
# the order they are tried: integers of 32 and 64 bits - unsigned ones only
# for unsigned values and a fill that is not negative - and the next widths of
# a float of its kind
_REF_WIDER_SIGNED = (np.dtype(np.int32), np.dtype(np.int64))
_REF_WIDER_UNSIGNED = (np.dtype(np.uint32), np.dtype(np.uint64))
_REF_WIDER_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_REF_WIDER_COMPLEX = (np.dtype(np.complex128),)


def _read_fill_in(dtype: np.dtype, fill: Any) -> Any:
    """the fill as a number of an answer of ``dtype``: a complex number with no
    imaginary part is the real number it holds, where the answer is real"""
    if isinstance(fill, (complex, np.complexfloating)) and fill.imag == 0 and dtype.kind in "biuf":
        return fill.real
    return fill


def _resolve_dtype_for_fill(dtype: np.dtype, fill: Any) -> np.dtype:
    """the dtype of an answer that holds its fill as well as its values, where
    no dtype is asked for - a fill is never cut.

    A number the dtype of the answer of the values does not hold takes it to
    the first wider dtype that holds every value of it and the fill:
    integers to the integers of 32 and 64 bits (of their sign, signed ones
    for a negative fill), and to float64 where none of those holds them, a
    fraction, a nan or an infinity among them included; floats to the next
    widths of their kind.  Strings take the width of a longer string.  A
    flag holds a flag, and a fill of another kind (a complex number among
    real values, a string among numbers, a date) widens nothing: the rule
    book refuses those, as it refuses a number beyond the widest float.
    """
    if dtype.kind == "U" and isinstance(fill, str):
        return np.dtype(f"U{max(len(fill), dtype.itemsize // np.dtype('U1').itemsize)}")
    fill = _read_fill_in(dtype, fill)
    if dtype.kind not in "iufc" or np.ndim(fill) != 0 or isinstance(fill, (bool, np.bool_)):
        return dtype
    is_complex = isinstance(fill, (complex, np.complexfloating))
    if not isinstance(fill, (int, float, complex, np.number)) or (is_complex and dtype.kind != "c"):
        return dtype
    if _is_fill_held(dtype, fill):
        return dtype
    wider: tuple[np.dtype, ...]
    if dtype.kind in "iu":
        # (a complex fill among integers returned above)
        unsigned = dtype.kind == "u" and cast("float", fill) >= 0
        wider = (*(_REF_WIDER_UNSIGNED if unsigned else _REF_WIDER_SIGNED), np.dtype(np.float64))
    else:
        wider = _REF_WIDER_COMPLEX if dtype.kind == "c" else _REF_WIDER_FLOATS
    candidates = [candidate for candidate in wider if np.can_cast(dtype, candidate) and candidate != dtype]
    for candidate in candidates:
        if _is_fill_held(candidate, fill):
            return candidate
    # beyond the widest of them: the rule book refuses the fill there
    return candidates[-1] if candidates else dtype


def _resolve_fill_and_dtype(
    name: FuncName, fill_value: Any, out_dtype: np.dtype, is_widened: bool, is_requested: bool
) -> tuple[Any, np.dtype]:
    """The fill of a group without an answer and the dtype of the answer: the
    default of the function, or the caller's fill - ``out_dtype`` widened for
    it where ``is_widened`` - refused where that dtype does not hold it."""
    if fill_value is DEFAULT_FILL_VALUE:
        return default_fill_value(name, out_dtype), out_dtype
    if is_widened:
        out_dtype = _resolve_dtype_for_fill(out_dtype, fill_value)
    check_result_fill_value(fill_value, out_dtype, name, requested=is_requested)
    return _read_fill_in(out_dtype, fill_value), out_dtype


def _nan_cum_extreme(kind: str) -> Callable[..., Any]:
    """the running extreme of a group, the nans left out.

    A nan neither wins nor clears the pending flag: the places before the
    first value of the group hold the fill value, the ones after it hold the
    running extreme - and the first value of a group always wins.
    """

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], fill_value: Any = 0) -> Any:
        out = np.empty(values.size, dtype=_resolve_dtype_for_fill(values.dtype, fill_value))
        running = out.dtype.type(fill_value)
        seen = False
        for index, value in enumerate(values):
            if value != value:  # a nan - in either part of a complex value
                out[index] = running
                continue
            # (a tie takes the later value, as numpy's running extreme of the
            # plain form does - the sign of a zero is unspecified, #288)
            if not seen or (value >= running if kind == "max" else value <= running):
                running = value
            seen = True
            out[index] = running
        return out

    one_group.__name__ = f"nancum{kind}"
    return one_group


def _nan_cumprod(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
    """the running product of a group, the nans left out.

    A nan is in no product: the places it sits at hold the product of the
    values before it, and the ones before the first value hold the identity.
    The product is in the dtype of numpy's running product of the values -
    flags multiply as integers there.
    """
    out = np.empty(values.size, dtype=np.cumprod(values[:1]).dtype)
    running = out.dtype.type(1)
    seen = False
    for index, value in enumerate(values):
        if value != value:  # a nan - in either part of a complex value
            out[index] = running
            continue
        running = value if not seen else running * value
        seen = True
        out[index] = running
    return out


def _sort_ref(values: npt.NDArray[np.number], reverse: bool = False) -> npt.NDArray[np.number]:
    """one group, ordered the way numpy orders it."""
    ordered = np.sort(values)
    if not reverse:
        return ordered
    # not the ascending order turned around: numpy reaches a value it cannot
    # compare with - a nan, or one in either part of a complex value - by no
    # comparison at all, and leaves it behind every value it is reached by,
    # in either direction
    if ordered.dtype.kind in "fc":
        incomparable = np.isnan(ordered)
        return np.concatenate((ordered[~incomparable][::-1], ordered[incomparable]))
    return ordered[::-1]


def _topk_ref(
    values: npt.NDArray[np.number],
    pos: npt.NDArray[np.integer],
    k: int = 5,
    largest: bool = True,
) -> Any:
    """one group, the k largest (or the k smallest) of its values - fewer where
    it has fewer: the caller fills the places of the missing ones.

    The values that are missing are in no selection: a nan and a NaT are
    neither the largest nor the smallest value of a group.
    """
    ordered = np.sort(values[~_mask_missing(values)])
    if largest:
        ordered = ordered[::-1]
    return ordered[:k]


def _mode_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
    """one group, its most frequent value - the smallest of them on a tie.

    The values that are missing are in no selection: a nan is never the most
    frequent value of a group, and a group of nothing but them has no mode at
    all - the None that leaves the group at the fill value.
    """
    if values.dtype.kind in "fc":
        usable = values[~np.isnan(values)]
    elif values.dtype.kind in "mM":
        usable = values[~np.isnat(values)]
    else:
        usable = values
    if usable.size == 0:
        return None
    ordered = np.sort(usable)
    # the runs of equal values are neighbours now; the first run of the
    # maximal length is the smallest of the values that share the count
    bounds = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    lengths = np.diff(np.append(bounds, ordered.size))
    return ordered[bounds[int(np.argmax(lengths))]]


def _resolve_result_dtype(call: Callable[..., Any], in_dtype: np.dtype) -> np.dtype:
    """the dtype the operation yields for values of ``in_dtype``, asked of numpy.

    One value is enough to ask, which keeps the reference free of a dtype policy
    of its own - the one thing it must not copy from the implementation it is
    measured against.  It is also the only way to name the dtype of a result
    whose groups have all come back without an answer.
    """
    probe = np.ones(1, dtype=in_dtype)
    result_dtype: np.dtype = np.asarray(call(probe, np.zeros(1, dtype=np.intp))).dtype
    if result_dtype.kind == "U":
        # a string handed out of a group is one of the values, as wide as
        # they are - and not as the string of the probe
        return in_dtype
    return result_dtype


def _quantile_of(
    values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], q: float = 0.5, method: str = "linear"
) -> Any:
    return _quantile_ref(values, q, method)


def _percentile_of(
    values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], q: float = 50.0, method: str = "linear"
) -> Any:
    return _quantile_ref(values, q / 100.0, method)


def _len_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> int:
    return len(values)


def _first_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    return values[0]


def _last_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    return values[-1]


# the callables behind the string names of the aggregation functions, each
# taking the values of one group and the positions those values sit at in the
# input; a callable that returns None has no answer for the group, which is then
# handled like an empty one - the plain arg reductions over a group with a nan,
# and the nan counterparts over a group of nothing but nans
_REF_PLAIN_PER_GROUP: dict[str, Callable[..., Any]] = {
    "sum": _ignore_positions(np.sum),
    "prod": _ignore_positions(np.prod),
    "min": _extreme_ref(np.min, min),
    "max": _extreme_ref(np.max, max),
    "all": _ignore_positions(np.all),
    "any": _ignore_positions(np.any),
    "mean": _mean_ref,
    "median": _median_ref,
    "quantile": _quantile_of,
    "percentile": _percentile_of,
    "std": _std_ref,
    "var": _var_ref,
    "trapezoid": _trapezoid_of,
    "sumofsquares": _sum_of_squares,
    "len": _len_ref,
    "nunique": _nunique_ref,
    "skew": _skew_ref,
    "kurt": _kurt_ref,
    "first": _first_ref,
    "last": _last_ref,
}
# the nan forms: the plain function over the values that are no nan, and the
# arg reductions, whose plain forms a nan leaves without an answer
_REF_FUNCS: dict[str, Callable[..., Any]] = {
    **_REF_PLAIN_PER_GROUP,
    **{"nan" + name: _skip_nans(one_group) for name, one_group in _REF_PLAIN_PER_GROUP.items()},
    "mode": _mode_ref,
    "anynan": lambda v, pos: bool(np.isnan(v).any()),
    "allnan": lambda v, pos: bool(np.isnan(v).all()),
    "argmin": _poisoned_by_a_nan(_at_a_position(np.argmin)),
    "argmax": _poisoned_by_a_nan(_at_a_position(np.argmax)),
    "nanargmin": _skip_nans(_at_a_position(np.argmin)),
    "nanargmax": _skip_nans(_at_a_position(np.argmax)),
    # one value per input item instead of one per group
    "cumsum": lambda v, pos: np.cumsum(v),
    "nancumsum": lambda v, pos: np.nancumsum(v),
    "cumprod": lambda v, pos: np.cumprod(v),
    "cummin": _cum_extreme(np.minimum.accumulate),
    "cummax": _cum_extreme(np.maximum.accumulate),
    "nancumprod": _nan_cumprod,
    "nancummin": _nan_cum_extreme("min"),
    "nancummax": _nan_cum_extreme("max"),
    "sort": lambda v, pos, reverse=False: _sort_ref(v, reverse=reverse),
    # k values of every group: a matrix with a row per group
    "topk": _topk_ref,
    # the values of a group, collected: a sequence per group
    "array": lambda v, pos: v,
}

# the functions that hand back one value per input item instead of one per
# group, so they have nothing to fill an absent group with - only the rows
# of a skipped negative label
_REF_ONE_PER_ITEM = frozenset(
    {"cumsum", "nancumsum", "cumprod", "cummin", "cummax", "nancumprod", "nancummin", "nancummax", "sort"}
)
# the functions whose answer depends on the fill value: the running extreme
# starts at it, so the places before the first value of a group hold it
_REF_SEEDED_BY_FILL = frozenset({"nancummin", "nancummax"})


def reference_names() -> list[str]:
    """The names of the functions the group loop computes.

    The yardstick of the suite knows a function per group and a function per
    input item - the sweeps over the functions of the package ask the ones it
    knows.
    """
    return sorted(_REF_FUNCS)


def _refuse_a_topk_out_of_a_matrix(name: str | None, ndim_answer: int) -> None:
    """The topk answers a matrix, and no answer of more dimensions.

    A call that would place the rows over more than one dimension - labels of
    more than one dimension, an axis of a value of more than one dimension -
    asks for an answer of more than the two dimensions (a row per group, k
    columns) the selection answers with.  The package refuses those, so the
    reference refuses them too, in its words.
    """
    if name == "topk" and ndim_answer > 2:
        raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)


def _refuse_an_answer_per_item_out_of_a_matrix(name: str | None, n_items: int, out_shape: tuple[int, ...]) -> None:
    """An answer per input item has no group to fill in a matrix of cells.

    Laid into the cells of a size of more dimensions, it has a place only
    where there are as many cells as items; one cell more is an absent group
    the answer has no value for, one cell less leaves an item without a
    place.  The package refuses those, in the words of the absent cells,
    so the reference refuses them too.
    """
    n_cells = int(np.prod(out_shape))
    if name in _REF_ONE_PER_ITEM and len(out_shape) > 1 and n_items != n_cells:
        raise ValueError(ONE_PER_ITEM_NO_PLACE.format(func=name, absent=n_cells - n_items, size=out_shape))


# the functions that answer a flag of every group - True or False, and no
# other value.  Written down here as the loop knows its functions, and not
# asked of the table of the package (``functions.answers_flag``): a name the
# two disagree about shows in the sweep of the backends against the loop
_REF_FLAGS = frozenset({"all", "any", "nanall", "nanany", "allnan", "anynan"})
# the functions that answer a position of a row or a count of rows - an
# integer as wide as a pointer, whatever the fill: they and the flags are the
# answers no fill widens, where no dtype is asked for.  Every other answer
# holds its fill as it is (``_resolve_dtype_for_fill``) - the loop's own words for
# the package's rule (``dtypes.widen_for_fill``), measured by the same sweep
_REF_POSITIONS_AND_COUNTS = frozenset(
    variant for name in ("argmax", "argmin", "len", "nunique") for variant in (name, "nan" + name)
)


def _refuse_a_temporal_fill_of_a_position(name: str | None, fill_value: Any, values_dtype: np.dtype) -> None:
    """A date of dates and a duration of durations name no position and no
    count - refused in the words of the operation of temporal values, which
    the rule of the integers leaves them to."""
    refusal = position_or_count_refusal(name)
    fill_kind = temporal_kind(fill_value)
    if refusal is not None and fill_kind is not None and values_dtype.kind == fill_kind:
        answer = "position" if refusal == FILL_NOT_POSITION else "count"
        what = "date" if fill_kind == "M" else "duration"
        raise TypeError(FILL_TEMPORAL_NAMES_NO_ANSWER.format(func=name, answer=answer, fill=fill_value, what=what))


# what numpy refuses to compute of dates, and of durations: the functions the
# package refuses of them, the nan forms too - the moments and the trapezoid
# among them, which have no temporal unit
_REF_REFUSED_OF_DATES = frozenset(
    {"sum", "prod", "cumsum", "cumprod", "median", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"}
)
_REF_REFUSED_OF_DURATIONS = frozenset({"prod", "cumprod", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"})
# the functions that answer a value of the dates or durations they are given:
# a date of dates, a duration of durations - in their unit and in no other
# dtype.  The sort, the topk and the mode have no nan form
_REF_TEMPORAL_VALUES = frozenset(
    {"sort", "topk", "mode"}
    | {
        variant
        for name in ("min", "max", "sum", "mean", "median", "quantile", "percentile", "first", "last")
        + ("cumsum", "cummax", "cummin")
        for variant in (name, "nan" + name)
    }
)


def _refuse_what_numpy_refuses_of_temporal(name: str, values_dtype: np.dtype) -> None:
    """refuse a function numpy computes nothing of for dates, or for
    durations, in the words of the package"""
    base = name.removeprefix("nan")
    is_date = values_dtype.kind == "M"
    if base in (_REF_REFUSED_OF_DATES if is_date else _REF_REFUSED_OF_DURATIONS):
        kind = "datetime64" if is_date else "timedelta64"
        raise TypeError(TEMPORAL_FUNCTION_REFUSED.format(func=name, dtype=values_dtype.name, base=base, kind=kind))


def _is_missing_fill(fill_value: Any) -> bool:
    """whether the fill asks for the missing answer: the default of the
    function, or a nan"""
    return fill_value is DEFAULT_FILL_VALUE or (
        isinstance(fill_value, (float, np.floating)) and fill_value != fill_value
    )


def _temporal_fill_ref(name: str, fill_value: Any, values_dtype: np.dtype) -> np.generic:
    """the fill of an answer of dates or durations, as a value of the unit of
    the values.

    A date or a duration is read in that unit, and a plain integer is a tick
    of it - one an int64 holds.  The missing answer is NaT where the function
    has no value to answer a group without one with - its default of numbers
    is a nan, and the sort hands out none - and the zero of the unit (the
    epoch, no duration) where it starts from nothing: the sums and the
    running extremes.  Anything else names no date and no duration.
    """
    if _is_missing_fill(fill_value):
        default = default_fill_value(cast("FuncName", name), np.dtype(np.float64))
        is_nat = name == "sort" or default != default
        held = np.array("NaT" if is_nat else 0).astype(values_dtype)
    elif temporal_kind(fill_value) is not None:
        # a date of dates, a duration of durations - a fill of the other kind
        # the rule book has refused before (``check_fill_kind``).  A NaT of any
        # unit and a duration of the generic unit are as they are; one of
        # another unit is read in the unit of the values if it comes back
        # from there as it was - else it would be cut
        fill = np.asarray(fill_value)
        if fill.dtype == values_dtype or np.datetime_data(fill.dtype)[0] == "generic" or fill_value != fill_value:
            held = fill.view(np.int64).view(values_dtype)
        else:
            try:
                held = fill.astype(values_dtype)
                is_exact = bool(held.astype(fill.dtype) == fill)
            except OverflowError:
                raise tick_range_refusal(fill_value) from None
            if not is_exact:
                raise fill_unit_refusal(fill_value, values_dtype)
            # (a cast into numpy's generic unit keeps the unit of the fill:
            # its ticks are read as ticks of the values, as the backends
            # read them, #333)
            held = held.view(np.int64).view(values_dtype)
    elif isinstance(fill_value, (bool, np.bool_, int, np.integer)):
        resolve_result_fill_number(fill_value, np.int64, requested=True)
        held = np.array(int(fill_value), dtype=np.int64).view(values_dtype)
    else:
        raise temporal_fill_refusal(fill_value, values_dtype)
    # the fill as a scalar of numpy, as the values of a group are
    return cast("np.generic", held[()])


def _refuse_a_fill_or_dtype(
    func: str | Callable[..., Any],
    name: str | None,
    fill_value: Any,
    dtype: npt.DTypeLike | None,
    values_dtype: np.dtype | None,
) -> None:
    """The fill and the dtype of a call, refused before its labels and its
    values are looked at: ``None`` where nothing holds it, a date or a
    duration among values of another kind (where the values have a dtype -
    a list is asked after it is one), a fill of a position or a count that is
    no integer, a fill of a flag that is no single value, a dtype of another
    kind than the answer, a dtype of an answer of dates or durations that is
    not theirs, and a fill a dtype asked for does not hold - or a flag that
    is none.  A callable is held to the dtype it asks for as well, the
    collecting function too.
    """
    if fill_value is None:
        check_filling_with_none(name or "")
    if values_dtype is not None:
        check_fill_kind(fill_value, values_dtype)
        _refuse_a_temporal_fill_of_a_position(name, fill_value, values_dtype)
    check_position_or_count_fill(name, fill_value)
    if name in _REF_FLAGS:
        check_fill_is_one_value(name, fill_value, bool)
    check_requested_dtype(name, dtype, values_dtype)
    check_temporal_dtype(name, dtype, values_dtype)
    # the dtype asked for holds the fill - its default, or the one of the
    # caller - and a flag holds a flag whatever was asked for
    held_dtype = dtype if dtype is not None else (bool if name in _REF_FLAGS else None)
    if held_dtype is None:
        return
    if fill_value is DEFAULT_FILL_VALUE:
        fill_value = default_fill_value(
            cast("FuncName", func), held_dtype if held_dtype is bool else np.dtype(held_dtype)
        )
    resolve_result_fill_number(fill_value, held_dtype, requested=True)


def _resolve_computing_dtype(
    name: str, call: Callable[..., Any], values_dtype: np.dtype, dtype: npt.DTypeLike | None, fill_value: Any
) -> np.dtype | None:
    """the dtype the values of a group are computed in, where the answer is
    wider than the one numpy gives of them: a dtype asked for that holds every
    value of it, or a complex one of real values (#294), and the dtype an
    answer widens to for its fill (#305) - an answer is computed in the dtype
    it is given in, not cast into it.  None where the values are computed
    in as they are: a narrower dtype is cast into, a position, a count, a
    flag and an order hand out no value computed of the values, and the mean
    of integers is their exact quotient, rounded once to a float64 whatever
    dtype it is handed out in (#312)."""
    if (
        name in _REF_POSITIONS_AND_COUNTS
        or (name in ("mean", "nanmean") and values_dtype.kind in "biu")
        or name in _REF_FLAGS
        or name in ("array", "topk", "sort")
        or values_dtype.kind not in "biufc"
    ):
        return None
    own = _resolve_result_dtype(call, values_dtype)
    if dtype is not None:
        answer = np.dtype(dtype)
    elif fill_value is DEFAULT_FILL_VALUE:
        return None
    else:
        answer = _resolve_dtype_for_fill(own, fill_value)
    if answer == own or answer.kind not in "iufc":
        return None
    if np.can_cast(own, answer) or (answer.kind == "c" and own.kind != "c"):
        return answer
    return None


def _refuse_an_answer_out_of_range(
    name: str, results: dict[int, Any], positions: dict[int, Any], dtype: npt.DTypeLike | None
) -> None:
    """an integer answer the integer dtype asked for cannot hold is refused
    (#318) - computed in the values, it is not wrapped into the narrower
    dtype.  The first one in the order of the answer is named: of the groups
    in their order, of an answer per row in the order of the rows.  The
    collecting function answers the values of a group as objects, and the
    ticks of dates and durations are no answer computed of numbers"""
    if dtype is None or np.dtype(dtype).kind not in "iu" or name == "array":
        return
    if name in _REF_ONE_PER_ITEM:
        rows = sorted(
            (int(row), value) for group, values in results.items() for row, value in zip(positions[group], values)
        )
        answers = [np.asarray(value) for _, value in rows]
    else:
        answers = [np.asarray(value) for value in results.values()]
    check_integer_answers((answer for answer in answers if answer.dtype.kind in "biu"), dtype)


class _Labels(NamedTuple):
    """The labels of a call, checked against its size and its values."""

    in_group: npt.NDArray[np.bool_]  # the rows of a label that is not negative in any dimension
    rows: npt.NDArray[np.intp]  # their positions
    labels: npt.NDArray[np.integer]  # their group, numbered in ``order``
    out_shape: tuple[int, ...]
    n_groups: int


def _resolve_labels(
    group_idx: npt.NDArray[np.integer],
    a: np.ndarray,
    size: int | tuple[int, ...] | None,
    skip_negative_idx: bool,
    order: RavelOrder,
) -> _Labels:
    """The groups of the rows and the shape of the answer, the labels refused
    in the words of the package where they name no group of the size."""
    if group_idx.ndim > 2:
        # labels as deep as these name no group; the package says so in its
        # own words, and the loop that measures it says so in the same ones
        raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
    # the rows of a label that is not negative in any dimension: the only ones
    # the groups gather, the only ones that set or are checked against a size.
    # A negative label is refused first, in the words of the package
    in_group = cast("npt.NDArray[np.bool_]", (group_idx >= 0).all(axis=0) if group_idx.ndim > 1 else group_idx >= 0)
    if not skip_negative_idx and not in_group.all():
        raise ValueError(NEGATIVE_INDICES)
    rows = np.flatnonzero(in_group)
    if group_idx.ndim <= 1 and size is not None and not isinstance(size, (int, np.integer)):
        # labels of one dimension name groups of one dimension: the size is
        # the number of them, and no sequence of sizes
        raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
    if group_idx.ndim > 1 and size is None:
        raise NotImplementedError(REFERENCE_NEEDS_SIZE)

    out_shape: tuple[int, ...]
    if size is None:
        n_groups = int(group_idx[rows].max()) + 1 if rows.size else 0
        out_shape = (n_groups,)
    elif isinstance(size, (int, np.integer)):
        n_groups = int(size)
        out_shape = (n_groups,)
    else:
        out_shape = tuple(int(dim) for dim in size)
        n_groups = int(np.prod(out_shape))
    if group_idx.ndim <= 1 and rows.size and int(group_idx[rows].max()) >= n_groups:
        raise ValueError(TOO_LARGE_FOR_SIZE.format(size=n_groups))
    if a.ndim == 1 and a.shape[0] != group_idx.shape[-1]:
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)
    labels = (
        group_idx[rows] if group_idx.ndim <= 1 else np.ravel_multi_index(group_idx[:, rows], out_shape, order=order)
    )
    return _Labels(in_group, rows, labels, out_shape, n_groups)


def aggregate_ref(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    *,
    func: str | Callable[..., Any],
    size: int | tuple[int, ...] | None = None,
    fill_value: Any = DEFAULT_FILL_VALUE,
    dtype: np.dtype | None = None,
    skip_negative_idx: bool = False,
    order: RavelOrder = "C",
    **kwargs: Any,
) -> npt.NDArray[np.number]:
    """``aggregate(group_idx, a, func=func, ...)`` computed one group at a time.

    Accepts the name of a function or the function itself - a numpy function
    stands for the name it carries, which is how the callers of the package
    spell it - one- or multi-dimensional labels and the keyword arguments the
    reference can express at all; anything else raises instead of quietly
    returning something else.  An absent group takes ``fill_value``, or the
    function default that ``numpy_groupies`` itself uses, and a fill value that
    does not fit the result dtype is refused the same way the package refuses
    it.

    A negative label is refused, or with ``skip_negative_idx=True`` a row
    whose label is negative in any dimension is in no group: the groups gather
    the other rows alone, the largest of their labels sets the size where none
    is given, a position stays the one in the input, and an answer per row
    fills the skipped rows.

    Labels of more dimensions name their cell in ``order``, C or F: the cell
    is numbered in that order, and the groups of the numbers are laid into
    the cells of the size in that order - the cell (0, 1) of a size (2, 3) is
    the group 1 in C order and the group 2 in F order.
    """
    # a sequence of python values has no dtype to ask before it is one
    values_dtype = getattr(a, "dtype", None)
    fill_value = unwrap_scalar_fill(fill_value)
    group_idx = np.asarray(group_idx)
    a = np.asarray(a)
    # the loop knows the canonical names of the package and none of their
    # aliases (``"amax"``, ``"add"``): a function of numpy is the function of
    # the name it carries, a callable of the caller's own is held to the fill
    # and the dtype it asks for before the loop says it computes none
    name = func if isinstance(func, str) else getattr(func, "__name__", None)
    if isinstance(func, str) and name not in _REF_FUNCS:
        raise NotImplementedError(REFERENCE_FUNCTION_UNKNOWN.format(func=func))
    # the fill, the dtype and the arguments of the function come before the
    # labels and the values, as in the package
    _refuse_a_fill_or_dtype(func, name, fill_value, dtype, values_dtype)
    check_function_arguments(name, kwargs)
    if name not in _REF_FUNCS:
        raise NotImplementedError(REFERENCE_FUNCTION_UNKNOWN.format(func=func))
    if a.dtype.kind == "S" and isinstance(func, str):
        # byte strings are no values of a function of the package: the
        # caller decodes them into strings
        raise TypeError(BYTES_NOT_TAKEN)
    if a.dtype.kind == "U":
        # strings are counted, ordered and handed out: a function that
        # computes with its values is refused for them by name
        check_string_function(func)
    # a name of the table of the reference is a name of the package
    fill_name = cast("FuncName", name)
    # the count of the values is a whole number, and none below zero.  The
    # default of k is written down here on purpose: the reference measures
    # the package and must not import the defaults it judges
    k = resolve_topk_count(kwargs.get("k", 5)) if name == "topk" else 0
    in_group, rows, labels, out_shape, n_groups = _resolve_labels(group_idx, a, size, skip_negative_idx, order)
    if values_dtype is None:
        # the rules of the values, asked of a sequence once it is an array
        check_requested_dtype(name, dtype, a.dtype)
        check_temporal_dtype(name, dtype, a.dtype)
        check_fill_kind(fill_value, a.dtype)
        _refuse_a_temporal_fill_of_a_position(name, fill_value, a.dtype)

    # the rows of the topk are the groups of one dimension, and the shape of
    # the answer adds the column of the k values to them
    _refuse_a_topk_out_of_a_matrix(name, len(out_shape) + 1)

    call = _REF_FUNCS[name]
    # an answer of dates or durations is computed in their own dtype, the only
    # one it takes, and the fill read as one of them
    if a.dtype.kind in TEMPORAL_KINDS:
        _refuse_what_numpy_refuses_of_temporal(name, a.dtype)
        if name in _REF_TEMPORAL_VALUES:
            fill_value = _temporal_fill_ref(name, fill_value, a.dtype)
            dtype = None

    # an answer per input item has a cell for every value, or no place
    _refuse_an_answer_per_item_out_of_a_matrix(name, group_idx.shape[-1], out_shape)
    computing = _resolve_computing_dtype(name, call, a.dtype, dtype, fill_value)

    def _group_values(index: npt.NDArray[np.integer]) -> npt.NDArray[np.number]:
        """the values of one group, the arithmetic of the integers widened.

        The sums, products and running functions would wrap in the dtype of
        narrow values, and numpy widens its own the same way: narrow integers
        are carried in the accumulator of their own sign (int64/uint64).
        The functions that only compare or hand the values out answer the
        very same values either way.  An answer wider than the one of the
        values is computed in its own dtype (``_resolve_computing_dtype``).
        """
        values: npt.NDArray[np.number] = a[index]
        if computing is not None:
            return values.astype(computing)
        if values.dtype.kind == "i" and values.dtype.itemsize < 8:
            return values.astype(np.int64)
        if values.dtype.kind == "u" and values.dtype.itemsize < 8:
            return values.astype(np.uint64)
        return values

    # one stable argsort gathers the groups, each of them in the order its
    # values had in the input - the arg reductions report an input position
    rows_by_group = rows[np.argsort(labels, kind="stable")]
    bounds = np.r_[0, np.cumsum(np.bincount(labels, minlength=n_groups))]
    positions = {}
    results = {}
    for group in range(n_groups):
        pos = rows_by_group[bounds[group] : bounds[group + 1]]
        if not pos.size:
            continue
        if name in _REF_SEEDED_BY_FILL:
            # the running extreme starts at the fill value - the places before
            # the first value of a group hold it
            fill = default_fill_value(fill_name, a.dtype) if fill_value is DEFAULT_FILL_VALUE else fill_value
            value = call(_group_values(pos), pos, fill_value=fill, **kwargs)
        else:
            value = call(_group_values(pos), pos, **kwargs)
        if value is None:
            # the function has no answer for this group, which is handled like
            # an empty one: it takes the fill value
            continue
        positions[group] = pos
        results[group] = value
    _refuse_an_answer_out_of_range(name, results, positions, dtype)

    if name == "array":
        # the result is a sequence per group, so the object array of them is
        # built element by element - a group that received no value takes the
        # fill value, which is by default the values of no row: an empty array
        # of their dtype
        if fill_value is not DEFAULT_FILL_VALUE:
            check_result_fill_value(fill_value, dtype or np.dtype(object), name, requested=dtype is not None)
        flat = np.empty(n_groups, dtype=object)
        for group in range(n_groups):
            flat[group] = np.empty(0, dtype=a.dtype) if fill_value is DEFAULT_FILL_VALUE else fill_value
        for group, value in results.items():
            flat[group] = value
        return flat.reshape(out_shape, order=order)

    if name == "topk":
        # the result holds k values per group, so it is a matrix with a row per
        # group - the places of a group that received fewer than k values take
        # the fill value.  The values are handed out in their own dtype (the
        # topk takes none), which holds the fill as well
        fill, out_dtype = _resolve_fill_and_dtype(
            fill_name, fill_value, a.dtype, is_widened=True, is_requested=dtype is not None
        )
        ret = np.full((n_groups, k), fill, dtype=out_dtype)
        for group, value in results.items():
            ret[group, : len(value)] = value
        return ret

    if name in _REF_ONE_PER_ITEM:
        # the result holds one slot per input item, so a group that is not in
        # the labels simply has no slot - nothing to fill but the slots of the
        # skipped rows, nothing that could be left uninitialized.  The cumulative functions follow numpy's own
        # promotion, the sort keeps the dtype of what it was given, and
        # without a dtype asked for both hold the fill of a skipped row too.
        # an input without a value has no group to ask for the dtype of the answer
        out_dtype = dtype or (np.asarray(next(iter(results.values()))).dtype if results else a.dtype)
        if fill_value is DEFAULT_FILL_VALUE and name == "sort":
            # the sorted values of a group fill no place of it, so a skipped
            # row of them is nothing of its kind: no text, nought (and no date,
            # ``_temporal_fill_ref``)
            fill = "" if out_dtype.kind in "US" else 0
        else:
            fill, out_dtype = _resolve_fill_and_dtype(
                fill_name, fill_value, out_dtype, is_widened=dtype is None, is_requested=dtype is not None
            )
        ret = np.empty(a.shape, dtype=out_dtype)
        if rows.size < a.size:
            # a skipped row has no value of its own: it takes the fill value
            ret[~in_group] = fill
        for group, values in results.items():
            ret[positions[group]] = values
        return ret

    out_dtype = np.dtype(dtype) if dtype is not None else _resolve_result_dtype(call, a.dtype)
    # a group without values holds the fill as it is: a fraction among
    # integers makes floats of them all, a number out of their range wider ones
    fill, out_dtype = _resolve_fill_and_dtype(
        fill_name,
        fill_value,
        out_dtype,
        is_widened=dtype is None and name not in _REF_POSITIONS_AND_COUNTS,
        is_requested=dtype is not None,
    )
    ret = np.full(n_groups, fill, dtype=out_dtype)
    for group, value in results.items():
        ret.flat[group] = value
    return ret.reshape(out_shape, order=order)


def aggregate_ref_along_axis(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    *,
    func: str | Callable[..., Any],
    axis: int,
    size: int | None = None,
    **kwargs: Any,
) -> npt.NDArray[np.number]:
    """``aggregate`` along an axis, computed one slice at a time.

    Every slice beside the axis is a group of its own, and the values of the
    slice are grouped by the labels of the axis.  The shape of the answer
    follows the shape of the input: the dimension of the axis holds the
    groups, the other ones the slices beside it.  The functions that answer
    one value per input item keep the dimension of the axis as it is.  The
    topk answers a row per group, so it asks for a one-dimensional input.
    With ``skip_negative_idx=True`` a negative label skips its slice of every
    slice beside the axis, and sets no size.
    """
    labels = np.asarray(group_idx).ravel()
    a = np.asarray(a)
    name = func if isinstance(func, str) else getattr(func, "__name__", None)
    # the fill and the dtype of the call come before its shape, as in the package
    fill_value = unwrap_scalar_fill(kwargs.get("fill_value", DEFAULT_FILL_VALUE))
    _refuse_a_fill_or_dtype(func, name, fill_value, kwargs.get("dtype"), a.dtype)
    # the rows of the topk are the groups of the axis, the columns its values:
    # the slices beside the axis are the dimensions the answer gains over it
    _refuse_a_topk_out_of_a_matrix(name, a.ndim + 1)
    axis = axis % a.ndim
    moved = np.moveaxis(a, axis, -1)
    # a skipped negative label sets no size - every label negative, no group
    n_groups = max(int(labels.max(initial=-1)) + 1, 0) if size is None else int(size)
    results = [
        aggregate_ref(labels, moved[index], func=func, size=n_groups, **kwargs)
        for index in np.ndindex(*moved.shape[:-1])
    ]
    first = results[0]
    ret = np.empty(moved.shape[:-1] + first.shape, dtype=first.dtype)
    for index, values in zip(np.ndindex(*moved.shape[:-1]), results):
        ret[index] = values
    if a.ndim == 1:
        # no slice beside the axis: the answer is the one the group loop gives,
        # and the columns of the topk follow the rows they belong to
        return ret
    return np.moveaxis(ret, -1, axis)


def _is_missing(value: Any) -> bool:
    """Whether the value is the nan or the NaT of its dtype - a nan in either part, for a complex one."""
    if isinstance(value, (np.floating, np.complexfloating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _same_value(one: Any, other: Any) -> bool:
    """Whether the labelling takes the two values for one.

    The missing values of a dtype are one value, whatever numpy says about a
    nan and itself.  An object is itself, and beside that whatever python calls
    equal to it - what answers neither yes nor no (a ``pandas.NA``) is not.
    """
    if one is other:
        return True
    if _is_missing(one) or _is_missing(other):
        return _is_missing(one) and _is_missing(other)
    try:
        return bool(one == other)
    except (TypeError, ValueError):
        return False


def _sort_key(value: Any) -> tuple[Any, ...]:
    """The place of a value among the sorted ones, as numpy sorts: the missing last, the complex by their parts."""
    if _is_missing(value):
        return (1,)
    if isinstance(value, np.complexfloating):
        return (0, value.real, value.imag)
    return (0, value)


def to_labels_ref(values: npt.ArrayLike, sort: bool = False) -> tuple[npt.NDArray[np.intp], np.ndarray]:
    """``to_labels`` spelled out: every value is compared with the values seen before it.

    A value that is none of them gets the next label; the labels and the value
    every label appeared with first are the answer.  The loop is quadratic and
    knows neither a hash nor a sort of the rows, so it shares nothing with the
    backends it is the specification of - and it is for small columns only.
    ``sort`` counts the labels in the order of their sorted values instead.
    """
    arr = np.asarray(values)
    first_rows: list[int] = []
    labels = np.empty(arr.shape[0], dtype=np.intp)
    for row in range(arr.shape[0]):
        for label, first_row in enumerate(first_rows):
            if _same_value(arr[row], arr[first_row]):
                labels[row] = label
                break
        else:
            labels[row] = len(first_rows)
            first_rows.append(row)
    uniques = arr[np.array(first_rows, dtype=np.intp)]
    if sort:
        order = sorted(range(len(first_rows)), key=lambda label: _sort_key(uniques[label]))
        rank = np.empty(len(order), dtype=np.intp)
        rank[np.array(order, dtype=np.intp)] = np.arange(len(order), dtype=np.intp)
        return rank[labels], uniques[np.array(order, dtype=np.intp)]
    return labels, uniques
