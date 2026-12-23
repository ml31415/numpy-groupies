"""``aggregate`` as a plain group loop: the reference the implementations are tested and benchmarked against.

One numpy call per group; no bincount, no ufunc trick, no compiled kernel. Dtypes come from the numpy
function of the same name, not from the package's widening policy, so the loop stays independent of
the code it measures. The checks of fills, dtypes and arguments and the refusal texts come from
``numpy_groupies.validation``, the default fills and their checks from ``numpy_groupies.fills``, so a refused call
is refused in the same words.

It is not an implementation of ``aggregate`` and is never picked by it. It lives in the package because the benchmarks
use it (the ``grouploop`` column).
"""

import builtins
import datetime
import math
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
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    CALLABLE_RESULT_NOT_A_STRING,
    CALLABLE_RESULT_NOT_OF_TEMPORAL_DTYPE,
    CALLABLE_RESULTS_SUBJECT,
    DTYPE_BOOL_NOT_HELD,
    DTYPE_COMPLEX_NOT_HELD,
    DTYPE_FLOAT_RESULT_NOT_INTEGER,
    DTYPE_STRING_NOT_TAKEN,
    DTYPE_TEMPORAL_KEPT,
    DTYPE_TEMPORAL_NOT_TAKEN,
    EXACT_FLOAT64_INTEGER_LIMIT,
    FILL_NOT_POSITION,
    FILL_TEMPORAL_NOT_POSITION_OR_COUNT,
    GROUP_IDX_TOO_MANY_DIMS,
    GROUP_IDX_WITHOUT_ROWS,
    KIND_WORDS,
    LENGTH_MISMATCH_OR_SCALAR,
    MOMENTS_NOT_FOR_COMPLEX,
    NEGATIVE_INDICES,
    ONE_PER_ITEM_NO_PLACE,
    OUTPUT_SIZE_NOT_SCALAR,
    REFERENCE_FUNCTION_UNKNOWN,
    RESULT_BEYOND_MEMORY,
    STRING_DTYPE_NEEDED,
    STRING_DTYPE_TOO_NARROW,
    TEMPORAL_FUNCTION_REFUSED,
    TEMPORAL_KINDS,
    TOO_LARGE_FOR_DIMENSION,
    TOO_LARGE_FOR_SIZE,
    TOPK_NEEDS_FLAT_GROUP_IDX,
    VALUES_SUBJECT,
    OutOfRangeError,
    check_complex_dtype,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_function_arguments,
    check_integer_mean_overflow,
    check_integer_variance_span_overflow,
    check_integers_fit_dtype,
    check_position_or_count_fill,
    check_requested_byte_order,
    check_requested_dtype,
    check_result_fits_memory,
    check_size_is_integer,
    check_string_function,
    fill_unit_refusal,
    name_dtype,
    object_column_refusal,
    position_or_count_refusal,
    resolve_result_fill_number,
    resolve_topk_count,
    temporal_fill_refusal,
    temporal_kind,
    tick_range_refusal,
)


def _mask_missing(values: np.ndarray) -> npt.NDArray[np.bool_]:
    """Mask of nan (either part of a complex value) and NaT; strings are never missing."""
    if values.dtype.kind == "U":
        return np.zeros(values.shape, dtype=bool)
    missing: npt.NDArray[np.bool_] = np.isnan(values)
    return missing


def _drop_nans(values: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """The values that are no nan (either part of a complex value)."""
    kept: npt.NDArray[np.floating] = values[~_mask_missing(values)]
    return kept


def _ignore_positions(numpy_function: Callable[..., Any]) -> Callable[[np.ndarray, np.ndarray], Any]:
    """A group function of the values alone."""

    def one_group(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer]) -> Any:
        return numpy_function(values)

    one_group.__name__ = getattr(numpy_function, "__name__", "one_group")
    return one_group


def _at_a_position(numpy_function: Callable[..., Any]) -> Callable[[np.ndarray, np.ndarray], Any]:
    """A group function answering the input position of the value numpy's arg function picks."""

    def one_group(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer]) -> Any:
        return pos[numpy_function(values)]

    one_group.__name__ = f"at_{numpy_function.__name__}"
    return one_group


def _extreme_ref(numpy_function: Callable[..., Any], python_function: Callable[..., Any]) -> Callable[..., Any]:
    """Min or max of a group; strings use python's ``min``/``max`` (numpy has none for strings)."""

    def one_group(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
        if values.dtype.kind == "U":
            return python_function(values)
        return numpy_function(values)

    one_group.__name__ = numpy_function.__name__
    return one_group


def _exact_mean_of_ticks(values: npt.NDArray[np.generic]) -> Fraction | None:
    """Exact mean of the ticks as a Fraction, summed as python ints; None if a NaT is among them."""
    if np.isnat(values).any():
        return None
    ticks = [int(tick) for tick in values.view(np.int64)]
    return Fraction(sum(ticks), len(ticks))


def _temporal_mean_ref(values: npt.NDArray[np.generic], pos: npt.NDArray[np.integer]) -> Any:
    """Mean of dates or durations: the exact tick mean, cut towards zero."""
    mean = _exact_mean_of_ticks(values)
    if mean is None:
        return np.array("NaT", dtype=values.dtype)[()]
    return np.array(int(mean), dtype=np.int64).view(values.dtype)[()]


def _compose_complex(real: Any, imag: Any, dtype: np.dtype) -> np.complexfloating:
    """The complex number of ``dtype`` with the two parts computed apart.

    A complex number divided, scaled or interpolated by a real one is computed part by part (C99 Annex G,
    mixed-mode arithmetic), so that a nan or an infinity stays in its part; numpy turns the real number into a
    complex one first, which carries a nan into the other part.
    """
    value = np.empty((), dtype=dtype)
    value.real = real
    value.imag = imag
    return cast("np.complexfloating", value[()])


def _interpolate_part(low: Any, high: Any, gamma: float) -> Any:
    """The value a fraction ``gamma`` of the way from one real part to the other: from the lower one below a
    half, from the upper one from a half on, as numpy's ``_lerp``; where their difference is not finite, the
    weighted sum, which keeps an infinity. The rule of ``interpolation.interpolate``, stated here in the
    reference's own words, not imported."""
    # no warning: a nan or an infinity of the arithmetic is the result, as in the implementations
    with np.errstate(invalid="ignore", over="ignore"):
        diff = high - low
        if not np.isfinite(diff):
            return low * (1 - gamma) + high * gamma
        if gamma < 0.5:
            return low + diff * gamma
        return high - diff * (1 - gamma)


def _mean_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    """Mean of a group.

    Integers and flags: the exact quotient, rounded once to float64; complex values: the sum divided part by
    part (``_compose_complex``); dates and durations: ``_temporal_mean_ref``.
    """
    if values.dtype.kind in TEMPORAL_KINDS:
        return _temporal_mean_ref(values, pos)
    if values.dtype.kind in "biu":
        return np.float64(sum(values.tolist()) / len(values))
    if values.dtype.kind == "c":
        total = np.sum(values)
        return _compose_complex(total.real / len(values), total.imag / len(values), values.dtype)
    return np.mean(values)


def _median_ref(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
    """Median of a group; complex values, dates and durations: the quantile at 0.5."""
    if values.dtype.kind in TEMPORAL_KINDS:
        return _temporal_quantile_ref(values, 0.5, "linear")
    if values.dtype.kind == "c":
        # the middle of two complex values part by part, where np.median divides their sum as a complex number
        return _quantile_ref(values, 0.5)
    return np.median(values)


def _temporal_quantile_ref(values: npt.NDArray[np.generic], q: float, method: str) -> Any:
    """Quantile of dates or durations: exact interpolation between the neighbours on the ticks, cut towards zero.

    A NaT among the values is the answer. numpy's own quantile of durations differs (numpy/numpy#33692).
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
    """Quantile of a group: the value at the rank ``q * (n - 1)`` of the ordered values, by numpy's ``method``.

    A rank on a value is that value; a rank between two values interpolates them (``_interpolate_part``), in
    float64 at least and rounded once into the dtype numpy gives the result: float64 for integers and flags,
    which are the numbers 0 and 1, the dtype of the values for floats and complex values. Complex values are
    ordered by real part, then imaginary part, and interpolated part by part (``_compose_complex``). A nan
    among the values is the result. Dates and durations: ``_temporal_quantile_ref``.
    Example: the quantile at 0.5 of ``[inf, 2., 3.]`` is ``3.``, at 0.75 of ``[inf, 2.]`` it is ``inf``.
    """
    if values.dtype.kind in "mM":
        return _temporal_quantile_ref(values, q, method)
    numbers = _as_numbers(values)
    dtype = numbers.dtype if numbers.dtype.kind in "fc" else np.dtype(np.float64)
    if np.isnan(numbers).any():
        # a nan in either part makes the value incomparable, and the group
        # answers with a nan in both parts
        return numbers[0] * np.nan
    ordered = np.sort(numbers)
    pos = q * (len(ordered) - 1)
    lower = int(np.floor(pos))
    upper = int(np.ceil(pos))
    if method == "nearest":
        return dtype.type(ordered[min(int(np.round(pos)), len(ordered) - 1)])
    if lower == upper:
        return dtype.type(ordered[lower])
    low, high = ordered[lower], ordered[upper]
    if method == "lower":
        return dtype.type(low)
    if method == "higher":
        return dtype.type(high)
    gamma = 0.5 if method == "midpoint" else pos - lower
    # integers as python integers, whose difference neither wraps nor rounds
    part = int if ordered.dtype.kind in "iu" else np.result_type(ordered.real.dtype, np.float64).type
    if dtype.kind != "c":
        return dtype.type(_interpolate_part(part(low), part(high), gamma))
    return _compose_complex(
        _interpolate_part(part(low.real), part(high.real), gamma),
        _interpolate_part(part(low.imag), part(high.imag), gamma),
        dtype,
    )


def _skip_nans(one_group: Callable[..., Any]) -> Callable[..., Any]:
    """The nan variant of a group function: the same call on the values that are no nan; None if none are left."""

    def nan_variant(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], **kwargs: Any) -> Any:
        keep = ~_mask_missing(values)
        if not keep.any():
            return None
        return one_group(values[keep], pos[keep], **kwargs)

    nan_variant.__name__ = f"nan_{one_group.__name__}"
    return nan_variant


def _poisoned_by_a_nan(one_group: Callable[..., Any]) -> Callable[..., Any]:
    """The plain variant of a position function: None (the fill) if the group holds a nan."""

    def one_group_or_nothing(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], **kwargs: Any) -> Any:
        if _mask_missing(values).any():
            return None
        return one_group(values, pos, **kwargs)

    one_group_or_nothing.__name__ = f"poisoned_{one_group.__name__}"
    return one_group_or_nothing


def _as_numbers(values: np.ndarray) -> np.ndarray:
    """The values as numbers; flags as float64 (numpy adds flags as a logical or and subtracts none)."""
    return values.astype(np.float64) if values.dtype.kind == "b" else values


def _trapezoid_of(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], dx: float = 1.0) -> Any:
    """The trapezoidal integral of a group; complex values part by part (``_compose_complex``)."""
    numbers = _as_numbers(values)
    if numbers.dtype.kind == "c":
        return _compose_complex(np.trapezoid(numbers.real, dx=dx), np.trapezoid(numbers.imag, dx=dx), numbers.dtype)
    return np.trapezoid(numbers, dx=dx)


def _sum_of_squares(values: npt.NDArray[np.floating], pos: npt.NDArray[np.integer], skip_nan: bool = False) -> Any:
    """Sum of squared magnitudes (real for complex values); integers and flags are squared in the dtype numpy
    sums them in (int64, uint64 for unsigned values)."""
    if skip_nan:
        values = _drop_nans(values)
    if values.dtype.kind in "iub":
        return np.sum(values.astype(np.sum(values[:0]).dtype) ** 2)
    if np.iscomplexobj(values):
        return np.sum(values.real**2 + values.imag**2)
    return np.sum(np.abs(values) ** 2)


def _compute_spread(spread: Callable[..., Any], values: npt.NDArray[np.number], ddof: int) -> Any:
    """``spread`` (``np.var`` or ``np.std``) of the values; float16 values are computed in float32 and rounded
    back once, as their squares sum beyond float16 where their mean does not; a variance beyond float16 is
    its infinity."""
    if values.dtype == np.float16:
        with np.errstate(over="ignore"):
            return np.float16(spread(values, ddof=ddof, dtype=np.float32))
    return spread(values, ddof=ddof)


def _centre_integers_beyond_floats(values: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Integers of a group float64 does not hold, as their deviations from the first value of the group, formed
    exactly (uint64 values as their int64 deviations): their spread is that of the deviations, which float64
    holds where the values collapse into equal floats. Integers within 2**53, and other values, as they are.
    """
    if values.dtype.kind not in "iu" or not values.size:
        return values
    if max(int(values.max()), -int(values.min())) <= EXACT_FLOAT64_INTEGER_LIMIT:
        return values
    first = int(values[0])
    # (int64 holds them: a call whose integers span more is refused before its groups)
    return np.array([value - first for value in values.tolist()], dtype=np.int64)


def _var_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], ddof: int = 0) -> Any:
    """Variance of a group; None (the fill) if the group has no more than ``ddof`` values."""
    if len(values) - ddof <= 0:
        return None
    return _compute_spread(np.var, values, ddof)


def _std_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], ddof: int = 0) -> Any:
    """Standard deviation of a group; None (the fill) if the group has no more than ``ddof`` values."""
    if len(values) - ddof <= 0:
        return None
    return _compute_spread(np.std, values, ddof)


def _nunique_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> int:
    """The number of distinct values of a group; all nans (either part of a complex value) count as one."""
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
    """Deviations from the mean in float64, centered on the first value so equal values give exact zeros.
    Values held in a complex dtype asked for are real ones (skew and kurt refuse complex values): their real
    parts are the values."""
    values = values.real.astype(np.float64, copy=False)
    devs = values - values[0]
    centered: npt.NDArray[np.floating] = devs - devs.mean()
    return centered


def _derive_moment_type(values: npt.NDArray[np.number]) -> type[np.floating]:
    """The scalar type of a moment of real values, as of their variance: floats keep theirs, others take float64."""
    return values.dtype.type if issubclass(values.dtype.type, np.floating) else np.float64


def _skew_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> np.floating:
    """Skewness with the pandas size correction, computed in float64; nan below 3 values, 0.0 for equal values."""
    moment_type = _derive_moment_type(values)
    n = len(values)
    if n < 3:
        return moment_type("nan")
    devs = _deviations(values)
    # the arithmetic of a group makes its infinity or its nan, without a warning
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        s2 = (devs**2).sum()
        if s2 == 0:
            return moment_type(0.0)
        s3 = (devs**3).sum()
        return moment_type(n * (n - 1) ** 0.5 / (n - 2) * s3 / s2**1.5)


def _kurt_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> np.floating:
    """Excess kurtosis with the pandas size correction, computed in float64; nan below 4 values, 0.0 for equal
    values."""
    moment_type = _derive_moment_type(values)
    n = len(values)
    if n < 4:
        return moment_type("nan")
    devs = _deviations(values)
    # the arithmetic of a group makes its infinity or its nan, without a warning
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        s2 = (devs**2).sum()
        if s2 == 0:
            return moment_type(0.0)
        s4 = (devs**4).sum()
        return moment_type(
            n * (n + 1) * (n - 1) * s4 / ((n - 2) * (n - 3) * s2**2) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
        )


def _is_rounded_to_infinity(number: Any, dtype: np.dtype) -> bool:
    """Whether a finite real number is an infinity as a float of ``dtype`` (of the parts of a complex one)."""
    try:
        value = float(number)
    except OverflowError:
        return True
    with np.errstate(over="ignore"):
        return bool(np.isfinite(value)) and bool(np.isinf(np.finfo(dtype).dtype.type(value)))


def _is_fill_held(dtype: np.dtype, fill: Any) -> bool:
    """Whether ``dtype`` holds the number ``fill`` as it is.

    Integers hold a whole number of their range, floats any number that does not round to infinity.
    """
    if dtype.kind in "iu":
        if isinstance(fill, (float, np.floating)) and not (np.isfinite(fill) and float(fill).is_integer()):
            return False
        info = np.iinfo(dtype)
        return int(info.min) <= int(fill) <= int(info.max)
    parts = (fill.real, fill.imag) if isinstance(fill, (complex, np.complexfloating)) else (fill,)
    return not any(_is_rounded_to_infinity(part, dtype) for part in parts)


# fill-widening candidates in trial order: int32, int64 (unsigned only for a non-negative fill), float64;
# floats widen within their kind
_REF_WIDER_SIGNED = (np.dtype(np.int32), np.dtype(np.int64))
_REF_WIDER_UNSIGNED = (np.dtype(np.uint32), np.dtype(np.uint64))
_REF_WIDER_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_REF_WIDER_COMPLEX = (np.dtype(np.complex128),)


def _read_fill_in(dtype: np.dtype, fill: Any) -> Any:
    """The fill as a number of ``dtype``: a complex fill with no imaginary part is real where ``dtype`` is."""
    if isinstance(fill, (complex, np.complexfloating)) and fill.imag == 0 and dtype.kind in "biuf":
        return fill.real
    return fill


def _resolve_dtype_for_fill(dtype: np.dtype, fill: Any) -> np.dtype:
    """The dtype that holds both the values and the fill, where no dtype was asked for.

    Integers widen to int32, int64, then float64 (unsigned only for a non-negative fill); floats and complex
    to the next width of their kind; strings to the longer length. Anything else is returned unchanged
    and refused later by ``validation``.
    Example: int8 values with fill 300 give int32; with fill 3.5 they give float64.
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


def _resolve_function_name(func: str | Callable[..., Any]) -> str:
    """The name of the function ``func`` stands for: a name stands for itself, a function of numpy or a builtin
    for the function of its name. A callable of the caller names none, whatever it is called: empty.
    Example: ``np.sum`` and ``sum`` stand for ``"sum"``, a ``def sum(x)`` of the caller for none.
    """
    if isinstance(func, str):
        return func
    name = getattr(func, "__name__", "")
    if func is getattr(np, name, None) or func is getattr(builtins, name, None):
        return name
    return ""


def _callers_call(func: Callable[..., Any]) -> Callable[..., Any]:
    """A callable of the caller as a one-group function: called with the values of the group alone."""

    def one_group(values: np.ndarray, pos: npt.NDArray[np.integer], **kwargs: Any) -> Any:
        return func(values)

    return one_group


def _resolve_callers_dtype(func: Any, results: list[Any], values_dtype: np.dtype) -> np.dtype:
    """The dtype of the answer of a callable of the caller where none was asked for: the dtype numpy gives its
    answers together; where no group answers, the dtype of its answer for no values. Where the callable
    refuses no values, or the answers are neither numbers, strings, dates nor durations, float and complex
    values keep their dtype and other values answer float64. Strings are the answers of every group or of
    none, and so are dates or durations, all of one unit.
    Example: ``np.sum(x)`` of int64 values answers int64, ``np.mean(x)`` float64, ``x[0]`` of strings or of
    dates their dtype.
    """
    if not results:
        # no group answers: the callable asked for no values of their dtype, where it answers them
        try:
            results = [func(np.empty(0, dtype=values_dtype))]
        except Exception:  # noqa: BLE001 - any refusal of no values by the callable of the caller
            results = []
    results_dtype: np.dtype | None = np.asarray(results).dtype if results else None
    if results_dtype is not None and results_dtype.kind == "U":
        _check_callers_strings(func, results)
    temporal_dtype = _resolve_callers_temporal_dtype(func, results)
    if temporal_dtype is not None:
        return temporal_dtype
    if results_dtype is not None and results_dtype.kind in "biufcU":
        return results_dtype
    return values_dtype if values_dtype.kind in "fc" else np.dtype(np.float64)


def _check_callers_strings(func: Any, results: list[Any]) -> None:
    """Strings are the answers of every group of a callable of the caller: numpy would make strings of the
    answers beside the strings."""
    for value in results:
        if not isinstance(value, str):
            func_name = getattr(func, "__name__", func)
            raise TypeError(CALLABLE_RESULT_NOT_A_STRING.format(func=func_name, value=value))


def _resolve_callers_temporal_dtype(func: Any, results: list[Any]) -> np.dtype | None:
    """The dtype of the dates or durations a callable of the caller answers, ``None`` where it answers none: every
    answer is one of the kind and the unit of the first one."""
    temporal = [value for value in results if temporal_kind(value) is not None]
    if not temporal:
        return None
    temporal_dtype: np.dtype = temporal[0].dtype
    for value in results:
        if temporal_kind(value) is None or value.dtype != temporal_dtype:
            raise TypeError(
                CALLABLE_RESULT_NOT_OF_TEMPORAL_DTYPE.format(
                    func=getattr(func, "__name__", func),
                    value_word=KIND_WORDS[temporal_dtype.kind],
                    dtype=temporal_dtype,
                    value=value,
                )
            )
    return temporal_dtype


def _check_callers_dtype(func: Any, results: list[Any], dtype: npt.DTypeLike, values_dtype: np.dtype) -> None:
    """A dtype asked for of a callable of the caller is one of the kind of its answers, as for ``first`` of values
    of that kind, and the answers are of one kind as without it: strings take strings as wide as the longest of
    them, dates and durations their own dtype alone, numbers and flags numbers or flags - a flag dtype flags
    alone, an integer one no float or complex number, a real one no complex number. Objects are the callable's
    own dtype and take any answer; answers of none of these kinds are not asked.
    Example: ``x[-1]`` of ``["a", "bb", "ccc"]`` in ``"U5"`` is taken, in ``"U2"``, ``"S5"`` or ``int`` refused;
    ``len(x)`` in ``float`` is taken, in ``"U5"``, ``"M8[D]"`` or ``bool`` refused; ``x.mean()`` in ``int``
    refused; ``x[-1]`` of ``M8[D]`` dates in ``float`` or ``"M8[s]"`` refused.
    """
    requested = np.dtype(dtype)
    if requested.kind == "O":
        return
    if any(isinstance(value, str) for value in results):
        _check_callers_strings(func, results)
        if requested.kind != "U":
            raise TypeError(STRING_DTYPE_NEEDED.format(dtype=requested))
        width = max(len(value) for value in results)
        if requested.itemsize // np.dtype("U1").itemsize < width:
            raise TypeError(STRING_DTYPE_TOO_NARROW.format(dtype=requested, width=width))
        return
    temporal_dtype = _resolve_callers_temporal_dtype(func, results)
    if temporal_dtype is None:
        if not results or not all(
            isinstance(value, (bool, int, float, complex, np.number, np.bool_)) for value in results
        ):
            return
        if requested.kind not in "USMm":
            _check_callers_numbers_dtype(func, results, requested, dtype, values_dtype)
            return
    elif requested == temporal_dtype:
        return
    func_name = getattr(func, "__name__", func)
    if requested.kind in "US":
        raise TypeError(DTYPE_STRING_NOT_TAKEN.format(func=func_name, values=values_dtype, dtype=name_dtype(dtype)))
    if requested.kind in TEMPORAL_KINDS and (temporal_dtype is None or requested.kind != temporal_dtype.kind):
        raise TypeError(
            DTYPE_TEMPORAL_NOT_TAKEN.format(
                func=func_name, values=values_dtype, kind_word=KIND_WORDS[requested.kind], dtype=name_dtype(dtype)
            )
        )
    # dates or durations in a dtype of numbers, flags, another kind or another unit
    raise TypeError(DTYPE_TEMPORAL_KEPT.format(values=temporal_dtype, func=func_name, dtype=requested))


def _check_callers_numbers_dtype(
    func: Any, results: list[Any], requested: np.dtype, dtype: npt.DTypeLike, values_dtype: np.dtype
) -> None:
    """A dtype of numbers or flags asked for of a callable of the caller that answers numbers or flags holds every
    kind of them, as for ``first`` of values of that kind: ``bool`` flags alone, an integer dtype no float or
    complex number, a real dtype no complex number. Flags and integers are taken in any dtype of numbers."""
    kinds = {np.asarray(value).dtype.kind for value in results}
    func_name = getattr(func, "__name__", func)
    if requested.kind == "b" and kinds != {"b"}:
        raise TypeError(DTYPE_BOOL_NOT_HELD.format(func=func_name))
    if requested.kind in "iu" and kinds & {"f", "c"}:
        result = "complex number" if "c" in kinds else "float"
        raise TypeError(
            DTYPE_FLOAT_RESULT_NOT_INTEGER.format(
                func=func_name, values=values_dtype, result=result, dtype=name_dtype(dtype)
            )
        )
    if requested.kind == "f" and "c" in kinds:
        raise TypeError(DTYPE_COMPLEX_NOT_HELD.format(func=func_name, dtype=dtype))


def _nan_cum_extreme(kind: str) -> Callable[..., Any]:
    """Running extreme of a group; nans are skipped and places before the first value hold the fill."""

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], fill_value: Any = 0) -> Any:
        out = np.empty(values.size, dtype=_resolve_dtype_for_fill(values.dtype, fill_value))
        running = out.dtype.type(fill_value)
        seen = False
        for index, value in enumerate(values):
            if value != value:  # a nan - in either part of a complex value
                out[index] = running
                continue
            # a tie takes the later value, as numpy's plain running extreme does
            if not seen or (value >= running if kind == "max" else value <= running):
                running = value
            seen = True
            out[index] = running
        return out

    one_group.__name__ = f"nancum{kind}"
    return one_group


def _nan_cumprod(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
    """Running product of a group; nans are skipped, places before the first value hold 1."""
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
    """One group, ordered the way numpy orders it."""
    ordered = np.sort(values)
    if not reverse:
        return ordered
    # ascending order reversed, except nans (also in complex values), which stay last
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
    """The k largest (or smallest) values of a group, fewer if it has fewer; missing values are never selected."""
    ordered = np.sort(values[~_mask_missing(values)])
    if largest:
        ordered = ordered[::-1]
    return ordered[:k]


def _mode_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
    """Most frequent value of a group, the smallest on a tie; None (the fill) if only missing values."""
    if values.dtype.kind in "fc":
        usable = values[~np.isnan(values)]
    elif values.dtype.kind in "mM":
        usable = values[~np.isnat(values)]
    else:
        usable = values
    if usable.size == 0:
        return None
    ordered = np.sort(usable)
    # the first run of maximal length is the smallest of the most frequent values
    bounds = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    lengths = np.diff(np.append(bounds, ordered.size))
    return ordered[bounds[int(np.argmax(lengths))]]


def _resolve_result_dtype(call: Callable[..., Any], in_dtype: np.dtype) -> np.dtype:
    """The dtype numpy gives the operation for ``in_dtype``, probed with one value; strings keep ``in_dtype``."""
    probe = np.ones(1, dtype=in_dtype)
    result_dtype: np.dtype = np.asarray(call(probe, np.zeros(1, dtype=np.intp))).dtype
    if result_dtype.kind == "U":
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


# one-group functions by name: (values, positions) -> value, or None for "no answer, take the fill"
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
# the nan forms skip the nans; the plain arg reductions answer the fill for a group with a nan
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
    # (numpy's running extremes carry the first nan to the end of the group)
    "cummin": lambda v, pos: np.minimum.accumulate(v),
    "cummax": lambda v, pos: np.maximum.accumulate(v),
    "nancumprod": _nan_cumprod,
    "nancummin": _nan_cum_extreme("min"),
    "nancummax": _nan_cum_extreme("max"),
    "sort": lambda v, pos, reverse=False: _sort_ref(v, reverse=reverse),
    # k values of every group: a matrix with a row per group
    "topk": _topk_ref,
    # the values of a group, collected: a sequence per group
    "array": lambda v, pos: v,
}

# one value per input item: only the rows of a skipped negative label take the fill
_REF_ONE_PER_ITEM = frozenset(
    {"cumsum", "nancumsum", "cumprod", "cummin", "cummax", "nancumprod", "nancummin", "nancummax", "sort"}
)
# the nan forms of the running extremes: rows before the first value take the fill
_REF_SEEDED_BY_FILL = frozenset({"nancummin", "nancummax"})


def reference_names() -> list[str]:
    """The names of the functions the group loop computes."""
    return sorted(_REF_FUNCS)


def _resolve_strings_of_object_column(values: np.ndarray) -> np.ndarray:
    """The values of an object column as numpy's strings; the first value that is no string is refused."""
    for value in values.flat:
        if not isinstance(value, str):
            raise object_column_refusal(value)
    return values.astype(str)


def _refuse_a_topk_out_of_a_matrix(name: str | None, ndim_result: int) -> None:
    """Refuse a topk whose answer would have more than two dimensions."""
    if name == "topk" and ndim_result > 2:
        raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)


def _refuse_cells_int64_does_not_number(n_cells: int) -> None:
    """Refuse more cells than int64 numbers: the groups of every cell are numbered in it, also where the
    answer has one value per item, and that many cells are beyond the memory of any machine."""
    if n_cells > np.iinfo(np.int64).max:
        raise OutOfRangeError(RESULT_BEYOND_MEMORY)


# the moments float64 computes from the powers of the deviations
_REF_MOMENTS = frozenset({"skew", "kurt", "nanskew", "nankurt"})
# the spreads computed from the deviations of integers from the first value of their group
_REF_VARIANCES = frozenset({"var", "std", "nanvar", "nanstd"})


def _refuse_inexact_moments_of_integers(name: str, values: np.ndarray, rows: npt.NDArray[np.intp]) -> None:
    """Refuse the skewness and the kurtosis of integers where float64 would round their powers: where the
    number of the values times their largest magnitude passes 2**53 (``check_integer_mean_overflow``); and the
    variance and the standard deviation of integers whose deviations from the first value of a group int64 would
    not hold: where their largest and smallest value lie further apart (``check_integer_variance_span_overflow``).
    The values are those of the whole call in the ``rows`` that are in a group (along the last axis), of every
    slice along an axis - not those of one group, and no skipped row.
    """
    if (name not in _REF_MOMENTS and name not in _REF_VARIANCES) or values.dtype.kind not in "iu":
        return
    # (no value, also with rows in a group beside an empty dimension along an axis: nothing to refuse)
    counted = values[..., rows]
    if not counted.size:
        return
    low, high = int(counted.min()), int(counted.max())
    if name in _REF_VARIANCES:
        check_integer_variance_span_overflow(low, high)
    else:
        check_integer_mean_overflow(counted.size, max(high, -low))


def _prepare_group_values(values: np.ndarray, name: str, computing: np.dtype | None) -> np.ndarray:
    """The values of one group as the loop computes them: in ``computing`` where there is one, narrow integers
    widened to int64/uint64, as numpy accumulates them; the integers of a spread beyond float64 centred before
    they become numbers of another dtype. A callable of the caller takes them as they are."""
    if name in _REF_VARIANCES:
        values = _centre_integers_beyond_floats(values)
    if computing is not None:
        return values.astype(computing)
    if name not in _REF_FUNCS:
        return values
    if values.dtype.kind == "i" and values.dtype.itemsize < 8:
        return values.astype(np.int64)
    if values.dtype.kind == "u" and values.dtype.itemsize < 8:
        return values.astype(np.uint64)
    return values


def _compute_group(
    name: str,
    call: Callable[..., Any],
    computing: np.dtype | None,
    fill_value: Any,
    values: np.ndarray,
    pos: npt.NDArray[np.intp],
    kwargs: dict[str, Any],
) -> Any:
    """The result of the group of ``values`` at ``pos``; None where it has none and takes the fill."""
    group_values = _prepare_group_values(values, name, computing)
    if name in _REF_SEEDED_BY_FILL:
        fill = (
            default_fill_value(cast("FuncName", name), values.dtype) if fill_value is DEFAULT_FILL_VALUE else fill_value
        )
        return call(group_values, pos, fill_value=fill, **kwargs)
    return call(group_values, pos, **kwargs)


def _resolve_result_fill_and_dtype(
    name: str,
    call: Callable[..., Any],
    fill_value: Any,
    dtype: np.dtype | None,
    values_dtype: np.dtype,
    item_dtype: np.dtype,
) -> tuple[Any, npt.DTypeLike | None]:
    """The fill of a group without a result and the dtype of the result, which the dtypes and the arguments decide
    before a group is computed: the dtype numpy gives the function, or the one asked for, widened for the fill;
    a fill it does not hold refused. ``item_dtype``: the dtype of the results of a function of one result per
    item. A callable of the caller has neither yet: its results decide them (None).
    """
    if name not in _REF_FUNCS:
        return fill_value, None
    fill_name = cast("FuncName", name)
    is_requested = dtype is not None
    if name == "array":
        # a sequence per group: the default fill is an empty array of the values' dtype
        if fill_value is not DEFAULT_FILL_VALUE:
            check_result_fill_value(fill_value, dtype or np.dtype(object), name, requested=is_requested)
        return fill_value, dtype
    if name == "topk":
        # a row of k values per group, in the values' dtype (topk takes none), widened for the fill
        return _resolve_fill_and_dtype(fill_name, fill_value, values_dtype, is_widened=True, is_requested=is_requested)
    if name in _REF_ONE_PER_ITEM:
        out_dtype = dtype or item_dtype
        if fill_value is DEFAULT_FILL_VALUE and name == "sort":
            # a skipped row of a sort holds an empty string or zero (a date: ``_temporal_fill_ref``)
            return ("" if out_dtype.kind in "US" else 0), out_dtype
        return _resolve_fill_and_dtype(
            fill_name, fill_value, out_dtype, is_widened=dtype is None, is_requested=is_requested
        )
    out_dtype = np.dtype(dtype) if dtype is not None else _resolve_result_dtype(call, values_dtype)
    return _resolve_fill_and_dtype(
        fill_name,
        fill_value,
        out_dtype,
        is_widened=dtype is None and name not in _REF_POSITIONS_AND_COUNTS,
        is_requested=is_requested,
    )


def _refuse_one_per_item_out_of_a_matrix(name: str | None, n_items: int, out_shape: tuple[int, ...]) -> None:
    """Refuse an answer per item laid into a multi-dimensional size with more or fewer cells than items."""
    n_cells = int(np.prod(out_shape))
    if name in _REF_ONE_PER_ITEM and len(out_shape) > 1 and n_items != n_cells:
        raise ValueError(ONE_PER_ITEM_NO_PLACE.format(func=name, n_values=n_items, n_cells=n_cells, size=out_shape))


def _resolve_dtype_before_the_loop(
    name: str, call: Callable[..., Any] | None, a: np.ndarray, dtype: npt.DTypeLike | None
) -> np.dtype:
    """The dtype of the answer as far as the loop has not decided it yet: the one asked for, a reference for
    the collecting function and for a callable of the caller (its answers decide its dtype, which is
    measured again once they have), the one of the values for a topk and dates, and the one numpy answers
    otherwise."""
    if dtype is not None:
        return np.dtype(dtype)
    if name == "array" or call is None or name not in _REF_FUNCS:
        return np.dtype(object)
    if name == "topk" or a.dtype.kind in TEMPORAL_KINDS:
        return a.dtype
    return _resolve_result_dtype(call, a.dtype)


# functions answering a flag, or a position/count: no fill widens their answer. Listed here, not read
# from functions.py, so a disagreement shows in the sweep.
_REF_FLAGS = frozenset({"all", "any", "nanall", "nanany", "allnan", "anynan"})
_REF_POSITIONS_AND_COUNTS = frozenset(
    variant for name in ("argmax", "argmin", "len", "nunique") for variant in (name, "nan" + name)
)


def _refuse_a_temporal_fill_of_a_position(name: str | None, fill_value: Any) -> None:
    """Refuse a date or a duration as the fill of a position or a count, whatever the values."""
    refusal = position_or_count_refusal(name)
    fill_kind = temporal_kind(fill_value)
    if refusal is not None and fill_kind is not None:
        result_kind = "position" if refusal == FILL_NOT_POSITION else "count"
        what = "date" if fill_kind == "M" else "duration"
        raise TypeError(
            FILL_TEMPORAL_NOT_POSITION_OR_COUNT.format(func=name, result=result_kind, fill=fill_value, what=what)
        )


# what numpy refuses of dates and of durations, nan forms included
_REF_REFUSED_OF_DATES = frozenset(
    {"sum", "prod", "cumsum", "cumprod", "median", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"}
)
_REF_REFUSED_OF_DURATIONS = frozenset({"prod", "cumprod", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"})
# functions answering a date of dates, a duration of durations, in their unit; sort, topk and mode have no nan form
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
    """Refuse a function numpy computes nothing of for dates, or for durations."""
    base = name.removeprefix("nan")
    is_date = values_dtype.kind == "M"
    if base in (_REF_REFUSED_OF_DATES if is_date else _REF_REFUSED_OF_DURATIONS):
        kind = "datetime64" if is_date else "timedelta64"
        raise TypeError(TEMPORAL_FUNCTION_REFUSED.format(func=name, dtype=values_dtype.name, base=base, kind=kind))


def _is_missing_fill(fill_value: Any) -> bool:
    """Whether the fill asks for the missing answer: the default of the function, or a nan."""
    return fill_value is DEFAULT_FILL_VALUE or (
        isinstance(fill_value, (float, np.floating)) and fill_value != fill_value
    )


# the gregorian calendar repeats after 400 years of 146097 days
_REF_DAYS_OF_400_YEARS = 146097
# the seconds of the units of numpy; a duration of a year is the mean year of the calendar, of a month a
# twelfth of it
_REF_SECONDS_OF_UNIT: dict[str, Fraction] = {
    "Y": Fraction(_REF_DAYS_OF_400_YEARS * 86400, 400),
    "M": Fraction(_REF_DAYS_OF_400_YEARS * 86400, 400 * 12),
    "W": Fraction(7 * 86400),
    "D": Fraction(86400),
    "h": Fraction(3600),
    "m": Fraction(60),
    "s": Fraction(1),
    **{prefix + "s": Fraction(1, 1000**power) for power, prefix in enumerate("munpfa", start=1)},
}


def _seconds_of_tick_ref(tick: int, dtype: np.dtype) -> Fraction:
    """The seconds a tick of a date or duration dtype stands for, since the epoch for a date.

    A date in years or months starts on the first day of its year or month, counted in whole calendars of
    400 years and the days of the rest.
    """
    unit, count = np.datetime_data(dtype)
    ticks = tick * count
    if dtype.kind == "M" and unit in ("Y", "M"):
        cycles, month = divmod(ticks * 12 if unit == "Y" else ticks, 400 * 12)
        first_day = datetime.date(1970 + month // 12, month % 12 + 1, 1)
        days = cycles * _REF_DAYS_OF_400_YEARS + (first_day - datetime.date(1970, 1, 1)).days
        return Fraction(days * 86400)
    return ticks * _REF_SECONDS_OF_UNIT[unit]


def _tick_of_fill_ref(fill_value: Any, values_dtype: np.dtype, subject: str) -> int:
    """The tick of the values' unit a date or duration of another unit stands for (``subject`` names the values
    or the results of a callable in a refusal).

    The fill lies from the start of the first tick on up to the start of the one past the last, else it is
    beyond int64. The tick it lies in is the last one that starts no later than the fill, sought by halving
    the ticks; the fill is held only where that tick starts at the fill.
    """
    fill = np.asarray(fill_value)
    seconds = _seconds_of_tick_ref(int(fill.view(np.int64)), fill.dtype)
    first, past_last = -(2**63) + 1, 2**63
    if not _seconds_of_tick_ref(first, values_dtype) <= seconds < _seconds_of_tick_ref(past_last, values_dtype):
        raise tick_range_refusal(fill_value)
    while past_last - first > 1:
        middle = (first + past_last) // 2
        if _seconds_of_tick_ref(middle, values_dtype) <= seconds:
            first = middle
        else:
            past_last = middle
    if _seconds_of_tick_ref(first, values_dtype) != seconds:
        raise fill_unit_refusal(fill_value, values_dtype, subject)
    return first


def _temporal_fill_ref(name: str, fill_value: Any, values_dtype: np.dtype, subject: str) -> np.generic:
    """The fill as a scalar of the values' unit (``subject``: of the results of a callable).

    A date or duration is read in that unit, an integer is a tick; the missing fill is NaT (or the unit's
    zero for sums and running extremes).
    """
    if _is_missing_fill(fill_value):
        default = default_fill_value(cast("FuncName", name), np.dtype(np.float64))
        is_nat = name == "sort" or default != default
        held = np.array("NaT" if is_nat else 0).astype(values_dtype)
    elif temporal_kind(fill_value) is not None:
        # a NaT of any unit and a duration of the generic unit are taken as they are, and so is any fill
        # among values of the generic unit, which reads its ticks as ticks of the values; another unit
        # is read in the values' unit where it holds it exactly, else refused
        fill = np.asarray(fill_value)
        if (
            fill.dtype == values_dtype
            or np.datetime_data(fill.dtype)[0] == "generic"
            or fill_value != fill_value
            or np.datetime_data(values_dtype)[0] == "generic"
        ):
            held = fill.view(np.int64).view(values_dtype)
        else:
            held = np.array(_tick_of_fill_ref(fill_value, values_dtype, subject), dtype=np.int64).view(values_dtype)
    elif isinstance(fill_value, (bool, np.bool_, int, np.integer)):
        resolve_result_fill_number(fill_value, np.int64, requested=True)
        held = np.array(int(fill_value), dtype=np.int64).view(values_dtype)
    else:
        raise temporal_fill_refusal(fill_value, values_dtype)
    return cast("np.generic", held[()])


def _refuse_a_fill_or_dtype(
    func: str | Callable[..., Any],
    name: str | None,
    fill_value: Any,
    dtype: npt.DTypeLike | None,
    values_dtype: np.dtype | None,
) -> None:
    """Check fill and dtype before labels and values are looked at; the refusals are those of ``validation``."""
    check_requested_byte_order(dtype)
    if fill_value is None:
        check_filling_with_none(name or "")
    if values_dtype is not None and name in _REF_FUNCS:
        # (a callable of the caller decides the kind of its results, and of its fill, once it has run)
        check_fill_kind(fill_value, values_dtype)
    _refuse_a_temporal_fill_of_a_position(name, fill_value)
    check_position_or_count_fill(name, fill_value)
    if name in _REF_FLAGS:
        check_fill_is_one_value(name, fill_value, bool)
    check_requested_dtype(name, dtype, values_dtype)
    if name in _REF_FUNCS and values_dtype is not None:
        # a real dtype would drop the imaginary part of a complex result
        check_complex_dtype(values_dtype, dtype, name)
    # the dtype asked for holds the fill; a flag holds a flag whatever was asked for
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
    """The dtype the group values are computed in when the answer is wider than numpy's own, or complex
    where numpy's own is real.

    A wider requested dtype or the widening for a fill. None where the values are used as they are.
    """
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
        computing = np.dtype(dtype)
    elif fill_value is DEFAULT_FILL_VALUE:
        return None
    else:
        computing = _resolve_dtype_for_fill(own, fill_value)
    if computing.kind == "c" and own.kind != "c" and values_dtype.kind != "c" and name not in _REF_SEEDED_BY_FILL:
        # real values asked for in a complex dtype: computed as real values in the float dtype of the parts
        # that holds the answer, and cast, so that the imaginary part of a nan or an infinity is 0
        computing = np.promote_types(own, np.finfo(computing).dtype)
    elif computing.kind == "c" and own.kind != "c":
        # a real answer asked for in a complex dtype otherwise: computed in the complex dtype whose parts hold
        # it (float64 values with complex64 asked for: in complex128) and rounded once; the nan running
        # extremes of real values start from the fill, which may be a complex number
        computing = np.promote_types(own, computing)
    elif computing.kind == "f" and own.kind in "iu":
        # an integer answer asked for in a float dtype that does not hold it: computed in the float dtype that
        # does (int64 in float32: in float64) and rounded into the one asked for, twice beyond 2**53, as numpy
        # rounds it
        computing = np.promote_types(own, computing)
    if computing == own or computing.kind not in "iufc":
        return None
    if np.can_cast(own, computing):
        if name in ("sumofsquares", "nansumofsquares") and values_dtype.kind == "c":
            # Widen the components, not just the real part of each value.
            return np.result_type(values_dtype, computing)
        return computing
    return None


def _refuse_integer_result_out_of_range(
    name: str, results: dict[int, Any], positions: dict[int, Any], dtype: npt.DTypeLike | None
) -> None:
    """Refuse an integer answer the requested integer dtype cannot hold."""
    if dtype is None or np.dtype(dtype).kind not in "iu" or name == "array":
        return
    if name in _REF_ONE_PER_ITEM:
        rows = sorted(
            (int(row), value) for group, values in results.items() for row, value in zip(positions[group], values)
        )
        arrays = [np.asarray(value) for _, value in rows]
    else:
        arrays = [np.asarray(value) for value in results.values()]
    check_integers_fit_dtype((array for array in arrays if array.dtype.kind in "biu"), dtype)


class _Labels(NamedTuple):
    """The labels of a call, checked against its size and its values."""

    in_group: npt.NDArray[np.bool_]  # the rows of a label that is not negative in any dimension
    rows: npt.NDArray[np.intp]  # their positions
    labels: npt.NDArray[np.integer]  # their group, numbered in ``order``
    out_shape: tuple[int, ...]
    n_groups: int


def _resolve_labels(
    group_idx: npt.NDArray[np.integer],
    n_values: int | None,
    size: int | tuple[int, ...] | None,
    skip_negative_idx: bool,
    order: RavelOrder,
) -> _Labels:
    """The groups of the rows and the shape of the answer; labels that name no group of the size are refused,
    and so are labels of another length than the ``n_values`` values they label (None: not counted)."""
    if group_idx.ndim > 2:
        # labels as deep as these name no group; the refusal text is the package's
        raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
    if group_idx.ndim == 2 and not group_idx.shape[0]:
        # labels of no row name no dimension of the answer
        raise ValueError(GROUP_IDX_WITHOUT_ROWS)
    # a negative label is refused before the size is checked
    in_group = cast("npt.NDArray[np.bool_]", (group_idx >= 0).all(axis=0) if group_idx.ndim > 1 else group_idx >= 0)
    if not skip_negative_idx and not in_group.all():
        raise ValueError(NEGATIVE_INDICES)
    rows = np.flatnonzero(in_group)
    if group_idx.ndim <= 1 and size is not None and not isinstance(size, (int, np.integer)):
        # labels of one dimension name groups of one dimension: the size is
        # the number of them, and no sequence of sizes
        raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
    if group_idx.ndim > 1 and size is None:
        # without a size every row of labels asks for a dimension of its largest label plus one, of length 0
        # where it has no label in a group
        size = tuple(int(row.max()) + 1 if row.size else 0 for row in group_idx[:, rows])

    out_shape: tuple[int, ...]
    if size is None:
        n_groups = int(group_idx[rows].max()) + 1 if rows.size else 0
        out_shape = (n_groups,)
    elif isinstance(size, (int, np.integer)):
        n_groups = int(size)
        out_shape = (n_groups,)
    else:
        out_shape = tuple(int(dim) for dim in size)
        n_groups = math.prod(out_shape)
    if group_idx.ndim <= 1 and rows.size and int(group_idx[rows].max()) >= n_groups:
        raise ValueError(TOO_LARGE_FOR_SIZE.format(size=n_groups))
    if group_idx.ndim > 1:
        # a row of labels names the groups of its own dimension of the size, and no more
        for dim, (row, length) in enumerate(zip(group_idx[:, rows], out_shape)):
            if row.size and int(row.max()) >= length:
                raise ValueError(TOO_LARGE_FOR_DIMENSION.format(size=length, dim=dim))
        _refuse_cells_int64_does_not_number(n_groups)
    if n_values is not None and n_values != group_idx.shape[-1]:
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)
    labels = (
        group_idx[rows] if group_idx.ndim <= 1 else np.ravel_multi_index(group_idx[:, rows], out_shape, order=order)
    )
    return _Labels(in_group, rows, labels, out_shape, n_groups)


def _as_labels(group_idx: Any) -> npt.NDArray[np.integer]:
    """The labels as an array; an empty list names no label, so it holds integers, not numpy's floats."""
    if not isinstance(group_idx, np.ndarray) and len(group_idx) == 0:
        return np.empty(0, dtype=np.intp)
    return cast("npt.NDArray[np.integer]", np.asarray(group_idx))


class _CheckedCall(NamedTuple):
    """A call as the checks before its loop leave it: the values and the groups the loop computes, and how."""

    values: np.ndarray  # an object column read as strings; along an axis, with the axis moved last
    name: str  # of the function ``func`` stands for; empty for a callable of the caller
    call: Callable[..., Any]  # the one-group function
    labels: _Labels
    k: int  # of a topk
    fill_value: Any  # a date or a duration read in the unit of the values
    dtype: np.dtype | None  # none for dates and durations computed in their own dtype
    computing: np.dtype | None  # the dtype the values of a group are computed in, where not their own
    result_fill: Any  # of a group without a result
    result_dtype: npt.DTypeLike | None  # none for a callable of the caller: its results decide it


def _check_call_before_the_loop(
    group_idx: Any,
    a: Any,
    func: str | Callable[..., Any],
    axis: int | None,
    size: int | tuple[int, ...] | None,
    fill_value: Any,
    dtype: np.dtype | None,
    skip_negative_idx: bool,
    order: RavelOrder,
    kwargs: dict[str, Any],
) -> _CheckedCall:
    """What a call refuses before a group is computed, in the order of the package: the fill, the dtype asked
    for and the arguments of the function before the input; the size, the labels, the memory of the result, its
    fill (``_resolve_result_fill_and_dtype``) and what the function refuses of all the values after it.

    Along an ``axis`` the call of every slice is checked at once: the labels along the axis, the memory of the
    cells of all the slices, the values of all of them.
    """
    values_dtype = getattr(a, "dtype", None)
    is_python_number = isinstance(a, (int, float, complex))
    fill_value = unwrap_scalar_fill(fill_value)
    group_idx = _as_labels(group_idx)
    a = np.asarray(a)
    if values_dtype is None and not is_python_number and a.dtype.kind != "O":
        # a sequence is the array of it: its fill and the dtype asked for are checked as an array's, before the
        # labels
        values_dtype = a.dtype
    # canonical names only, no aliases; a numpy function or a builtin stands for its name
    name = _resolve_function_name(func)
    if isinstance(func, str) and name not in _REF_FUNCS:
        raise NotImplementedError(REFERENCE_FUNCTION_UNKNOWN.format(func=func))
    # any other callable is the caller's own, called with the values of a group as they are
    is_callers = name not in _REF_FUNCS
    if values_dtype is not None and a.dtype.kind == "O":
        # an object column is taken as a column of strings only, before anything asks for its dtype
        a = _resolve_strings_of_object_column(a)
        values_dtype = a.dtype
    # fill, dtype and arguments before labels and values, as in the package
    _refuse_a_fill_or_dtype(func, name, fill_value, dtype, values_dtype)
    check_function_arguments(func if is_callers else name, kwargs)
    if a.dtype.kind == "O":
        # a list numpy reads as objects has no dtype of its own: it is read with the values, after the fill
        a = _resolve_strings_of_object_column(a)
    # the size before the labels and before what a function asks of the values, as in the package
    check_size_is_integer(size)
    if a.dtype.kind == "S" and isinstance(func, str):
        raise TypeError(BYTES_NOT_TAKEN)
    if a.dtype.kind == "U":
        check_string_function(func)
    # the default of k is written here: the reference must not import the defaults it measures
    k = resolve_topk_count(kwargs.get("k", 5)) if name == "topk" else 0
    slice_shape: tuple[int, ...] = ()
    if axis is not None:
        # the slices across the axis, each labelled along it
        a = np.moveaxis(a, axis % a.ndim, -1)
        slice_shape = a.shape[:-1]
    labels = _resolve_labels(
        group_idx, a.shape[-1] if a.ndim == 1 or axis is not None else None, size, skip_negative_idx, order
    )
    if values_dtype is None:
        check_requested_dtype(name, dtype, a.dtype)
        if not is_callers:
            check_fill_kind(fill_value, a.dtype)
            check_complex_dtype(a.dtype, dtype, name)

    _refuse_a_topk_out_of_a_matrix(name, len(slice_shape) + len(labels.out_shape) + 1)
    if name in _REF_MOMENTS and a.dtype.kind == "c":
        # a complex value has no skewness and no kurtosis, a column of them none, also of no value
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)

    call = _callers_call(cast("Callable[..., Any]", func)) if is_callers else _REF_FUNCS[name]
    # dates and durations: computed in their own dtype, the fill read in it
    if a.dtype.kind in TEMPORAL_KINDS and not is_callers:
        _refuse_what_numpy_refuses_of_temporal(name, a.dtype)
        if name in _REF_TEMPORAL_VALUES:
            fill_value = _temporal_fill_ref(name, fill_value, a.dtype, VALUES_SUBJECT)
            dtype = None

    _refuse_one_per_item_out_of_a_matrix(name, group_idx.shape[-1], labels.out_shape)
    # the result of all the slices: the groups along the axis in every cell across it
    n_cells = labels.n_groups * math.prod(slice_shape)
    if name not in _REF_ONE_PER_ITEM:
        # an answer per item has no cell per group
        out_dtype = _resolve_dtype_before_the_loop(name, None if is_callers else call, a, dtype)
        check_result_fits_memory(n_cells, out_dtype.itemsize * (k if name == "topk" else 1))
    elif slice_shape:
        # an answer per item along an axis: its cells across the axis are numbered in int64 all the same
        _refuse_cells_int64_does_not_number(n_cells)
    computing = None if is_callers else _resolve_computing_dtype(name, call, a.dtype, dtype, fill_value)
    # the fill of the result before a value is looked at; every group of a result per item answers in one dtype,
    # the one of a group of one value, and no group the values' own
    item_dtype = a.dtype
    if name in _REF_ONE_PER_ITEM and labels.rows.size:
        one_value = np.zeros(1, dtype=a.dtype)
        item_dtype = np.asarray(
            _compute_group(name, call, computing, fill_value, one_value, np.zeros(1, dtype=np.intp), kwargs)
        ).dtype
    result_fill, result_dtype = _resolve_result_fill_and_dtype(name, call, fill_value, dtype, a.dtype, item_dtype)
    _refuse_inexact_moments_of_integers(name, a, labels.rows)
    return _CheckedCall(a, name, call, labels, k, fill_value, dtype, computing, result_fill, result_dtype)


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

    ``func`` is a name or a callable (a numpy function or a builtin stands for the name it carries; any other
    callable is the caller's own, called with the values of a group, ``_resolve_callers_dtype``). Labels may
    have one or two dimensions (cells numbered in ``order``). A negative label is refused; with
    ``skip_negative_idx=True`` its row is in no group, sets no size, and keeps its input position; an answer per
    row fills it. An absent group takes ``fill_value`` or the function default. Anything the loop cannot
    express raises.
    Example: size (2, 3), cell (0, 1) is group 1 in C order and group 2 in F order.
    """
    (
        a,
        name,
        call,
        (in_group, rows, labels, out_shape, n_groups),
        k,
        fill_value,
        dtype,
        computing,
        fill,
        out_dtype,
    ) = _check_call_before_the_loop(group_idx, a, func, None, size, fill_value, dtype, skip_negative_idx, order, kwargs)
    is_callers = name not in _REF_FUNCS

    # the groups that have a row, each with its rows in input order (the arg reductions answer an input
    # position); a label far beyond the rows of the call names no group in between
    by_group = np.argsort(labels, kind="stable")
    groups, starts = np.unique(labels[by_group], return_index=True)
    positions = {}
    results = {}
    for group, pos in zip(groups.tolist(), np.split(rows[by_group], starts[1:])):
        value = _compute_group(name, call, computing, fill_value, a[pos], pos, kwargs)
        if value is None:
            # no answer: the group takes the fill
            continue
        positions[group] = pos
        results[group] = value
    if is_callers and dtype is not None:
        # the kind of the answers before their range
        _check_callers_dtype(func, list(results.values()), dtype, a.dtype)
    _refuse_integer_result_out_of_range(name, results, positions, dtype)

    if name == "array":
        # a sequence per group, built element by element; the default fill is an empty array of the values' dtype
        flat = np.empty(n_groups, dtype=object)
        for group in range(n_groups):
            flat[group] = np.empty(0, dtype=a.dtype) if fill_value is DEFAULT_FILL_VALUE else fill_value
        for group, value in results.items():
            flat[group] = value
        return flat.reshape(out_shape, order=order)

    if name == "topk":
        # a row of k values per group
        top_values = np.full((n_groups, k), fill, dtype=out_dtype)
        for group, value in results.items():
            top_values[group, : len(value)] = value
        return top_values

    if name in _REF_ONE_PER_ITEM:
        # one slot per input item; skipped rows take the fill
        per_item = np.empty(a.shape, dtype=out_dtype)
        if rows.size < a.size:
            per_item[~in_group] = fill
        for group, values in results.items():
            per_item[positions[group]] = values
        if len(out_shape) > 1:
            # the rows laid into the cells of the size, as many as there are rows
            return per_item.reshape(out_shape, order=order)
        return per_item

    if is_callers:
        # a callable of the caller is filled as a function whose default is a nan, once its results tell the
        # dtype and the kind of its fill
        results_dtype = (
            np.dtype(dtype) if dtype is not None else _resolve_callers_dtype(func, list(results.values()), a.dtype)
        )
        check_fill_kind(fill_value, results_dtype, CALLABLE_RESULTS_SUBJECT)
        if results_dtype.kind in TEMPORAL_KINDS:
            # dates or durations: filled as first of them, in their dtype
            fill = _temporal_fill_ref("first", fill_value, results_dtype, CALLABLE_RESULTS_SUBJECT)
        else:
            fill, results_dtype = _resolve_fill_and_dtype(
                cast("FuncName", func),
                fill_value,
                results_dtype,
                is_widened=dtype is None,
                is_requested=dtype is not None,
            )
        # in the dtype its results decided
        check_result_fits_memory(n_groups, results_dtype.itemsize)
        out_dtype = results_dtype
    ret = np.full(n_groups, fill, dtype=out_dtype)
    # an answer beyond a narrower float is its infinity
    with np.errstate(over="ignore"):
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
    fill_value: Any = DEFAULT_FILL_VALUE,
    dtype: np.dtype | None = None,
    skip_negative_idx: bool = False,
    order: RavelOrder = "C",
    **kwargs: Any,
) -> npt.NDArray[np.number]:
    """``aggregate`` along ``axis``, one slice at a time, once the call of all of them is checked.

    The axis dimension holds the groups; per-item functions keep it; topk needs a 1-d input.
    """
    labels = _as_labels(group_idx).ravel()
    checked = _check_call_before_the_loop(
        labels, a, func, axis, size, fill_value, dtype, skip_negative_idx, order, kwargs
    )
    moved, n_groups = checked.values, checked.labels.n_groups
    slice_kwargs = {"fill_value": fill_value, "dtype": dtype, "skip_negative_idx": skip_negative_idx, **kwargs}
    results = [
        aggregate_ref(labels, moved[index], func=func, size=n_groups, **slice_kwargs)
        for index in np.ndindex(*moved.shape[:-1])
    ]
    # an empty dimension beside the axis leaves no slice: one of zeros tells the shape and dtype of an answer
    first = (
        results[0]
        if results
        else aggregate_ref(
            labels, np.zeros(moved.shape[-1], dtype=moved.dtype), func=func, size=n_groups, **slice_kwargs
        )
    )
    ret = np.empty(moved.shape[:-1] + first.shape, dtype=first.dtype)
    for index, values in zip(np.ndindex(*moved.shape[:-1]), results):
        ret[index] = values
    if moved.ndim == 1:
        return ret
    return np.moveaxis(ret, -1, axis)


def _is_missing(value: Any) -> bool:
    """Whether the value is the nan (either part of a complex value) or the NaT of its dtype."""
    if isinstance(value, (np.floating, np.complexfloating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _same_value(one: Any, other: Any) -> bool:
    """Whether the labelling takes the two values for one.

    All missing values of a dtype are one value. An object equals what python calls equal to it; an answer
    that is neither yes nor no (``pandas.NA``) is not equal.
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
    """``to_labels`` as a quadratic loop: every value is compared with the first value of every label so far.

    Shares no hash or sort with the implementations; for small columns only. ``sort`` numbers the labels in the
    order of their sorted values.  Values of a non-native byte order are taken in the native one, their uniques
    with them.
    """
    arr = np.asarray(values)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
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
