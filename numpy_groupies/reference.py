"""``aggregate`` as a plain group loop: the reference the implementations are tested and benchmarked against.

One numpy call per group; no bincount, no ufunc trick, no compiled kernel. Dtypes come from the numpy
function of the same name, not from the package's widening policy, so the loop stays independent of
the code it measures; the floats of the functions that add up (``numpy_groupies.functions.ADDING_FUNCTIONS``)
are widened before that call. The rules of a call are the package's own, so a refused call is refused in the same words:
the fill, the dtype asked for and the arguments are checked by the entry step of the implementations
(``numpy_groupies.entry``), the other checks and the refusal texts come from ``numpy_groupies.validation``, the
default fills from ``numpy_groupies.fills``, and the fill of dates and durations and what numpy refuses of them
from ``numpy_groupies.temporal``.

It is not an implementation of ``aggregate`` and is never picked by it. It lives in the package because the benchmarks
use it (the ``grouploop`` column).
"""

import builtins
import math
import operator
from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.entry import resolve_call_arguments
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_result_fill_value,
    default_fill_value,
    unwrap_scalar_fill,
)
from numpy_groupies.functions import ADDING_FUNCTIONS
from numpy_groupies.inputs import check_not_masked, resolve_value_column
from numpy_groupies.registry import FuncName
from numpy_groupies.temporal import (
    TEMPORAL_NAT_FILL,
    TEMPORAL_VALUE_FUNCS,
    check_temporal_function,
    resolve_temporal_fill,
)
from numpy_groupies.typing import RavelOrder
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    CALLABLE_RESULTS_SUBJECT,
    EXACT_FLOAT64_INTEGER_LIMIT,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    MOMENTS_NOT_FOR_COMPLEX,
    NEGATIVE_INDICES,
    ONE_PER_ITEM_NO_PLACE,
    OUTPUT_SIZE_NOT_SCALAR,
    REFERENCE_FUNCTION_UNKNOWN,
    RESULT_BEYOND_MEMORY,
    TEMPORAL_KINDS,
    TOO_LARGE_FOR_SIZE,
    OutOfRangeError,
    check_callable_results_are_strings,
    check_callable_results_are_temporal,
    check_complex_dtype,
    check_fill_held,
    check_group_idx_rows,
    check_integer_variance_span_overflow,
    check_integers_fit_dtype,
    check_labels_fit_dimensions,
    check_requested_dtype,
    check_requested_dtype_of_callable_results,
    check_result_fits_memory,
    check_size_is_integer,
    check_string_function,
    check_topk_input,
    resolve_dtype_result,
    resolve_fill_result,
    resolve_untaken_fill,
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
    weighted sum, which keeps an infinity. The middle of two python integers is their exact sum halved, rounded
    once. The rule of ``interpolation.interpolate``, stated here in the reference's own words, not imported.
    Example: the middle of ``3`` and ``2**54 + 1`` is ``2.0**53 + 2``.
    """
    if gamma == 0.5 and isinstance(low, int) and isinstance(high, int):
        return (low + high) / 2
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
    """Median of a group: the quantile at 0.5, whose middle of two values neither overflows nor rounds integers
    twice, where np.median sums them in float64 and divides two complex values as a complex number."""
    return _quantile_ref(values, 0.5)


def _find_quantile_neighbours(n_values: int, q: float, method: str) -> tuple[int, int, float]:
    """The ranks of the two ordered values around the rank ``q * (n_values - 1)``, by numpy's ``method``, and the
    fraction of the way from the one to the other: one rank twice where the method picks a value (``nearest``,
    ``lower``, ``higher``, or a rank on a value), and half the way for ``midpoint``.
    Example: of 5 values, the quantile at 0.3 is 0.2 of the way from the rank 1 to the rank 2 (``linear``).
    """
    pos = q * (n_values - 1)
    lower = int(np.floor(pos))
    upper = min(int(np.ceil(pos)), n_values - 1)
    if method == "nearest":
        nearest = min(int(np.round(pos)), n_values - 1)
        return nearest, nearest, 0.0
    if method == "lower" or lower == upper:
        return lower, lower, 0.0
    if method == "higher":
        return upper, upper, 0.0
    return lower, upper, 0.5 if method == "midpoint" else pos - lower


def _temporal_quantile_ref(values: npt.NDArray[np.generic], q: float, method: str) -> Any:
    """Quantile of dates or durations: exact interpolation between the neighbours on the ticks, cut towards zero.

    A NaT among the values is the answer. numpy's own quantile of durations differs (numpy/numpy#33692).
    """
    if np.isnat(values).any():
        return np.array("NaT", dtype=values.dtype)[()]
    ticks = sorted(int(tick) for tick in values.view(np.int64))
    lower, upper, gamma = _find_quantile_neighbours(len(ticks), q, method)
    # int() of a fraction cuts it towards zero
    tick = int(ticks[lower] + (ticks[upper] - ticks[lower]) * Fraction(gamma))
    return np.array(tick, dtype=np.int64).view(values.dtype)[()]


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
    lower, upper, gamma = _find_quantile_neighbours(len(ordered), q, method)
    if lower == upper:
        return dtype.type(ordered[lower])
    low, high = ordered[lower], ordered[upper]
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


def _spread_ref(spread: Callable[..., Any]) -> Callable[..., Any]:
    """The variance or the standard deviation of a group (``spread``: ``np.var`` or ``np.std``); None (the fill)
    if the group has no more than ``ddof`` values."""

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], ddof: int = 0) -> Any:
        if len(values) - ddof <= 0:
            return None
        return spread(values, ddof=ddof)

    one_group.__name__ = spread.__name__
    return one_group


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


def _nunique_ref(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> int:
    """The number of distinct values of a group; all missing values (a nan in either part of a complex value, a
    NaT) count as one."""
    missing = _mask_missing(values)
    return len(np.unique(values[~missing])) + bool(missing.any())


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


def _compute_skewness(n: int, s2: np.floating, s3: np.floating) -> np.floating:
    """Skewness of ``n`` values whose deviations from the mean have the sums ``s2`` of their squares and ``s3`` of
    their cubes, with the pandas size correction."""
    skewness: np.floating = n * (n - 1) ** 0.5 / (n - 2) * s3 / s2**1.5
    return skewness


def _compute_kurtosis(n: int, s2: np.floating, s4: np.floating) -> np.floating:
    """Excess kurtosis of ``n`` values whose deviations from the mean have the sums ``s2`` of their squares and
    ``s4`` of their fourth powers, with the pandas size correction."""
    return n * (n + 1) * (n - 1) * s4 / ((n - 2) * (n - 3) * s2**2) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))


def _scaled_power_sums_of_integers(values: npt.NDArray[np.integer], order: int) -> tuple[np.floating, np.floating]:
    """The sums of the squares and of the ``order``-th powers of ``n * x - S`` of integers or flags, ``S`` the sum
    of the ``n`` values: ``n`` times their deviations from the mean, whose scale the moments cancel. Exact in python
    integers, each rounded to a float once."""
    integers = [int(value) for value in values.tolist()]
    n = len(integers)
    total = sum(integers)
    scaled = [n * value - total for value in integers]
    return np.float64(sum(t * t for t in scaled)), np.float64(sum(t**order for t in scaled))


def _moment_ref(order: int, compute: Callable[..., Any]) -> Callable[..., np.floating]:
    """The skewness (``order`` 3) or the excess kurtosis (4) of a group (``compute``: ``_compute_skewness`` or
    ``_compute_kurtosis``): nan below ``order`` values, 0.0 for equal values. Of floats in float64 from the
    deviations of the values; of integers and flags from their exact deviations from the mean
    (``_scaled_power_sums_of_integers``)."""

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> np.floating:
        moment_type = _derive_moment_type(values)
        n = len(values)
        if n < order:
            return moment_type("nan")
        # the arithmetic of a group makes its infinity or its nan, without a warning
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if values.dtype.kind in "iub":
                s2, s_order = _scaled_power_sums_of_integers(cast("npt.NDArray[np.integer]", values), order)
            else:
                devs = _deviations(values)
                s2, s_order = (devs**2).sum(), (devs**order).sum()
            if s2 == 0:
                return moment_type(0.0)
            return moment_type(compute(n, s2, s_order))

    return one_group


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


def _read_fill_in(dtype: npt.DTypeLike, fill: Any) -> Any:
    """The fill as a number of ``dtype``, in any spelling: a complex fill with no imaginary part is real where
    ``dtype`` is."""
    if isinstance(fill, (complex, np.complexfloating)) and fill.imag == 0 and np.dtype(dtype).kind in "biuf":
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
    # the kind of the fill before the dtype widens for it
    check_fill_held(fill_value, resolve_dtype_result(out_dtype))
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

    def one_group(values: np.ndarray, pos: npt.NDArray[np.integer]) -> Any:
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
        check_callable_results_are_strings(func, results)
    # (dates or durations of one dtype: numpy gives the results theirs)
    check_callable_results_are_temporal(func, results)
    if results_dtype is not None and results_dtype.kind in "biufcU" + TEMPORAL_KINDS:
        return results_dtype
    return values_dtype if values_dtype.kind in "fc" else np.dtype(np.float64)


def _run_skipping_nans(
    values: npt.NDArray[np.number], out_dtype: np.dtype, start: Any, step: Callable[[Any, Any], Any]
) -> npt.NDArray[np.number]:
    """The running ``step`` of a group in ``out_dtype``: a place holds the step of the running value and its own
    value, the first value itself; a nan (in either part of a complex value) is skipped and holds the running
    value, a place before the first value ``start``."""
    out = np.empty(values.size, dtype=out_dtype)
    running = out.dtype.type(start)
    seen = False
    for index, value in enumerate(values):
        if value == value:  # no nan
            running = step(running, value) if seen else value
            seen = True
        out[index] = running
    return out


def _nan_cum_extreme(kind: str) -> Callable[..., Any]:
    """Running extreme of a group; nans are skipped and places before the first value hold the fill."""
    # a tie takes the later value, as numpy's plain running extreme does
    is_kept = operator.ge if kind == "max" else operator.le

    def one_group(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer], fill_value: Any = 0) -> Any:
        return _run_skipping_nans(
            values,
            _resolve_dtype_for_fill(values.dtype, fill_value),
            fill_value,
            lambda running, value: value if is_kept(value, running) else running,
        )

    one_group.__name__ = f"nancum{kind}"
    return one_group


def _nan_cumprod(values: npt.NDArray[np.number], pos: npt.NDArray[np.integer]) -> Any:
    """Running product of a group; nans are skipped, places before the first value hold 1."""
    return _run_skipping_nans(values, np.cumprod(values[:1]).dtype, 1, operator.mul)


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
    usable = values[~_mask_missing(values)]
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
    "std": _spread_ref(np.std),
    "var": _spread_ref(np.var),
    "trapezoid": _trapezoid_of,
    "sumofsquares": _sum_of_squares,
    "len": _len_ref,
    "nunique": _nunique_ref,
    "skew": _moment_ref(3, _compute_skewness),
    "kurt": _moment_ref(4, _compute_kurtosis),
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


def _refuse_cells_int64_does_not_number(n_cells: int) -> None:
    """Refuse more cells than int64 numbers: the groups of every cell are numbered in it, also where the
    answer has one value per item, and that many cells are beyond the memory of any machine."""
    if n_cells > np.iinfo(np.int64).max:
        raise OutOfRangeError(RESULT_BEYOND_MEMORY)


# the skewness and the kurtosis: refused for complex values; of integers computed from their exact deviations,
# whatever dtype is asked for
_REF_MOMENTS = frozenset({"skew", "kurt", "nanskew", "nankurt"})
# the spreads computed from the deviations of integers from the first value of their group
_REF_VARIANCES = frozenset({"var", "std", "nanvar", "nanstd"})


def _refuse_inexact_spreads_of_integers(name: str, values: np.ndarray, rows: npt.NDArray[np.intp]) -> None:
    """Refuse the variance and the standard deviation of integers whose deviations from the first value of a group
    int64 would not hold: where their largest and smallest value lie further apart
    (``check_integer_variance_span_overflow``). The values are those of the whole call in the ``rows`` that are in
    a group (along the last axis), of every slice along an axis - not those of one group, and no skipped row.
    """
    if name not in _REF_VARIANCES or values.dtype.kind not in "iu":
        return
    # (no value, also with rows in a group beside an empty dimension along an axis: nothing to refuse)
    counted = values[..., rows]
    if not counted.size:
        return
    check_integer_variance_span_overflow(int(counted.min()), int(counted.max()))


def _prepare_group_values(values: np.ndarray, name: str, computing: np.dtype | None) -> np.ndarray:
    """The values of one group as the loop computes them: in ``computing`` where there is one, narrow integers
    widened to int64/uint64, as numpy accumulates them; the integers of a spread beyond float64 centred before
    they become numbers of another dtype, and those of a moment as they are. The narrower floats of a sum
    are widened to float64 (complex64 to complex128), so that its result is rounded once: numpy adds them in
    their own dtype.
    Example: the sum of ``[0.1, 0.2, 0.4]`` in float32 is ``0.7``, where ``np.sum`` gives ``0.70000005``."""
    if name in _REF_MOMENTS and values.dtype.kind in "iub":
        return values
    if name in _REF_VARIANCES:
        values = _centre_integers_beyond_floats(values)
    if computing is not None:
        values = values.astype(computing)
    if name in ADDING_FUNCTIONS and values.dtype.kind in "fc":
        return values.astype(np.result_type(values.dtype, np.float64))
    if computing is None and values.dtype.kind in "iu" and values.dtype.itemsize < 8:
        return values.astype(np.int64 if values.dtype.kind == "i" else np.uint64)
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
    item.
    """
    fill_name = cast("FuncName", name)
    is_requested = dtype is not None
    if name == "array":
        # a sequence per group, which takes no fill: a group of no row is an empty array of the values' dtype
        return DEFAULT_FILL_VALUE, dtype
    if name == "topk":
        # a row of k values per group, in the values' dtype (topk takes none), widened for the fill
        return _resolve_fill_and_dtype(fill_name, fill_value, values_dtype, is_widened=True, is_requested=is_requested)
    if name == "sort":
        # the sort takes no fill, a skipped row keeps its own value, and no dtype: the one of the values
        return DEFAULT_FILL_VALUE, values_dtype
    if name in _REF_ONE_PER_ITEM:
        out_dtype = dtype or item_dtype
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
    if name == "array" or call is None:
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
    if dtype is None or np.dtype(dtype).kind not in "iu":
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
    check_group_idx_rows(group_idx.shape)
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
        check_labels_fit_dimensions(group_idx[:, rows], out_shape)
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
    is_callers: bool  # ``func`` is a callable of the caller: no function of the loop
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
    fill_value = unwrap_scalar_fill(fill_value)
    given = (group_idx, a)
    group_idx = _as_labels(group_idx)
    if axis is not None:
        group_idx = group_idx.ravel()
    a = np.asanyarray(a)
    if values_dtype is None and a.dtype.kind != "O":
        # a sequence or a python number is the array of it: its fill and the dtype asked for are checked as an
        # array's, before the labels
        values_dtype = a.dtype
    # canonical names only, no aliases; a numpy function or a builtin stands for its name
    name = _resolve_function_name(func)
    if isinstance(func, str) and name not in _REF_FUNCS:
        raise NotImplementedError(REFERENCE_FUNCTION_UNKNOWN.format(func=func))
    # any other callable is the caller's own, called with the values of a group as they are
    is_callers = name not in _REF_FUNCS
    if values_dtype is not None and a.dtype.kind == "O":
        # an object column is taken as a column of strings only, before anything asks for its dtype
        a = resolve_value_column(a)
        values_dtype = a.dtype
    # fill, dtype and arguments before labels and values, in the entry step of the implementations; the loop
    # reads the fill as the caller gave it, in the dtype of its result
    _, kwargs = resolve_call_arguments(func if is_callers else name, fill_value, dtype, values_dtype, kwargs)
    check_not_masked(*given)
    # (the sort takes no fill: its placeholder is its default)
    fill_value = resolve_untaken_fill(name, fill_value)
    if a.dtype.kind == "O":
        # a list numpy reads as objects has no dtype of its own: it is read with the values, after the fill
        a = resolve_value_column(a)
    # the size before the labels and before what a function asks of the values, as in the package
    check_size_is_integer(size)
    if a.dtype.kind == "S" and isinstance(func, str):
        raise TypeError(BYTES_NOT_TAKEN)
    if a.dtype.kind == "U":
        check_string_function(func)
    # (the entry resolved the k of a topk, its default as well)
    k = kwargs["k"] if name == "topk" else 0
    slice_shape: tuple[int, ...] = ()
    if axis is not None:
        # the slices across the axis, each labeled along it
        a = np.moveaxis(a, axis % a.ndim, -1)
        slice_shape = a.shape[:-1]
    labels = _resolve_labels(
        group_idx, a.shape[-1] if a.ndim == 1 or axis is not None else None, size, skip_negative_idx, order
    )
    if values_dtype is None:
        check_fill_held(fill_value, resolve_fill_result(func if is_callers else name, dtype, a.dtype))
        check_requested_dtype(name, dtype, a.dtype)
        if not is_callers:
            check_complex_dtype(a.dtype, dtype, name)

    if name == "topk":
        # a row per group: no group of more than one dimension, also not of the slices along an axis
        check_topk_input(len(slice_shape) + len(labels.out_shape))
    if name in _REF_MOMENTS and a.dtype.kind == "c":
        # a complex value has no skewness and no kurtosis, a column of them none, also of no value
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)

    call = _callers_call(cast("Callable[..., Any]", func)) if is_callers else _REF_FUNCS[name]
    # dates and durations: computed in their own dtype, the fill read in it
    if a.dtype.kind in TEMPORAL_KINDS and not is_callers:
        check_temporal_function(name, a.dtype)
        base = name.removeprefix("nan")
        if base in TEMPORAL_VALUE_FUNCS:
            fill_value = resolve_temporal_fill(fill_value, a.dtype, default_is_nat=base in TEMPORAL_NAT_FILL)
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
    # (a callable of the caller has neither yet: its results decide them)
    result_fill, result_dtype = (
        (fill_value, None)
        if is_callers
        else _resolve_result_fill_and_dtype(name, call, fill_value, dtype, a.dtype, item_dtype)
    )
    _refuse_inexact_spreads_of_integers(name, a, labels.rows)
    return _CheckedCall(a, name, is_callers, call, labels, k, fill_value, dtype, computing, result_fill, result_dtype)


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
        is_callers,
        call,
        (in_group, rows, labels, out_shape, n_groups),
        k,
        fill_value,
        dtype,
        computing,
        fill,
        out_dtype,
    ) = _check_call_before_the_loop(group_idx, a, func, None, size, fill_value, dtype, skip_negative_idx, order, kwargs)

    # the groups that have a row, each with its rows in input order (the arg reductions answer an input
    # position); a label far beyond the rows of the call names no group in between
    by_group = np.argsort(labels, kind="stable")
    groups, starts = np.unique(labels[by_group], return_index=True)
    positions = {}
    results = {}
    for group, pos in zip(groups.tolist(), np.split(rows[by_group], starts[1:])):
        value = (
            call(a[pos], pos) if is_callers else _compute_group(name, call, computing, fill_value, a[pos], pos, kwargs)
        )
        if value is None:
            # no answer: the group takes the fill
            continue
        positions[group] = pos
        results[group] = value
    if is_callers and dtype is not None:
        # the kind of the answers before their range
        check_requested_dtype_of_callable_results(func, dtype, list(results.values()), a.dtype)
    _refuse_integer_result_out_of_range(name, results, positions, dtype)

    if name == "array":
        # a sequence per group, built element by element; a group of no row is an empty array of the values' dtype
        flat = np.empty(n_groups, dtype=object)
        for group in range(n_groups):
            flat[group] = np.empty(0, dtype=a.dtype)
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
        # one slot per input item; skipped rows take the fill, those of the sort, which takes none, their own value
        per_item = np.empty(a.shape, dtype=out_dtype)
        if rows.size < a.size:
            per_item[~in_group] = a[~in_group] if name == "sort" else fill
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
        if results_dtype.kind in TEMPORAL_KINDS:
            # dates or durations: filled as first of them, in their dtype
            fill = resolve_temporal_fill(
                fill_value, results_dtype, default_is_nat=True, subject=CALLABLE_RESULTS_SUBJECT
            )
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
    checked = _check_call_before_the_loop(
        group_idx, a, func, axis, size, fill_value, dtype, skip_negative_idx, order, kwargs
    )
    labels = _as_labels(group_idx).ravel()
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
