"""The dtypes: output dtype rules, the widening of integer sums by the number of rows, result fill
values, temporal facts.

The result dtype of a group depends on the input dtype, the function and the requested dtype. A sum or
running sum of flags or of integers narrower than 64 bits widens to the narrowest of the dtype of the
values, int32 and int64 (uint32 and uint64 for unsigned values) that holds the number of rows times the
smallest and times the largest value of the dtype, float64 where no integer dtype holds it (``minimum_dtype``).
"""

import functools
from collections.abc import Callable, Hashable, Mapping
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import DEFAULT_FILL_VALUE, check_result_fill_value, resolve_fill_value
from numpy_groupies.functions import (
    EXTREMES,
    forced_float_types,
    forced_real_float_types,
    hands_out_values,
    has_count_result,
    has_position_result,
)
from numpy_groupies.typing import AFillValue, AResult, AScalar
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    CALLABLE_RESULTS_SUBJECT,
    DTYPE_UNDETERMINED,
    HELD_FILL_KINDS,
    INTEGER_KINDS,
    STRING_DTYPE_NEEDED,
    STRING_DTYPE_TOO_NARROW,
    STRING_KINDS,
    TEMPORAL_KINDS,
    check_complex_dtype,
    check_fill_kind,
    check_integers_fit_dtype,
    check_requested_dtype,
    check_scalar_input,
    check_string_function,
    is_beyond_float_range,
    is_bytes_dtype,
    is_scalar_input,
    is_string_dtype,
    resolve_fill_kind,
    resolve_fill_number,
    resolve_integer_range,
    string_width,
)

# the dtype a sum of integers or flags widens to, one step at a time; the sign stays; no 16-bit steps
_next_int_dtype = {
    "bool": np.int8,
    "uint8": np.uint32,
    "int8": np.int32,
    "uint16": np.uint32,
    "int16": np.int32,
    "uint32": np.uint64,
    "int32": np.int64,
}

_next_float_dtype = {
    "float16": np.float32,
    "float32": np.float64,
    "float64": np.complex64,
    "complex64": np.complex128,
}

TEMPORAL_SCALARS: tuple[type, ...] = (np.datetime64, np.timedelta64)
# the longdouble and its complex number, where the platform has one wider than float64
_WIDE_LONGDOUBLES: tuple[type, ...] = (
    (np.longdouble, np.clongdouble) if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize else ()
)


def has_wide_longdouble(values_dtype: np.dtype | None, dtype: npt.DTypeLike | None) -> bool:
    """Whether the values or the requested dtype are a longdouble wider than float64, real or complex."""
    return (values_dtype is not None and values_dtype.type in _WIDE_LONGDOUBLES) or (
        dtype is not None and np.dtype(dtype).type in _WIDE_LONGDOUBLES
    )


def is_temporal_input(a: Any) -> bool:
    """Whether the input carries datetime64 or timedelta64 values (asked by kind: runs on every call)."""
    kind = getattr(getattr(a, "dtype", None), "kind", None)
    return kind is not None and kind in TEMPORAL_KINDS


def is_temporal_scalar(value: Any) -> bool:
    """Whether the value is a datetime64 or timedelta64 scalar (``np.timedelta64`` subclasses
    ``np.integer``, so ask this before an integer test)."""
    return isinstance(value, TEMPORAL_SCALARS)


def is_tick_number(value: Any) -> bool:
    """Whether the value is a plain bool or integer, no date or duration: a number that names a tick."""
    return isinstance(value, (bool, np.bool_, int, np.integer)) and not is_temporal_scalar(value)


def minimum_dtype(x: AFillValue, dtype: npt.DTypeLike | None = np.bool_) -> np.dtype:
    """The narrowest dtype that holds ``x`` and the value range of ``dtype``."""

    def is_held_by_dtype(x: AFillValue, dtype: np.dtype) -> bool:
        try:
            with np.errstate(invalid="ignore"):
                converted = np.array(x).astype(dtype)
                # a numpy scalar compared to a python integer that does not fit
                # raises (numpy 2); such a value does not fit the dtype either
                value = cast("npt.ArrayLike", x)
                return bool(converted == x) or (np.ndim(value) == 0 and bool(np.isnan(value)))
        except (ValueError, OverflowError):
            return False

    def type_loop(
        x: AFillValue, dtype: np.dtype, dtype_dict: Mapping[str, type], default: type | None = None
    ) -> np.dtype:
        while True:
            try:
                dtype = np.dtype(dtype_dict[dtype.name])
                if is_held_by_dtype(x, dtype):
                    return np.dtype(dtype)
            except KeyError:
                if default is not None:
                    return np.dtype(default)
                raise ValueError(DTYPE_UNDETERMINED.format(value=x))

    dtype = np.dtype(dtype)
    if is_held_by_dtype(x, dtype):
        return dtype

    if np.issubdtype(dtype, np.inexact):
        return type_loop(x, dtype, _next_float_dtype)
    # the value fits no integer type - float64, and
    # never float32 (24-bit mantissa is too coarse); numpy itself wraps here
    return type_loop(x, dtype, _next_int_dtype, default=np.float64)


def scalar_dtype(a: Any) -> np.dtype:
    """The dtype of the input data: of an array or a numpy scalar, or of the type of a python number."""
    dtype = getattr(a, "dtype", None)
    return np.dtype(type(a)) if dtype is None else np.dtype(dtype)


def resolve_callable_dtype_and_fill(
    func: Callable[..., AScalar],
    dtype: npt.DTypeLike | None,
    result_dtype: np.dtype | None,
    values_dtype: np.dtype,
    fill_value: AFillValue,
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer of a callable of the caller and the fill an absent group takes in it, as for a
    named function whose default fill is a nan.

    - ``dtype`` asked for: that dtype
    - without one: the dtype of the callable's answers (``result_dtype``; where it is ``None`` or neither a
      number, a string, a date nor a duration, the dtype of float and complex values and ``float64`` for all
      others), widened for a fill of the caller as for the named functions (``widen_for_fill``)
    - the default fill is the one of that dtype (``resolve_fill_value``): a nan where it holds one, the empty
      string among strings, NaT among dates and durations, else 0; a fill of the caller the dtype does not hold
      is refused as for the named functions (a date or a duration among results of another kind as well), one
      among dates and durations is left to be read in their unit (``temporal.resolve_callable_temporal_fill``)

    Example: ``np.sum(x)`` of int64 values answers int64, an absent group 0; with ``fill_value=np.nan``
    float64. ``len(x) > 1`` answers bool, an absent group False. ``x[0]`` of strings answers their dtype, an
    absent group the empty string; with ``fill_value="longer"`` at least ``<U6``. ``x[0]`` of dates answers
    their dtype, an absent group NaT.
    """
    resolved = _resolve_callable_result_dtype(dtype, result_dtype, values_dtype)
    if fill_value is DEFAULT_FILL_VALUE:
        return resolved, resolve_fill_value(func, fill_value, resolved)
    if resolved.kind in TEMPORAL_KINDS:
        return resolved, fill_value
    # (a date or a duration is no fill of numbers or flags)
    check_fill_kind(fill_value, resolved, CALLABLE_RESULTS_SUBJECT)
    if dtype is None:
        resolved = widen_for_fill(func, resolved, fill_value)
    check_result_fill_value(fill_value, resolved, func=func, requested=dtype is not None)
    return resolved, fill_value


def _resolve_callable_result_dtype(
    dtype: npt.DTypeLike | None, result_dtype: np.dtype | None, values_dtype: np.dtype
) -> np.dtype:
    """The dtype asked for, else the dtype of the callable's answers, else the one of the values."""
    if dtype is not None:
        return np.dtype(dtype)
    if result_dtype is not None and result_dtype.kind in "biufc" + STRING_KINDS + TEMPORAL_KINDS:
        return result_dtype
    return values_dtype if values_dtype.kind in "fc" else np.dtype(np.float64)


# counts and positions are np.intp, like numpy's arg reductions and the index of pandas
_count_dtype = np.intp

_forced_types = {
    "array": object,
    "all": bool,
    "any": bool,
    "nanall": bool,
    "nanany": bool,
    "len": _count_dtype,
    "nunique": _count_dtype,
    "nanlen": _count_dtype,
    "nannunique": _count_dtype,
    "allnan": bool,
    "anynan": bool,
    "argmax": _count_dtype,
    "argmin": _count_dtype,
    "nanargmin": _count_dtype,
    "nanargmax": _count_dtype,
}

_forced_same_type = {
    "min",
    "max",
    "first",
    "last",
    "nanmin",
    "nanmax",
    "nanfirst",
    "nanlast",
    # these hand out values of the group too
    "topk",
    "mode",
    "sort",
    "cummin",
    "cummax",
    "nancummin",
    "nancummax",
}

_products = frozenset({"prod", "nanprod", "cumprod", "nancumprod"})


def resolve_output_dtype_for_input(
    dtype: npt.DTypeLike | None,
    func_str: str | Callable[..., AScalar],
    a: Any,  # an array of any dtype, or the one python scalar standing for it
    n_rows: int,
) -> np.dtype:
    """The dtype of the result of ``func_str`` of the values ``a`` (an array, or a single value)."""
    if is_scalar_input(a):
        check_scalar_input(func_str)
        a_dtype = scalar_dtype(a)
    else:
        a_dtype = a.dtype

    return resolve_output_dtype(dtype, func_str, a_dtype, n_rows)


def resolve_output_dtype(
    dtype: npt.DTypeLike | None,
    func_str: str | Callable[..., AScalar],
    a_dtype: np.dtype,
    n_rows: int,
) -> np.dtype:
    """The dtype of the result of ``func_str`` of values of ``a_dtype``: ``resolve_output_dtype_for_input`` given the
    dtype of the values (``n_rows`` is the number of values, by which the integer sums widen).
    """
    if is_string_dtype(a_dtype):
        check_string_function(func_str)
        if dtype is not None and hands_out_values(func_str):
            check_requested_dtype(func_str, dtype, a_dtype)
            return np.dtype(dtype)
    elif is_bytes_dtype(a_dtype) and isinstance(func_str, str):
        raise TypeError(BYTES_NOT_TAKEN)
    if dtype is not None:
        check_requested_dtype(func_str, dtype, a_dtype)
        check_complex_dtype(a_dtype, dtype, func_str)
        return np.dtype(dtype)

    try:
        # a caller callable names no function and misses the lookup
        return np.dtype(_forced_types[func_str if isinstance(func_str, str) else ""])
    except KeyError:
        pass

    if func_str in forced_float_types:
        if np.issubdtype(a_dtype, np.inexact):
            # floating input keeps its dtype, complex stays complex
            return a_dtype
        return np.dtype(np.float64)

    if func_str in forced_real_float_types:
        if np.issubdtype(a_dtype, np.floating):
            return a_dtype
        if np.issubdtype(a_dtype, np.complexfloating):
            # the real counterpart of the complex dtype (complex64 -> float32)
            return np.dtype(a_dtype.char.lower())
        if func_str in ("sumofsquares", "nansumofsquares"):
            # exact squares of integers; unsigned input keeps unsigned so its
            # squares stay unsigned (uint32 squares leave int64)
            return np.dtype(np.uint64) if a_dtype.kind == "u" else np.dtype(np.int64)
        return np.dtype(np.float64)

    if func_str in ("sum", "nansum", "cumsum", "nancumsum"):
        # running sums widen by the number of rows as the sums do (linear growth, count known)
        if a_dtype.kind in TEMPORAL_KINDS:
            # the sum of durations is a duration, in the input's unit
            return a_dtype
        if a_dtype in (np.dtype(np.int64), np.dtype(np.uint64)):
            # already the widest (TODO: strictly speaking it might need float)
            return a_dtype
        if np.issubdtype(a_dtype, np.integer):
            # the sums reach from the rows times the smallest to the rows times the largest value; a signed
            # dtype reaches one further at its negative end, so a dtype holding that sum holds the largest too
            info = np.iinfo(a_dtype)
            farthest = info.min if a_dtype.kind == "i" else info.max
            return minimum_dtype(farthest * n_rows, a_dtype)
        if np.issubdtype(a_dtype, np.bool_):
            # a sum of flags is a number, never bool
            return minimum_dtype(n_rows, np.int8)
        return a_dtype

    if func_str in _products:
        # no widening by the rows (products grow exponentially): the wide accumulator of the input's sign
        if a_dtype.kind in TEMPORAL_KINDS:
            return a_dtype
        if a_dtype.kind in "iub":
            return np.promote_types(a_dtype, np.uint if a_dtype.kind == "u" else np.int_)
        return a_dtype

    if func_str in _forced_same_type:
        return a_dtype

    if a_dtype.kind in TEMPORAL_KINDS:
        return a_dtype

    # any other integer answer: int64, uint64 stays
    if a_dtype != np.dtype(np.uint64) and np.issubdtype(a_dtype, np.integer):
        return np.dtype(np.int64)
    return a_dtype


# the narrowest signed step holding an unsigned dtype and a negative fill (none for uint64)
_signed_int_dtype = {"uint8": np.int32, "uint16": np.int32, "uint32": np.int64}

# the next wider float of the same kind
_wider_float_dtype = {"float16": np.float32, "float32": np.float64, "complex64": np.complex128}


def widen_for_fill(func: object, dtype: np.dtype, fill_value: AFillValue) -> np.dtype:
    """The derived dtype widened so that it holds the fill value; asked only where no dtype was requested.

    - integers: the narrowest wider integer dtype that holds the fill (``minimum_dtype``), signed for a negative
      fill among unsigned values; float64 for a fraction, a nan, an infinity or a number no integer holds
    - floats: the next wider float where the fill would be an infinity (a fill that only rounds stays)
    - strings: as long as a longer string fill
    - unchanged: flags, positions, counts, the collection, and fills of another kind
      (refused later, ``validation.resolve_result_fill_number``)

    Example: ``max`` of int8 values with ``fill_value=300`` is int32, with ``1.5`` float64;
    float32 values with ``1e300`` give float64; ``<U3`` with ``"longer"`` gives ``<U6``.
    """
    if dtype.kind in STRING_KINDS and isinstance(fill_value, str) and len(fill_value) > string_width(dtype):
        return np.dtype(f"U{len(fill_value)}")
    fill_kind = resolve_fill_kind(fill_value)
    if (isinstance(func, str) and func in _forced_types) or dtype.kind not in "iufc" or fill_kind is None:
        return dtype
    if fill_kind in ("f", "c"):
        fill_value = resolve_fill_number(fill_value, dtype.kind)
        fill_kind = cast("str", resolve_fill_kind(fill_value))
    if fill_kind not in HELD_FILL_KINDS["c" if dtype.kind == "c" else "f"]:
        return dtype
    if dtype.kind in "fc":
        while dtype.name in _wider_float_dtype and is_beyond_float_range(fill_value, dtype):
            dtype = np.dtype(_wider_float_dtype[dtype.name])
        return dtype
    number = cast("float", fill_value)
    if fill_kind == "f" and not float(number).is_integer():
        return np.dtype(np.float64)
    if dtype.kind == "u" and number < 0:
        dtype = np.dtype(_signed_int_dtype.get(dtype.name, np.float64))
    return minimum_dtype(fill_value, dtype)


def resolve_held_fill(dtype: np.dtype, fill_value: AFillValue) -> AFillValue:
    """The fill value as the result holds it: the number it is decided to be
    (``validation.resolve_fill_number``), and a python int as a float of an inexact result
    (the compiled driver would type it as int64).  Every other fill as it is.
    """
    if isinstance(fill_value, (float, complex)) or getattr(fill_value, "dtype", None) is not None:
        # (a python integer and the marker of the default are what they are)
        fill_value = resolve_fill_number(fill_value, dtype.kind)
    if dtype.kind in "fc" and isinstance(fill_value, int) and not isinstance(fill_value, bool):
        held: np.inexact = dtype.type(fill_value)
        return held
    return fill_value


def resolve_narrowing_dtype(
    func: str | Callable[..., AScalar], dtype: npt.DTypeLike | None, a_dtype: np.dtype, n_rows: int
) -> np.dtype | None:
    """The dtype a call computes in before casting into the narrower dtype asked for,
    or ``None`` where it computes in the requested dtype.

    For an integer dtype it is the dtype derived without ``dtype``, where the requested one does not hold
    it safely. A position or a count is derived as intp and checked only where ``n_rows`` (skipped rows
    included) does not fit the requested dtype. A float or complex dtype: ``_resolve_float_narrowing_dtype``.
    A callable gets the dtype it asks for.
    Example: the sum of 3 int64 values in int8 computes in int64; the argmax of 100 rows in int8 computes
    in int8, of 300 rows in intp; the sum of float64 values in float32 computes in float64.
    """
    if dtype is None or not isinstance(func, str):
        return None
    requested = np.dtype(dtype)
    if requested.kind in "fc":
        return _resolve_float_narrowing_dtype(func, requested, a_dtype, n_rows)
    if requested.kind not in INTEGER_KINDS:
        return None
    if has_position_result(func) or has_count_result(func):
        bounds = cast("tuple[int, int]", resolve_integer_range(requested))
        return None if n_rows <= bounds[1] else np.dtype(np.intp)
    if a_dtype.kind not in "b" + INTEGER_KINDS:
        return None
    derived = resolve_output_dtype(None, func, a_dtype, n_rows)
    if derived.kind not in "b" + INTEGER_KINDS or np.can_cast(derived, requested):
        return None
    return derived


def _resolve_float_narrowing_dtype(func: str, requested: np.dtype, a_dtype: np.dtype, n_rows: int) -> np.dtype | None:
    """The dtype a call asked for in a float or complex dtype computes in before its result is rounded
    into it, or ``None`` where it computes in the requested dtype.

    It is the derived dtype widened to hold the requested one, where the requested one does not hold the
    derived one safely; a complex dtype holds a real one as the float dtype of its parts does. A product of
    real values asked for in a complex dtype multiplies real numbers, in the float dtype of the parts that
    holds the derived one, and is cast once: it keeps the imaginary part 0 where a complex product turns
    ``0 * nan`` or ``0 * inf`` into a nan there.
    Complex values asked for in a float dtype are refused by the call.
    Example: float64 values in float32 or longdouble values in float64 compute in the dtype of the values,
    int64 values in float32 in float64, float64 values in complex64 in complex128; the product of float64
    values in complex64 in float64.
    """
    if a_dtype.kind not in "biufc":
        return None
    derived = resolve_output_dtype(None, func, a_dtype, n_rows)
    if func in _products and requested.kind == "c" and derived.kind in "biuf":
        computing: np.dtype = np.finfo(np.promote_types(derived, requested)).dtype
        return computing
    if (
        derived.kind not in "biufc"
        or (derived.kind == "c" and requested.kind == "f")
        or np.can_cast(derived, requested)
    ):
        return None
    return np.promote_types(derived, requested)


class Narrowing(NamedTuple):
    """The dtypes of a call computed in one dtype and cast into a narrower one (or into a wider one,
    ``_resolve_extreme_widening``): the computing dtype, the requested one, and whether the computing one
    holds the fill."""

    computing: np.dtype
    requested: np.dtype
    holds_fill: bool


def resolve_narrowing(
    func: str | Callable[..., AScalar],
    dtype: npt.DTypeLike | None,
    a_dtype: np.dtype,
    n_rows: int,
    fill_value: AFillValue,
    widens_extremes: bool = False,
) -> Narrowing | None:
    """The narrowing of a call (``resolve_narrowing_dtype``), or ``None``; with ``widens_extremes`` an
    extreme of floats asked for in a wider float dtype as well (``_resolve_extreme_widening``).

    Memoized for hashable arguments; the type of the fill is part of the key (``5 == 5.0``).
    """
    if dtype is None:
        return None
    try:
        hash((func, dtype, fill_value))
    except (TypeError, ValueError):
        # an unhashable fill or dtype; a duration of numpy's generic unit does not hash
        return _resolve_narrowing(func, dtype, a_dtype, n_rows, fill_value, widens_extremes)
    return _resolve_narrowing_cached(
        func,
        cast("Hashable", dtype),
        a_dtype,
        n_rows,
        cast("Hashable", fill_value),
        cast("Hashable", type(fill_value)),
        widens_extremes,
    )


@functools.lru_cache(maxsize=256)
def _resolve_narrowing_cached(
    func: str | Callable[..., AScalar],
    dtype: Hashable,
    a_dtype: np.dtype,
    n_rows: int,
    fill_value: Hashable,
    fill_type: Hashable,
    widens_extremes: bool,
) -> Narrowing | None:
    # (``fill_type`` is a part of the key alone)
    return _resolve_narrowing(
        func, cast("npt.DTypeLike", dtype), a_dtype, n_rows, cast("AFillValue", fill_value), widens_extremes
    )


def _resolve_narrowing(
    func: str | Callable[..., AScalar],
    dtype: npt.DTypeLike,
    a_dtype: np.dtype,
    n_rows: int,
    fill_value: AFillValue,
    widens_extremes: bool,
) -> Narrowing | None:
    computing = resolve_narrowing_dtype(func, dtype, a_dtype, n_rows)
    if computing is None:
        if widens_extremes and func in EXTREMES:
            return _resolve_extreme_widening(cast("str", func), np.dtype(dtype), a_dtype, fill_value)
        return None
    requested = np.dtype(dtype)
    if requested.kind == "f" or computing.kind == "c":
        # the computing dtype holds the requested one, and every fill the call took for it
        return Narrowing(computing, requested, True)
    if requested.kind == "c":
        # a product of real values in a complex dtype, computed in a real one: it holds no complex fill
        fill = resolve_fill_number(resolve_fill_value(cast("str", func), fill_value, requested), "f")
        return Narrowing(computing, requested, resolve_fill_kind(fill) != "c")
    fill = resolve_fill_number(resolve_fill_value(cast("str", func), fill_value, requested), requested.kind)
    if resolve_fill_kind(fill) not in ("b", "i", "u"):
        # (a date as the fill of a position: refused by the call in the computing dtype)
        return Narrowing(computing, requested, True)
    low, high = cast("tuple[int, int]", resolve_integer_range(computing))
    return Narrowing(computing, requested, low <= int(cast("int", fill)) <= high)


def _resolve_extreme_widening(
    func: str, requested: np.dtype, a_dtype: np.dtype, fill_value: AFillValue
) -> Narrowing | None:
    """The dtypes of an extreme of float values asked for in a wider float dtype: computed in the dtype of
    the values, which holds every result exactly, and cast into the requested one. ``None`` where the dtype
    of the values does not hold the fill exactly: such a call computes in the requested dtype.

    A kernel that compares values and result of one width selects without a branch on the nan.
    Example: the max of float32 values in float64 computes in float32 with a nan fill or ``0.5``, and
    in float64 with ``0.1`` or ``1e300``.
    """
    if a_dtype.kind != "f" or requested.kind != "f" or a_dtype == requested or not np.can_cast(a_dtype, requested):
        return None
    fill = resolve_fill_number(resolve_fill_value(func, fill_value, requested), requested.kind)
    if resolve_fill_kind(fill) not in ("b", "i", "u", "f") or is_beyond_float_range(fill, requested):
        # (a fill of another kind, or beyond the requested dtype: refused by the call in it)
        return None
    held = requested.type(fill)
    with np.errstate(over="ignore"):
        is_held = held != held or requested.type(a_dtype.type(held)) == held
    return Narrowing(a_dtype, requested, True) if is_held else None


def cast_into_requested(ret: AResult, requested: np.dtype) -> AResult:
    """The result cast into the requested narrower dtype: rounded into a float or complex one, refused
    where it does not fit an integer one.
    Example: a sum of ``[100, 100, 100]`` in int8 is refused, of ``[1, 2, 3]`` it is ``6``; a sum of
    ``1e300`` in float32 is its infinity."""
    if requested.kind in "fc":
        with np.errstate(over="ignore"):
            return cast("AResult", ret.astype(requested))
    low, high = cast("tuple[int, int]", resolve_integer_range(requested))
    integers = cast("npt.NDArray[np.integer]", ret)
    if integers.size and (integers.min() < low or integers.max() > high):
        # the first answer beyond the range, in the order of memory
        flat = integers.ravel(order="K")
        check_integers_fit_dtype(flat[(flat < low) | (flat > high)][:1], requested)
    return cast("AResult", ret.astype(requested))


def compose_result_with_placeholders(
    compute: Callable[[np.dtype, AFillValue], AResult],
    narrowing: Narrowing,
    func: str | Callable[..., AScalar],
    fill_value: AFillValue,
) -> AResult:
    """The answer of a narrowing call whose computing dtype does not hold the fill.

    ``compute`` runs twice, with the fills 0 and 1; the places where the answers differ are the
    absent groups and take the fill after the cast.  Example: the max of int8 values in uint8 with
    ``fill_value=200``, the product of float64 values in complex128 with ``fill_value=1+2j``."""
    ret = compute(narrowing.computing, 0)
    # (a nan of a group is no placeholder)
    filled = (ret != compute(narrowing.computing, 1)) & (ret == ret)
    ret = cast_into_requested(ret, narrowing.requested)
    fill = resolve_fill_number(resolve_fill_value(func, fill_value, narrowing.requested), narrowing.requested.kind)
    ret[filled] = cast("AScalar", fill)
    return ret


def widen_strings(a: Any, func: Any, fill_value: Any, dtype: npt.DTypeLike | None) -> Any:
    """The strings widened to the dtype of the result.

    A group is answered with one of its strings, so a requested string dtype, or a fill longer than the
    strings, widens the values (compiled code writes no string into an array of another width).  Functions
    answering numbers return ``a`` as it is; ``sort`` hands out strings and fills skipped rows.
    """
    if not (hands_out_values(func) or func == "sort"):
        return a
    if isinstance(a, (list, tuple)) and (isinstance(fill_value, str) or dtype is not None):
        a = np.asarray(a)
    own = getattr(a, "dtype", None)
    if own is None or not is_string_dtype(own):
        return a
    width = string_width(own)
    if dtype is not None:
        wanted = np.dtype(dtype)
        if not is_string_dtype(wanted):
            raise TypeError(STRING_DTYPE_NEEDED.format(dtype=wanted))
        if string_width(wanted) < width:
            raise TypeError(STRING_DTYPE_TOO_NARROW.format(dtype=wanted, width=width))
        return a if wanted == own else a.astype(wanted)
    if isinstance(fill_value, str) and len(fill_value) > width:
        return a.astype(f"U{len(fill_value)}")
    return a


def is_duck_array(value: object) -> bool:
    """Whether the value is an array or a duck array (copied from xarray/core/utils.py, Apache-2)."""

    if isinstance(value, np.ndarray):
        return True
    return (
        hasattr(value, "ndim")
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "__array_function__")
        and hasattr(value, "__array_ufunc__")
    )


def is_complex_input(x: Any) -> bool:
    """Whether the input is of a complex dtype (``np.iscomplexobj`` for duck arrays)."""

    try:
        dtype = x.dtype
        type_ = dtype.type
    except AttributeError:
        type_ = np.asarray(x).dtype.type
    return issubclass(type_, np.complexfloating)


def minval(dtype: np.dtype) -> AScalar:
    """The smallest value of the dtype: the seed of a reduction and the stand-in of a nan."""
    if issubclass(dtype.type, np.bool_):
        return np.False_
    if issubclass(dtype.type, np.floating):
        return -np.inf
    if issubclass(dtype.type, np.complexfloating):
        # lexicographic order: both parts at the same end
        return complex(-np.inf, -np.inf)
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).min
    smallest: np.floating = np.finfo(dtype).min
    return smallest


def maxval(dtype: np.dtype) -> AScalar:
    """The largest value of the dtype - see ``minval``."""
    if issubclass(dtype.type, np.bool_):
        return np.True_
    if issubclass(dtype.type, np.floating):
        return np.inf
    if issubclass(dtype.type, np.complexfloating):
        return complex(np.inf, np.inf)
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).max
    largest: np.floating = np.finfo(dtype).max
    return largest
