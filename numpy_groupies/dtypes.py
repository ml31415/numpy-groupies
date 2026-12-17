"""The dtypes: sum ladders, output dtype rules, result fill values, temporal facts.

The result dtype of a group depends on the input dtype, the function and the
requested dtype; the ladders are the steps integer sums climb.
"""

import functools
from collections.abc import Callable, Hashable, Mapping
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import DEFAULT_FILL_VALUE, check_result_fill_value, resolve_fill_value
from numpy_groupies.functions import (
    answers_count,
    answers_position,
    forced_float_types,
    forced_real_float_types,
    hands_out_values,
)
from numpy_groupies.typing import AFillValue, AResult, AScalar
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    DTYPE_UNDETERMINED,
    HELD_FILL_KINDS,
    INTEGER_KINDS,
    STRING_DTYPE_NEEDED,
    STRING_DTYPE_TOO_NARROW,
    TEMPORAL_KINDS,
    check_complex_dtype,
    check_integer_answers,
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


def is_temporal_input(a: Any) -> bool:
    """Whether the input carries datetime64 or timedelta64 values (asked by kind: runs on every call)."""
    kind = getattr(getattr(a, "dtype", None), "kind", None)
    return kind is not None and kind in TEMPORAL_KINDS


def is_temporal_scalar(value: Any) -> bool:
    """Whether the value is a datetime64 or timedelta64 scalar (``np.timedelta64`` subclasses
    ``np.integer``, so ask this before an integer test)."""
    return isinstance(value, TEMPORAL_SCALARS)


def object_nan_mask(a: npt.NDArray[np.object_]) -> npt.NDArray[np.bool_]:
    """The nan values of an object column: the values not equal to themselves."""
    return np.array([not bool(value == value) for value in a], dtype=bool)


def is_tick_number(value: Any) -> bool:
    """Whether the value is a plain bool or integer, no date or duration: a number that names a tick."""
    return isinstance(value, (bool, np.bool_, int, np.integer)) and not is_temporal_scalar(value)


def minimum_dtype(x: AFillValue, dtype: npt.DTypeLike | None = np.bool_) -> np.dtype:
    """Return the "most basic" dtype representing ``x`` properly, providing at
    least the value range of ``dtype``.
    """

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
    # the last step of the ladder: the value fits no integer type - float64, and
    # never float32 (24-bit mantissa is too coarse); numpy itself wraps here
    return type_loop(x, dtype, _next_int_dtype, default=np.float64)


def scalar_dtype(a: Any) -> np.dtype:
    """The dtype of the input data: of an array or a numpy scalar, or of the type of a python number."""
    dtype = getattr(a, "dtype", None)
    return np.dtype(type(a)) if dtype is None else np.dtype(dtype)


def resolve_callable_dtype_and_fill(
    func: Callable[..., AScalar],
    dtype: npt.DTypeLike | None,
    answer_dtype: np.dtype | None,
    values_dtype: np.dtype,
    fill_value: AFillValue,
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer of a callable of the caller and the fill an absent group takes in it.

    - ``dtype`` asked for: that dtype, its fill checked as for the named functions
    - without one: the dtype of the callable's answers (``answer_dtype``; where it is ``None`` or no number,
      the dtype of float and complex values and ``float64`` for all others), widened for the fill as for the
      named functions (``widen_for_fill``). The default fill is a nan, so an integer or a flag answer widens
      to ``float64`` whether a group is absent or not; a flag answer widens along the integers for a fill
      that is no flag.

    Example: ``x.sum()`` of int64 values answers int64 with ``fill_value=0``, float64 with the default fill;
    of float32 values it answers float32.
    """
    requested = dtype is not None
    if requested:
        answer = np.dtype(dtype)
    else:
        if answer_dtype is not None and answer_dtype.kind in "biufc":
            answer = answer_dtype
        else:
            answer = values_dtype if values_dtype.kind in "fc" else np.dtype(np.float64)
        if fill_value is DEFAULT_FILL_VALUE:
            # the default fill, a nan: a float or a complex answer holds it, an integer or a flag one widens
            if answer.kind not in "fc":
                answer = np.dtype(np.float64)
        else:
            if answer.kind == "b" and not _is_flag_fill(fill_value):
                answer = np.dtype(np.int8)
            answer = widen_for_fill(func, answer, fill_value)
    if fill_value is DEFAULT_FILL_VALUE:
        # the default is chosen for the answer: nothing to check
        return answer, resolve_fill_value(func, fill_value, answer)
    check_result_fill_value(fill_value, answer, func=func, requested=requested)
    return answer, fill_value


def _is_flag_fill(fill_value: AFillValue) -> bool:
    """Whether a flag holds the fill: a flag, or the number 0 or 1."""
    kind = resolve_fill_kind(fill_value)
    return kind == "b" or (kind in ("i", "u", "f") and fill_value in (0, 1))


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


def resolve_answer_dtype(
    dtype: npt.DTypeLike | None,
    func_str: str | Callable[..., AScalar],
    a: Any,  # an array of any dtype, or the one python scalar standing for it
    n_rows: int,
) -> np.dtype:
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
    """The dtype resolution of ``resolve_answer_dtype`` given the input dtype directly
    (``n_rows`` is the number of values, needed by the ``sum`` overflow guesses).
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
        # running sums climb the same ladder (linear growth, count known)
        if a_dtype.kind in TEMPORAL_KINDS:
            # the sum of durations is a duration, in the input's unit
            return a_dtype
        if a_dtype in (np.dtype(np.int64), np.dtype(np.uint64)):
            # already the widest (TODO: strictly speaking it might need float)
            return a_dtype
        if np.issubdtype(a_dtype, np.integer):
            maxval = np.iinfo(a_dtype).max * n_rows
            return minimum_dtype(maxval, a_dtype)
        if np.issubdtype(a_dtype, np.bool_):
            # a sum of flags is a number, never bool
            return minimum_dtype(n_rows, np.int8)
        return a_dtype

    if func_str in ("prod", "nanprod", "cumprod", "nancumprod"):
        # no ladder (products grow exponentially): the wide accumulator of the input's sign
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

    - integers: the next step of the ladder that holds the fill (``minimum_dtype``), signed for a negative
      fill among unsigned values; float64 for a fraction, a nan, an infinity or a number no integer holds
    - floats: the next wider float where the fill would be an infinity (a fill that only rounds stays)
    - unchanged: flags, positions, counts, the collection, and fills of another kind
      (refused later, ``validation.resolve_result_fill_number``)

    Example: ``max`` of int8 values with ``fill_value=300`` is int32, with ``1.5`` float64;
    float32 values with ``1e300`` give float64.
    """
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
    """The dtype a call computes in before casting into the narrower integer dtype asked for,
    or ``None`` where it computes in the requested dtype.

    It is the dtype derived without ``dtype``, where the requested integer dtype does not hold it safely.
    A position or a count is derived as intp and checked only where ``n_rows`` (skipped rows included)
    does not fit the requested dtype.  A callable gets the dtype it asks for.
    Example: the sum of 3 int64 values in int8 computes in int64; the argmax of 100 rows in int8 computes
    in int8, of 300 rows in intp.
    """
    if dtype is None or not isinstance(func, str):
        return None
    requested = np.dtype(dtype)
    if requested.kind not in INTEGER_KINDS:
        return None
    if answers_position(func) or answers_count(func):
        bounds = cast("tuple[int, int]", resolve_integer_range(requested))
        return None if n_rows <= bounds[1] else np.dtype(np.intp)
    if a_dtype.kind not in "b" + INTEGER_KINDS:
        return None
    derived = resolve_output_dtype(None, func, a_dtype, n_rows)
    if derived.kind not in "b" + INTEGER_KINDS or np.can_cast(derived, requested):
        return None
    return derived


class Narrowing(NamedTuple):
    """How a call answers in a narrower integer dtype: the computing dtype, the requested one,
    and whether the computing one holds the fill."""

    computing: np.dtype
    requested: np.dtype
    holds_fill: bool


def resolve_narrowing(
    func: str | Callable[..., AScalar],
    dtype: npt.DTypeLike | None,
    a_dtype: np.dtype,
    n_rows: int,
    fill_value: AFillValue,
) -> Narrowing | None:
    """The narrowing of a call (``resolve_narrowing_dtype``), or ``None``.

    Memoized for hashable arguments; the type of the fill is part of the key (``5 == 5.0``).
    """
    if dtype is None:
        return None
    try:
        hash((func, dtype, fill_value))
    except (TypeError, ValueError):
        # an unhashable fill or dtype, a duration of numpy's generic unit (#333)
        return _resolve_narrowing(func, dtype, a_dtype, n_rows, fill_value)
    return _resolve_narrowing_cached(
        func, cast("Hashable", dtype), a_dtype, n_rows, cast("Hashable", fill_value), cast("Hashable", type(fill_value))
    )


@functools.lru_cache(maxsize=256)
def _resolve_narrowing_cached(
    func: str | Callable[..., AScalar],
    dtype: Hashable,
    a_dtype: np.dtype,
    n_rows: int,
    fill_value: Hashable,
    fill_type: Hashable,
) -> Narrowing | None:
    # (``fill_type`` is a part of the key alone)
    return _resolve_narrowing(func, cast("npt.DTypeLike", dtype), a_dtype, n_rows, cast("AFillValue", fill_value))


def _resolve_narrowing(
    func: str | Callable[..., AScalar], dtype: npt.DTypeLike, a_dtype: np.dtype, n_rows: int, fill_value: AFillValue
) -> Narrowing | None:
    computing = resolve_narrowing_dtype(func, dtype, a_dtype, n_rows)
    if computing is None:
        return None
    requested = np.dtype(dtype)
    fill = resolve_fill_number(resolve_fill_value(cast("str", func), fill_value, requested), requested.kind)
    if resolve_fill_kind(fill) not in ("b", "i", "u"):
        # (a date as the fill of a position: refused by the call in the computing dtype)
        return Narrowing(computing, requested, True)
    low, high = cast("tuple[int, int]", resolve_integer_range(computing))
    return Narrowing(computing, requested, low <= int(cast("int", fill)) <= high)


def cast_into_requested(ret: AResult, requested: np.dtype) -> AResult:
    """The answer cast into the requested narrower integer dtype, refused where it does not fit.
    Example: a sum of ``[100, 100, 100]`` in int8 is refused, of ``[1, 2, 3]`` it is ``6``."""
    low, high = cast("tuple[int, int]", resolve_integer_range(requested))
    answers = cast("npt.NDArray[np.integer]", ret)
    if answers.size and (answers.min() < low or answers.max() > high):
        # the first answer beyond the range, in the order of memory
        flat = answers.ravel(order="K")
        check_integer_answers(flat[(flat < low) | (flat > high)][:1], requested)
    return cast("AResult", ret.astype(requested))


def answer_with_placeholders(
    compute: Callable[[np.dtype, AFillValue], AResult],
    narrowing: Narrowing,
    func: str | Callable[..., AScalar],
    fill_value: AFillValue,
) -> AResult:
    """The answer of a narrowing call whose computing dtype does not hold the fill.

    ``compute`` runs twice, with the fills 0 and 1; the places where the answers differ are the
    absent groups and take the fill after the cast.  Example: the max of int8 values in uint8 with
    ``fill_value=200``."""
    ret = compute(narrowing.computing, 0)
    filled = ret != compute(narrowing.computing, 1)
    ret = cast_into_requested(ret, narrowing.requested)
    ret[filled] = cast("AScalar", resolve_fill_number(resolve_fill_value(func, fill_value, narrowing.requested), "i"))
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
