"""The dtypes: sum ladders, output dtype rules, result fill values, temporal facts.

The result dtype of a group depends on the input dtype, the function and the
requested dtype; the ladders are the steps integer sums climb.
"""

import functools
from collections.abc import Callable, Hashable, Mapping
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import resolve_fill_value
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

# the ladder of the integer sums: the dtype a sum of integers or flags widens
# to, one step at a time, when the one before cannot hold it - the more rows
# are added, the wider.  The sign of the input stays (numpy sums into
# int64/uint64 likewise); there are no 16-bit steps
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

# the scalar types of the temporal dtypes: a fill value of one of these names
# a date or a duration, never a tick
TEMPORAL_SCALARS: tuple[type, ...] = (np.datetime64, np.timedelta64)


def is_temporal_input(a: Any) -> bool:
    """Whether the input carries datetime64 or timedelta64 values.

    Asks the dtype kind, not the dtype itself: this runs on every call.
    """
    kind = getattr(getattr(a, "dtype", None), "kind", None)
    return kind is not None and kind in TEMPORAL_KINDS


def is_temporal_scalar(value: Any) -> bool:
    """Whether the value is a datetime64 or timedelta64 scalar.

    numpy makes ``np.timedelta64`` a subclass of ``np.integer``, so a check
    for the integers alone catches it first: ``int()`` of it reads the number
    of the value while ignoring its unit, and fails outright for NaT and for
    every unit coarser than the nanoseconds.  :func:`is_tick_number` asks the
    question the other way round, with the temporal scalars out of the way.
    """
    return isinstance(value, TEMPORAL_SCALARS)


def object_nan_mask(a: npt.NDArray[np.object_]) -> npt.NDArray[np.bool_]:
    """The nan values of an object column.

    Numpy's ``isnan`` knows no object dtype, and the values of an object
    column are of no known type - so the question is asked of every value: a
    value that is not equal to itself is a nan.
    """
    return np.array([not bool(value == value) for value in a], dtype=bool)


def is_tick_number(value: Any) -> bool:
    """Whether the value is a plain bool or integer and no date and no
    duration - a number that names a tick of a temporal column.

    ``np.timedelta64`` is a subclass of ``np.integer``, so the plain integer
    test alone lets a duration through and ``int()`` of it reads the number of
    a date or a duration while ignoring its unit.
    """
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
    """The dtype of the input data: the one of an array or of a scalar of
    numpy, and the type of a python number, which stands in for it
    (``np.dtype(np.ndarray)`` would be object for the 0d-array case).
    """
    dtype = getattr(a, "dtype", None)
    return np.dtype(type(a)) if dtype is None else np.dtype(dtype)


# a count and a position are as wide as a pointer (np.intp), the width the
# index of pandas and of numpy's own arg reductions carry: on a 32 bit
# platform that is int32, and the answer must not be wider there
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
    # the topk, mode, sort and running extrema hand out the values of the
    # group themselves: their dtype is the input dtype, not a widened one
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
        # strings are counted, ordered and handed out, and nothing is computed
        # with them: the functions that do are refused by name
        check_string_function(func_str)
        if dtype is not None and hands_out_values(func_str):
            # a group is answered with one of its strings (see ``widen_strings``)
            check_requested_dtype(func_str, dtype, a_dtype)
            return np.dtype(dtype)
    elif is_bytes_dtype(a_dtype) and isinstance(func_str, str):
        raise TypeError(BYTES_NOT_TAKEN)
    if dtype is not None:
        # dtype set by the user: one of the kind of answer the function gives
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
        # Try to guess the minimally required int size
        if a_dtype in (np.dtype(np.int64), np.dtype(np.uint64)):
            # already the widest (TODO: strictly speaking it might need float)
            return a_dtype
        if np.issubdtype(a_dtype, np.integer):
            # summing path arrives with a flat count, one-out-per-in never
            # reaches this branch
            maxval = np.iinfo(a_dtype).max * n_rows
            return minimum_dtype(maxval, a_dtype)
        if np.issubdtype(a_dtype, np.bool_):
            # a sum of flags counts the true ones: a number from the first
            # step on, even where it counts no more than one flag
            return minimum_dtype(n_rows, np.int8)
        # floating, inexact, whatever
        return a_dtype

    if func_str in ("prod", "nanprod", "cumprod", "nancumprod"):
        # no step of the ladder is exact (products grow exponentially); the wide
        # accumulator of the input's own sign is the floor (numpy widens
        # likewise), and a duration keeps its unit
        if a_dtype.kind in TEMPORAL_KINDS:
            return a_dtype
        if a_dtype.kind in "iub":
            return np.promote_types(a_dtype, np.uint if a_dtype.kind == "u" else np.int_)
        return a_dtype

    if func_str in _forced_same_type:
        return a_dtype

    # temporal values answer temporally - the wide integer below would take
    # the unit away
    if a_dtype.kind in TEMPORAL_KINDS:
        return a_dtype

    # any other integer answer widens to the accumulator of the input's own
    # sign: the wide accumulator is the floor (int64 is the widest signed,
    # and could not hold uint64's half of the range)
    if a_dtype != np.dtype(np.uint64) and np.issubdtype(a_dtype, np.integer):
        return np.dtype(np.int64)
    return a_dtype


# the narrowest signed step of the ladder that holds every value of an
# unsigned dtype and a negative fill beside them - none holds the values of
# uint64
_signed_int_dtype = {"uint8": np.int32, "uint16": np.int32, "uint32": np.int64}

# the next wider float of the same kind, for a fill beyond the range of a
# narrower one - real floats stay real
_wider_float_dtype = {"float16": np.float32, "float32": np.float64, "complex64": np.complex128}


def widen_for_fill(func: object, dtype: np.dtype, fill_value: AFillValue) -> np.dtype:
    """The dtype derived for the answer, widened so that it holds the fill
    value too - a fill is never cut.  The one formula of every backend, for
    every function; asked only of a dtype no caller requested (a requested
    one holds the fill, or the fill is refused).

    - integers that do not hold the fill take the next step of the ladder of
      the sums that does (``minimum_dtype``), signed for a negative number
      among unsigned values; a fraction, a nan or an infinity, and a number
      no integer holds together with the values, give float64;
    - floats take the next wider float of their kind where the fill would be
      an infinity in them; a fill that merely rounds stays (``0.1`` in
      float16);
    - unchanged: a flag, a position, a count and the collection, which
      answer in a dtype of their own kind, and a fill of another kind (a
      complex number among real values, a string) - those are refused
      (``fills.resolve_result_fill_number``), as is a fill beyond the widest float.

    A number is decided by its value (``validation.resolve_fill_number``):
    ``3.0`` among integers is the integer 3, ``3+0j`` among floats the float
    3.0.

    Example: the max of int8 values with ``fill_value=300`` is int32,
    with ``fill_value=1.5`` float64; float32 values with ``fill_value=1e300``
    give float64.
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
        # a fraction, a nan or an infinity is no integer at all
        return np.dtype(np.float64)
    if dtype.kind == "u" and number < 0:
        dtype = np.dtype(_signed_int_dtype.get(dtype.name, np.float64))
    return minimum_dtype(fill_value, dtype)


def resolve_held_fill(dtype: np.dtype, fill_value: AFillValue) -> AFillValue:
    """The fill value as the result holds it: the number it is decided to be
    (``validation.resolve_fill_number`` - a whole float among integers is the
    integer, a complex number with a zero imaginary part among real values
    the real one), and a python integer as the float it fills in with in a
    result of floats or complex numbers - the compiled driver types one as an
    integer of 64 bits and refuses a larger one, and the numpy operations ask
    a nan of it.  Every other fill is handed on as it is.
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
    """The dtype a call computes in before its answer is cast into a narrower
    integer dtype the caller asked for (#318): the dtype derived without a
    ``dtype``, where the requested integer dtype does not hold it safely
    (narrower, or signed into unsigned).  ``None`` for every other call, which
    computes in the requested dtype as it always did - a wider dtype is
    computed in (#294).  ``n_rows`` counts the rows of the call, the skipped
    ones included, as the ladder of the sums counts them.

    A position and a count are derived as intp, and checked only where the
    number of the rows does not fit the requested dtype: the largest position
    is one below it, the largest count the number itself.  A callable of the
    caller gets the dtype it asks for.

    Example: the sum of 3 int64 values in int8 computes in int64, the sum of
    3 int8 values in int64 in int64 at once; the argmax of 100 rows in int8
    computes in int8, of 300 rows in intp.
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
    """How a call answers in a narrower integer dtype than the derived one
    (#318): the dtype it computes in, the one its answer is cast into, and
    whether the first holds the fill of the call as well."""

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
    """The narrowing of a call (``resolve_narrowing_dtype``), or ``None`` where
    it computes in the dtype asked for.  The fill is one of the requested
    dtype (checked against it before) - its default resolved, a whole float
    the integer it is.  Memoized - the ladder of the sums asks numpy for a
    dtype per step - for a hashable fill, whose type is part of the key, as
    ``5 == 5.0``; an argument without a hash is answered without the memo.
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
    # (a narrowing call is one of a function of the package)
    fill = resolve_fill_number(resolve_fill_value(cast("str", func), fill_value, requested), requested.kind)
    if resolve_fill_kind(fill) not in ("b", "i", "u"):
        # no number of the answer (a date as the fill of a position): the
        # call in the computing dtype refuses it in the words of its kind
        return Narrowing(computing, requested, True)
    low, high = cast("tuple[int, int]", resolve_integer_range(computing))
    return Narrowing(computing, requested, low <= int(cast("int", fill)) <= high)


def cast_into_requested(ret: AResult, requested: np.dtype) -> AResult:
    """The answer of a call computed in the derived dtype, cast into the
    narrower integer dtype the caller asked for (#318) - refused where that
    dtype does not hold it (``validation.check_integer_answers``), never
    wrapped.  Example: a sum of ``[100, 100, 100]`` in int8 is refused, of
    ``[1, 2, 3]`` it is ``6``."""
    low, high = cast("tuple[int, int]", resolve_integer_range(requested))
    answers = cast("npt.NDArray[np.integer]", ret)
    if answers.size and (answers.min() < low or answers.max() > high):
        # the first answer beyond the range in the order of the answer - the
        # order of its memory, which the operation wrote it in
        flat = answers.ravel(order="K")
        check_integer_answers(flat[(flat < low) | (flat > high)][:1], requested)
    return cast("AResult", ret.astype(requested))


def answer_with_placeholders(
    compute: Callable[[np.dtype, AFillValue], AResult],
    narrowing: Narrowing,
    func: str | Callable[..., AScalar],
    fill_value: AFillValue,
) -> AResult:
    """The answer of a narrowing call whose computing dtype does not hold the
    fill - a negative fill of the max of uint64 values asked for in int64, a
    fill of 200 of the max of int8 values asked for in uint8.  ``compute``
    answers the call in a dtype with a fill: twice in the computing dtype,
    with the placeholders 0 and 1 every integer dtype holds - the places
    where the two answers differ are the filled ones, and take the fill
    after the cast (``cast_into_requested``)."""
    ret = compute(narrowing.computing, 0)
    filled = ret != compute(narrowing.computing, 1)
    ret = cast_into_requested(ret, narrowing.requested)
    ret[filled] = cast("AScalar", resolve_fill_number(resolve_fill_value(func, fill_value, narrowing.requested), "i"))
    return ret


def widen_strings(a: Any, func: Any, fill_value: Any, dtype: npt.DTypeLike | None) -> Any:
    """The strings in the dtype of the result, where that one is wider.

    The width of a dtype of strings is the one of the longest of them - a fact
    of the data, and no bound a caller chose.  A group is answered with one of
    its strings, so the result has their dtype: a dtype the caller asks for,
    or a fill value that is longer than the strings, widens the values, since
    compiled code writes no string into an array of another width.  A function
    that answers numbers - a count, a position - has nothing to widen; the
    sort hands out the strings as well, and fills the rows of a skipped label
    (#325).
    """
    if not (hands_out_values(func) or func == "sort"):
        return a
    if isinstance(a, (list, tuple)) and (isinstance(fill_value, str) or dtype is not None):
        # a sequence of python has no width yet
        a = np.asarray(a)
    own = getattr(a, "dtype", None)
    if own is None or not is_string_dtype(own):
        return a
    width = string_width(own)
    if dtype is not None:
        # the caller names the dtype: the fill has to fit it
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
    """This function was copied from xarray/core/utils.py under the terms of Xarray's Apache-2 license."""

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
    """Copied from np.iscomplexobj so that we place fewer requirements on duck array types."""

    try:
        dtype = x.dtype
        type_ = dtype.type
    except AttributeError:
        type_ = np.asarray(x).dtype.type
    return issubclass(type_, np.complexfloating)


def minval(dtype: np.dtype) -> AScalar:
    """The smallest value the dtype of the answer holds; the seed of a
    reduction and the stand-in of a nan.  The dtype holds the fill already
    (``widen_for_fill``).
    """
    if issubclass(dtype.type, np.bool_):
        # a bool has no nan, but the mask value must be one of the dtype
        return np.False_
    if issubclass(dtype.type, np.floating):
        return -np.inf
    if issubclass(dtype.type, np.complexfloating):
        # numpy orders complex values lexicographically, so both parts have
        # to sit at the same end of the order
        return complex(-np.inf, -np.inf)
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).min
    smallest: np.floating = np.finfo(dtype).min
    return smallest


def maxval(dtype: np.dtype) -> AScalar:
    """The largest value the dtype of the answer holds - see ``minval``."""
    if issubclass(dtype.type, np.bool_):
        # see minval: the mask value has to be one of the dtype
        return np.True_
    if issubclass(dtype.type, np.floating):
        return np.inf
    if issubclass(dtype.type, np.complexfloating):
        # see minval: both parts of the seed at the same end of the order
        return complex(np.inf, np.inf)
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).max
    largest: np.floating = np.finfo(dtype).max
    return largest
