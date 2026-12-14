"""The dtypes: sum ladders, output dtype rules, result fill values, temporal facts.

The result dtype of a group depends on the input dtype, the function and the
requested dtype; the ladders are the steps integer sums climb.
"""

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import forced_float_types, forced_real_float_types, hands_out_values
from numpy_groupies.typing import AFillValue, AScalar, AValue
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    HELD_FILL_KINDS,
    STRING_DTYPE_NEEDED,
    STRING_DTYPE_TOO_NARROW,
    TEMPORAL_KINDS,
    check_complex_dtype,
    check_requested_dtype,
    check_scalar_input,
    check_string_function,
    is_beyond_float_range,
    is_bytes_dtype,
    is_scalar_input,
    is_string_dtype,
    resolve_fill_kind,
    string_width,
)

_next_int_dtype = {
    # the sign of the input stays (numpy sums into int64/uint64 likewise); no
    # 16-bit rungs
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

    def check_type(x: AFillValue, dtype: np.dtype) -> bool:
        try:
            with np.errstate(invalid="ignore"):
                converted = np.array(x).astype(dtype)
                # a numpy scalar compared to a python integer that does not fit
                # raises (numpy 2); such a value does not fit the dtype either
                return bool(converted == x) or (np.ndim(cast(np.generic, x)) == 0 and np.isnan(cast(np.generic, x)))
        except (ValueError, OverflowError):
            return False

    def type_loop(
        x: AFillValue, dtype: np.dtype, dtype_dict: Mapping[str, type], default: type | None = None
    ) -> np.dtype:
        while True:
            try:
                dtype = np.dtype(dtype_dict[dtype.name])
                if check_type(x, dtype):
                    return np.dtype(dtype)
            except KeyError:
                if default is not None:
                    return np.dtype(default)
                raise ValueError(f"Can not determine dtype of {x!r}")

    dtype = np.dtype(dtype)
    if check_type(x, dtype):
        return dtype

    if np.issubdtype(dtype, np.inexact):
        return type_loop(x, dtype, _next_float_dtype)
    # last rung of the ladder: the value fits no integer type - float64, and
    # never float32 (24-bit mantissa is too coarse); numpy itself wraps here
    return type_loop(x, dtype, _next_int_dtype, default=np.float64)


def minimum_dtype_scalar(x: AFillValue, dtype: npt.DTypeLike | None, a: AValue) -> np.dtype:
    if dtype is None:
        dtype = np.dtype(type(a)) if isinstance(a, (int, float, complex)) else a.dtype
    return minimum_dtype(x, dtype)


def scalar_dtype(a: Any) -> np.dtype:
    """The dtype of scalar input data: a python number stands in for its type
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


def _largest_summand(a_dtype: np.dtype) -> int:
    """The largest value a row adds to a sum of integers or flags: the steps
    of the ladder of the sums are counted in it."""
    return 1 if a_dtype.kind == "b" else int(np.iinfo(a_dtype).max)


def resolve_rung_start(func: str, a_dtype: np.dtype, n: int) -> int:
    """The smallest number of values that takes a sum of ``a_dtype`` values
    up the ladder (``resolve_output_dtype``) as far as ``n`` values take it:
    the first count of the rung of ``n`` - fewer values climb less far.  Zero
    where the sum climbs no ladder, and on the first rung."""
    dtype = resolve_output_dtype(None, func, a_dtype, n)
    rungs = [a_dtype]
    while rungs[-1].name in _next_int_dtype:
        rungs.append(np.dtype(_next_int_dtype[rungs[-1].name]))
    # (beyond the widest integer, ``minimum_dtype`` answers float64)
    rungs.append(np.dtype(np.float64))
    if a_dtype.kind not in "iub" or dtype not in rungs[1:]:
        return 0
    below = rungs[rungs.index(dtype) - 1]
    return _largest_summand(below) // _largest_summand(a_dtype) + 1


def check_dtype(
    dtype: npt.DTypeLike | None,
    func_str: str | Callable[..., AScalar],
    a: Any,  # an array of any dtype, or the one python scalar standing for it
    n: int | tuple[int, ...] | None,
) -> np.dtype:
    if is_scalar_input(a):
        check_scalar_input(func_str)
        a_dtype = scalar_dtype(a)
    else:
        a_dtype = a.dtype

    return resolve_output_dtype(dtype, func_str, a_dtype, n)


def resolve_output_dtype(
    dtype: npt.DTypeLike | None,
    func_str: str | Callable[..., AScalar],
    a_dtype: np.dtype,
    n: int | tuple[int, ...] | None,
) -> np.dtype:
    """The dtype resolution of ``check_dtype`` given the input dtype directly
    (``n`` is the number of values, needed by the ``sum`` overflow guesses).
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
        if a_dtype.kind in "iub":
            # summing path arrives with a flat count, one-out-per-in never
            # reaches this branch
            return minimum_dtype(_largest_summand(a_dtype) * cast("int", n), a_dtype)
        # floating, inexact, whatever
        return a_dtype

    if func_str in ("prod", "nanprod", "cumprod", "nancumprod"):
        # no exact rung exists (products grow exponentially); the wide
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


# the signed rung of the ladder that holds every value of an unsigned dtype
# and a negative fill beside them - none holds the values of uint64
_signed_int_dtype = {"uint8": np.int32, "uint16": np.int32, "uint32": np.int64}

# the next wider float of the same kind, for a fill beyond the range of a
# narrower one - real floats stay real
_wider_float_dtype = {"float16": np.float32, "float32": np.float64, "complex64": np.complex128}


def widen_for_fill(func: object, dtype: np.dtype, fill_value: AFillValue) -> np.dtype:
    """The derived dtype of the answer, widened to hold the fill value as well:
    without a dtype of the caller, the answer is derived from the values and
    the fill together, and a fill is never cut - the formula of every
    backend, for every function, the rows a per-row answer fills included.

    Integers that do not hold the fill climb the ladder of the sums
    (``minimum_dtype``): a whole number out of their range takes them to
    wider integers - signed ones for a negative number among unsigned values -
    and a fraction, a nan or an infinity to float64, as does a number no
    integer holds together with the values.  A float fill beyond the range of
    a float dtype takes it to a wider float of its kind; a fill that merely
    rounds stays (``0.1`` in ``float16``).  A flag, a position, a count and
    the collection answer in a dtype of their own kind, and a fill of another
    kind (a complex number for real values, a string) widens nothing: those
    are refused (``fills.check_fill_of_result``), as is a fill beyond the
    widest float.  Asked only of a dtype no caller requested: a requested one
    holds the fill, or the fill is refused.
    """
    fill_kind = resolve_fill_kind(fill_value)
    if (isinstance(func, str) and func in _forced_types) or dtype.kind not in "iufc" or fill_kind is None:
        return dtype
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
    """The fill value as a result of floats or complex numbers holds it: a
    python integer is the float it fills in with - the compiled driver types
    one as an integer of 64 bits and refuses a larger one, and the numpy
    operations ask a nan of it.  Every other fill is handed on as it is.
    """
    if dtype.kind in "fc" and isinstance(fill_value, int) and not isinstance(fill_value, bool):
        return cast("AFillValue", dtype.type(fill_value))
    return fill_value


def widen_strings(a: Any, func: Any, fill_value: Any, dtype: npt.DTypeLike | None) -> Any:
    """The strings in the dtype of the result, where that one is wider.

    The width of a dtype of strings is the one of the longest of them - a fact
    of the data, and no bound a caller chose.  A group is answered with one of
    its strings, so the result has their dtype: a dtype the caller asks for,
    or a fill value that is longer than the strings, widens the values, since
    compiled code writes no string into an array of another width.  A function
    that answers numbers - a count, a position - has nothing to widen, and the
    sort and the topk fill no group.
    """
    if not hands_out_values(func):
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


def minval(fill_value: AFillValue, dtype: np.dtype | None) -> AScalar:
    """The smallest value the dtype of the answer holds (widened to hold the
    fill value); the seed of a reduction and the stand-in of a nan.
    """
    dtype = minimum_dtype(fill_value, dtype)
    if issubclass(dtype.type, np.bool_):
        # a bool has no nan, but the mask value must be one of the dtype
        return cast("AScalar", np.False_)
    if issubclass(dtype.type, np.floating):
        return -np.inf
    if issubclass(dtype.type, np.complexfloating):
        # numpy orders complex values lexicographically, so both parts have
        # to sit at the same end of the order
        return complex(-np.inf, -np.inf)
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).min
    return cast("AScalar", np.finfo(dtype).min)


def maxval(fill_value: AFillValue, dtype: np.dtype | None) -> AScalar:
    """The largest value the dtype of the answer holds - see ``minval``."""
    dtype = minimum_dtype(fill_value, dtype)
    if issubclass(dtype.type, np.bool_):
        # see minval: the mask value has to be one of the dtype
        return cast("AScalar", np.True_)
    if issubclass(dtype.type, np.floating):
        return cast("AScalar", np.inf)
    if issubclass(dtype.type, np.complexfloating):
        # see minval: both parts of the seed at the same end of the order
        return cast("AScalar", complex(np.inf, np.inf))
    if issubclass(dtype.type, np.integer):
        return np.iinfo(dtype).max
    return cast("AScalar", np.finfo(dtype).max)
