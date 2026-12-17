"""What a kernel asks of its input before it runs: the shapes and dtypes, the
fill value, the number of the groups.
"""

import functools
from collections.abc import Callable, Hashable
from typing import Any, cast

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.driver import resolve_dtype_and_fill
from numpy_groupies.dtypes import TEMPORAL_KINDS
from numpy_groupies.inputs import resolve_string_column
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.typing import AFillScalar, AFillValue, AResult, AScalar
from numpy_groupies.validation import (
    ANSWER_OF_LABEL,
    ANSWER_OF_SIZE,
    ANSWER_OUT_OF_RANGE,
    FILL_IS_STRING_OF_ARRAY,
    FILL_NOT_A_STRING,
    FILL_NOT_HELD,
    FILL_OUT_OF_RANGE,
    FILL_STRING_TOO_LONG,
    FILL_WORDS,
    HELD_FILL_KINDS,
    INT64_MAX,
    INT64_MIN,
    INTEGER_KINDS,
    KIND_WORDS,
    LENGTH_MISMATCH,
    NON_INTEGER_GROUP_IDX,
    THE_ANSWER,
    TOO_LARGE_SIZE_PREFIX,
    LossyConversionError,
    OutOfRangeError,
    check_size_fits_memory,
    compose_beyond_memory_message,
    count_group_bytes,
    count_groups,
    count_groups_fitting_memory,
    format_bytes,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
    name_numpy_dtype,
    resolve_float_range,
    resolve_integer_range,
    string_width,
)


def resolve_default_fill(fill_default: AScalar, out_dtype: np.dtype) -> AFillScalar:
    """The default fill of a kernel in ``out_dtype``: a nan for inexact
    answers (in both parts of a complex one), the NaT or the zero of the unit
    for temporal ones, "" for strings, 0 for integers and flags."""
    if out_dtype.kind in TEMPORAL_KINDS:
        if fill_default != fill_default:  # nan
            nat: np.datetime64 | np.timedelta64 = np.int64(NAT_TICK).view(out_dtype)
            return nat
        zero: np.datetime64 | np.timedelta64 = np.int64(0).view(out_dtype)
        return zero
    if fill_default != fill_default:  # nan
        if is_string_dtype(out_dtype):
            # a result of strings holds no nan: the string of nothing
            return ""
        if out_dtype.kind == "c":
            return complex(fill_default, fill_default)
        if out_dtype.kind not in "fc":
            return 0
    return fill_default


# the drivers take two flat 1d arrays of the same length, not empty: integer
# labels and values (numbers, dates, durations or strings)
FLAT_INPUT = "the kernels take flat one-dimensional input"
_SCALAR_INPUT = "the kernels take one value per label - a scalar is not supported"
NUMERIC_VALUES = "the kernels take numeric values"


# the kernel that cannot place a fill: an absent group holds an empty sequence
NO_FILL_REFUSAL = "The {name} kernel has no fill_value - an absent group holds an empty sequence"


def _ndim(x: Any) -> int:
    """The number of dimensions of an argument before its conversion, which
    would make a scalar a one-element array."""
    ndim = getattr(x, "ndim", None)
    if ndim is None:
        return int(np.ndim(x))
    return int(ndim)


def resolve_kernel_inputs(group_idx: Any, a: Any) -> tuple[Any, Any]:
    """The two arrays of a python call of a kernel, contiguous and checked:
    what the typing function refuses by type for jitted code."""
    ndim_group_idx = _ndim(group_idx)
    ndim_a = _ndim(a)
    if ndim_a == 0:
        raise ValueError(_SCALAR_INPUT)
    if ndim_group_idx != 1 or ndim_a != 1:
        raise ValueError(f"{FLAT_INPUT} - use aggregate() for an axis or an indexed group_idx")
    group_idx = np.ascontiguousarray(group_idx)
    a = resolve_string_column(np.ascontiguousarray(a))
    if not is_integer_dtype(group_idx.dtype):
        # the same complaint the python-level call makes about the labels
        raise TypeError(NON_INTEGER_GROUP_IDX)
    if not is_numeric_dtype(a.dtype) and not is_string_dtype(a.dtype) and a.dtype.kind not in TEMPORAL_KINDS:
        raise ValueError(f"{NUMERIC_VALUES}, not {a.dtype}")
    return group_idx, a


def resolve_numpy_dtype(dtype: Any) -> np.dtype | None:
    """The numpy dtype of a numpy or a numba dtype; None for None."""
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return dtype
    return nb.np.numpy_support.as_dtype(dtype)


def is_integer_fill_type(fill_type: Any) -> bool:
    """Whether the numba type of the fill is an integer or a bool, or asks for
    the default: the fill of a position and of a count.  A date or a duration
    is none."""
    if fill_type is None or isinstance(fill_type, (nb.types.NoneType, nb.types.Integer, nb.types.Boolean)):
        return True
    if isinstance(fill_type, nb.types.Omitted):
        return fill_type.value is None
    if isinstance(fill_type, nb.types.Optional):
        return isinstance(fill_type.type, (nb.types.Integer, nb.types.Boolean))
    return False


def resolve_fill_type(fill_type: Any) -> Any:
    """The type of a fill the rules are asked of: the type an optional holds,
    without a literal value."""
    if isinstance(fill_type, nb.types.Optional):
        fill_type = fill_type.type
    return nb.types.unliteral(fill_type)


# the kinds of the numba types of a fill value, as numpy spells them
_FILL_TYPE_KINDS: tuple[tuple[type, str], ...] = (
    (nb.types.Boolean, "b"),
    (nb.types.Float, "f"),
    (nb.types.Complex, "c"),
    (nb.types.UnicodeType, "U"),
    (nb.types.UnicodeCharSeq, "U"),
    (nb.types.Bytes, "S"),
    (nb.types.NPDatetime, "M"),
    (nb.types.NPTimedelta, "m"),
)


def resolve_fill_type_kind(fill_type: Any) -> str | None:
    """The numpy kind of a numba fill type (``validation.resolve_fill_kind``
    of a type); None for a sequence or an array."""
    if isinstance(fill_type, nb.types.Integer):
        return "i" if getattr(fill_type, "signed", True) else "u"
    for numba_type, kind in _FILL_TYPE_KINDS:
        if isinstance(fill_type, numba_type):
            return kind
    return None


def describe_fill_type(fill_type: Any) -> str:
    """What a fill value of a type is, in the words of the complaints."""
    kind = resolve_fill_type_kind(fill_type)
    if kind in FILL_WORDS:
        return FILL_WORDS[kind]
    if kind is not None:
        return f"a {KIND_WORDS[kind]}"
    return "a sequence" if isinstance(fill_type, (nb.types.Array, nb.types.BaseTuple, nb.types.List)) else "a value"


def split_fill_words(template: str, **words: Any) -> tuple[str, str]:
    """The words of a complaint before and after the fill value, for compiled
    code to concatenate around it."""
    head, tail = template.split("{fill!r}")
    return head.format(**words), tail.format(**words)


def resolve_fill_plan(
    func: str, out_dtype: np.dtype, fill_value: AFillValue, requested: bool
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer and the fill as it holds it
    (``driver.resolve_dtype_and_fill``), for ``aggregate()`` and the python
    call of a kernel alike.  Memoized for a hashable fill, keyed with its type
    (``5 == 5.0``, ``1 == True``).
    """
    fill_types: type | tuple[type, ...] = (
        tuple(map(type, fill_value)) if isinstance(fill_value, tuple) else type(fill_value)
    )
    try:
        hash(fill_value)
    except (TypeError, ValueError):
        # a sequence of a fill, a duration of numpy's generic unit (whose hash
        # raises a ValueError, #333): asked without the memo
        return _resolve_fill_plan(func, out_dtype, fill_value, requested)
    return _resolve_fill_plan_cached(func, out_dtype, cast("Hashable", fill_value), fill_types, requested)


@functools.lru_cache(maxsize=256)
def _resolve_fill_plan_cached(
    func: str, out_dtype: np.dtype, fill_value: Hashable, fill_types: type | tuple[type, ...], requested: bool
) -> tuple[np.dtype, AFillValue]:
    # (``fill_types`` is a part of the key alone)
    return _resolve_fill_plan(func, out_dtype, cast("AFillValue", fill_value), requested)


def _resolve_fill_plan(
    func: str, out_dtype: np.dtype, fill_value: AFillValue, requested: bool
) -> tuple[np.dtype, AFillValue]:
    out_dtype, held = resolve_dtype_and_fill(func, out_dtype, fill_value, requested)
    if type(held) is int and held > INT64_MAX:
        # numba would convert an integer beyond int64 to the int64 of a
        # signature compiled before (#317): it is handed over as a uint64
        return out_dtype, np.uint64(held)
    return out_dtype, held


def plan_fill(fill_type: Any, out_dtype: np.dtype) -> tuple[np.dtype, Callable[..., Any], tuple[Any, ...]]:
    """The dtype of the answer, the compiled function that hands the fill to
    the driver, and its plan: the rule of ``resolve_fill_plan`` asked of the
    type of the fill, for an answer of numbers, flags or strings.

    The type decides the widening (a float fill of integers gives float64);
    what depends on the value (a range, the length of a string) is refused at
    run time with an ``OutOfRangeError`` or a ``LossyConversionError``, what
    depends on the type here.
    """
    fill_type = resolve_fill_type(fill_type)
    kind = resolve_fill_type_kind(fill_type)
    if is_string_dtype(out_dtype):
        if isinstance(fill_type, nb.types.UnicodeCharSeq):
            raise TypeError(FILL_IS_STRING_OF_ARRAY)
        if kind != "U":
            raise ValueError(FILL_NOT_A_STRING.format(fill=fill_type))
        width = string_width(out_dtype)
        return out_dtype, fit_string_fill, (width, *split_fill_words(FILL_STRING_TOO_LONG, width=width))
    if kind == "f" and out_dtype.kind in INTEGER_KINDS:
        # a fraction, a nan or an infinity is no integer at all
        out_dtype = np.dtype(np.float64)
    name = name_numpy_dtype(out_dtype)
    if kind is None or kind not in HELD_FILL_KINDS[out_dtype.kind]:
        raise TypeError(FILL_NOT_HELD.format(fill=fill_type, fill_word=describe_fill_type(fill_type), dtype=name))
    fill_dtype = cast("np.dtype", resolve_numpy_dtype(fill_type))
    if out_dtype.kind in "b" + INTEGER_KINDS:
        if kind == "b" or np.can_cast(fill_dtype, out_dtype):
            return out_dtype, take_fill, ()
        low, high = cast("tuple[int, int]", resolve_integer_range(out_dtype))
        words = split_fill_words(FILL_OUT_OF_RANGE, dtype=name, low=low, high=high)
        # (the bounds as compiled code compares them: an int64, and an
        # unsigned fill is never below the lower one)
        return out_dtype, fit_integer_fill, (low, min(high, INT64_MAX), *words)
    if kind in "fc" and np.finfo(fill_dtype).bits > np.finfo(out_dtype).bits:
        # a float64 among float32 values: no float16 reaches compiled code,
        # so the narrower floats are the ones of float32
        low_float, high_float = cast("tuple[np.floating, np.floating]", resolve_float_range(out_dtype))
        message = FILL_OUT_OF_RANGE.format(fill=fill_type, dtype=name, low=str(low_float), high=str(high_float))
        return out_dtype, fit_float32_fill, (message,)
    return out_dtype, take_fill, ()


@njit_stable
def fill_differs(fill_value: Any, forced_fill: float) -> bool:
    """Whether the fill value is the caller's own rather than the forced
    default.  A temporal fill is compared by its tick; a default that is no
    whole number (a nan) equals no date and no duration.
    """
    if isinstance(fill_value, (np.datetime64, np.timedelta64)):
        if forced_fill != forced_fill or forced_fill != int(forced_fill):
            return True
        return bool(np.int64(fill_value) != np.int64(int(forced_fill)))
    return bool(fill_value != forced_fill)


@njit_stable
def check_input_lengths(group_idx: Any, a: Any) -> None:
    """Refuse an ``a`` of another length than ``group_idx`` (a short one would
    be read past its end) - in jitted code; the python call asks in
    ``stub._check_input_lengths``."""
    if len(a) != len(group_idx):
        raise ValueError(LENGTH_MISMATCH)


# the functions ``plan_fill`` picks to hand a fill to the driver, once per
# call, with the plan of the typing function (the bounds and the words)


@njit_stable
def take_fill(fill_value: Any, plan: tuple[()]) -> Any:
    """The fill value of a type the answer holds whatever its value."""
    return fill_value


@njit_stable
def raise_fill_out_of_range(head: str, fill_value: Any, tail: str) -> None:
    """The complaint about an integer fill out of the range of the answer,
    built in a function of its own (see ``raise_too_large_for_size``)."""
    raise OutOfRangeError(head + str(fill_value) + tail)


def fit_integer_fill(fill_value: Any, plan: tuple[int, int, str, str]) -> Any:
    """The integer fill of an answer of integers or flags, refused out of its
    range (``plan``: the bounds and the words).  Implemented by the overload
    below.
    """
    raise NotImplementedError("the overload of fit_integer_fill provides the implementation")


@register_overload(fit_integer_fill)
def _fit_integer_fill_overload(fill_value: Any, plan: Any) -> Callable[..., Any]:
    if resolve_fill_type_kind(resolve_fill_type(fill_value)) == "u":
        # an unsigned fill against the upper bound alone, both unsigned - a
        # comparison with a signed one would be made in float64
        def _fit_unsigned(fill_value: Any, plan: Any) -> Any:
            if fill_value > np.uint64(plan[1]):
                raise_fill_out_of_range(plan[2], fill_value, plan[3])
            return fill_value

        return _fit_unsigned

    def _fit_signed(fill_value: Any, plan: Any) -> Any:
        if fill_value < plan[0] or fill_value > plan[1]:
            raise_fill_out_of_range(plan[2], fill_value, plan[3])
        return fill_value

    return _fit_signed


# an answer written into a narrower integer dtype than it was computed in
# (#318): the running kernels check it at every row, the others in one pass
# after the kernel (``narrow_answers``).  The loop that meets one beyond the
# range raises: a function handed the array would make numba count its
# references for every value (ten times slower)


def write_narrowed(out: npt.NDArray[np.integer], i: int, answer: Any) -> bool:
    """Whether the answer written into ``out[i]`` is beyond the range of a
    narrower integer dtype of ``out``; a plain store answers False.
    Implemented by the overload below.
    """
    raise NotImplementedError("the overload of write_narrowed provides the implementation")


def _narrowed_bounds(answer_type: Any, out_type: Any) -> tuple[np.integer, np.integer, bool, bool] | None:
    """The bounds of the narrower dtype of ``out`` in the type of the answer
    and whether each end can be passed; None where nothing is narrowed."""
    if not isinstance(answer_type, nb.types.Integer) or not isinstance(out_type, nb.types.Integer):
        return None
    answer_dtype = cast("np.dtype", resolve_numpy_dtype(answer_type))
    narrow_dtype = cast("np.dtype", resolve_numpy_dtype(out_type))
    if np.can_cast(answer_dtype, narrow_dtype):
        return None
    low, high = cast("tuple[int, int]", resolve_integer_range(narrow_dtype))
    answer_low, answer_high = cast("tuple[int, int]", resolve_integer_range(answer_dtype))
    # (the bounds in the type of the answer, compared without a float)
    return (
        answer_dtype.type(max(low, answer_low)),
        answer_dtype.type(min(high, answer_high)),
        low > answer_low,
        high < answer_high,
    )


@register_overload(write_narrowed, inline="always")
def _write_narrowed_overload(out: Any, i: Any, answer: Any) -> Callable[..., bool]:
    bounds = _narrowed_bounds(answer, out.dtype)
    if bounds is None:

        def _store(out: Any, i: Any, answer: Any) -> bool:
            out[i] = answer
            return False

        return _store

    low, high, is_low_checked, is_high_checked = bounds

    def _store_checked(out: Any, i: Any, answer: Any) -> bool:
        out[i] = answer
        # (no short circuit: a branch per answer keeps the loop of a pass
        # from being vectorized)
        is_beyond: bool = (is_high_checked & (answer > high)) | (is_low_checked & (answer < low))
        return is_beyond

    return _store_checked


def raise_answer_out_of_range(out: npt.NDArray[np.integer], answer: Any) -> None:
    """Raise the complaint about an answer beyond the range of the narrower
    integer dtype of ``out``.  Implemented by the overload below."""
    raise NotImplementedError("the overload of raise_answer_out_of_range provides the implementation")


@register_overload(raise_answer_out_of_range)
def _raise_answer_out_of_range_overload(out: Any, answer: Any) -> Callable[..., None]:
    if _narrowed_bounds(answer, out.dtype) is None:
        # (no answer is beyond a dtype that holds every answer: the caller
        # never reaches this)
        def _hold(out: Any, answer: Any) -> None:
            pass

        return _hold

    narrow_dtype = cast("np.dtype", resolve_numpy_dtype(out.dtype))
    low, high = cast("tuple[int, int]", resolve_integer_range(narrow_dtype))
    head, tail = ANSWER_OUT_OF_RANGE.format(
        answer="{answer}", dtype=name_numpy_dtype(narrow_dtype), low=low, high=high
    ).split("{answer}")
    answer_type: Any = answer
    if answer_type.signed and answer_type.bitwidth == 64:
        # numba's str() negates int64-min internally and fails to size the
        # string - that one value is spelled out
        def _raise_int64(out: Any, answer: Any) -> None:
            text = "-9223372036854775808" if answer == INT64_MIN else str(answer)
            raise OutOfRangeError(head + text + tail)

        return _raise_int64

    def _raise(out: Any, answer: Any) -> None:
        raise OutOfRangeError(head + str(answer) + tail)

    return _raise


@njit_stable
def _write_narrowed_answers(out: npt.NDArray[np.integer], answers: npt.NDArray[np.integer]) -> None:
    """Write the answers into the narrower dtype of ``out`` and refuse the
    first beyond its range, looked for only where one is (a branch per answer
    keeps the loop from vectorizing)."""
    is_beyond = False
    for i in range(answers.shape[0]):
        is_beyond |= write_narrowed(out, i, answers[i])
    if is_beyond:
        for i in range(answers.shape[0]):
            if write_narrowed(out, i, answers[i]):
                raise_answer_out_of_range(out, answers[i])


def narrow_answers(answers: AResult, requested: np.dtype) -> AResult:
    """The answers in the narrower integer dtype the caller asked for, range
    checked in one compiled pass."""
    integers = cast("npt.NDArray[np.integer]", answers)
    out = np.empty_like(integers, dtype=requested)
    _write_narrowed_answers(out.reshape(-1, order="A"), integers.reshape(-1, order="A"))
    return cast("AResult", out)


@njit_stable
def _is_beyond_float32(part: float) -> bool:
    """Whether a finite float turns into an infinity in float32
    (``validation.is_beyond_float_range``)."""
    return bool(part == part and not np.isinf(part) and np.isinf(np.float32(part)))


@njit_stable
def fit_float32_fill(fill_value: Any, plan: tuple[str]) -> Any:
    """The float fill value of an answer of float32 or complex64, refused
    beyond the range of its finite values - ``plan`` holds the complaint."""
    if _is_beyond_float32(fill_value.real) or _is_beyond_float32(fill_value.imag):
        raise OutOfRangeError(plan[0])
    return fill_value


@njit_stable
def raise_fill_string_too_long(head: str, fill_value: str, tail: str) -> None:
    """Raise the complaint about a fill longer than the strings of the answer,
    quoted as ``repr`` quotes a plain string."""
    raise LossyConversionError(head + "'" + fill_value + "'" + tail)


@njit_stable
def fit_string_fill(fill_value: str, plan: tuple[int, str, str]) -> str:
    """The string fill of an answer of strings, refused where it is longer
    than they are."""
    if len(fill_value) > plan[0]:
        raise_fill_string_too_long(plan[1], fill_value, plan[2])
    return fill_value


@functools.cache
def resolve_array_type(dtype: np.dtype) -> nb.types.Type:
    """The numba type of a contiguous 1d array of ``dtype``, through which
    the python call asks the dtype rules too.  Cached: ``typeof`` costs a
    dozen microseconds.
    """
    return cast("nb.types.Type", nb.typeof(np.empty(0, dtype=dtype)))


@njit_stable
def raise_too_large_for_size(n_groups: int) -> None:
    """Raise the complaint about a ``size`` that is too small; a function of
    its own, since the string machinery inlined cost the hot loops ~15%."""
    raise ValueError(TOO_LARGE_SIZE_PREFIX + str(n_groups))


# (strict=False: the annotations of the python function are strings, which numba compares with these)
@register_overload(format_bytes, strict=False)
def _format_bytes_overload(n_bytes: Any) -> Callable[..., str]:
    """``validation.format_bytes`` in compiled code: the python function itself, compiled."""
    return format_bytes


@register_overload(compose_beyond_memory_message, strict=False)
def _compose_beyond_memory_message_overload(cause: Any, n_bytes: Any) -> Callable[..., str]:
    """``validation.compose_beyond_memory_message`` in compiled code: the python function itself, compiled."""
    return compose_beyond_memory_message


@register_overload(count_groups_fitting_memory, strict=False)
def _count_groups_fitting_memory_overload(itemsize: Any, cells: Any = 1) -> Callable[..., int]:
    """``validation.count_groups_fitting_memory`` in compiled code: the python function itself, compiled."""
    return count_groups_fitting_memory


@register_overload(count_group_bytes, strict=False)
def _count_group_bytes_overload(itemsize: Any, cells: Any = 1) -> Callable[..., float]:
    """``validation.count_group_bytes`` in compiled code: the python function itself, compiled."""
    return count_group_bytes


@njit_stable
def raise_label_beyond_memory(largest: int, group_bytes: float) -> None:
    """Raise the complaint about a label whose answer of ``group_bytes`` a group takes more than the
    memory, as ``validation.count_groups``; a function of its own, like ``raise_too_large_for_size``."""
    # (one past the label in floats: one past the largest uint64 is no integer of compiled code)
    n_bytes = (float(largest) + 1.0) * group_bytes
    raise OutOfRangeError(compose_beyond_memory_message(ANSWER_OF_LABEL + str(largest) + THE_ANSWER, n_bytes))


@njit_stable
def raise_size_beyond_memory(group_idx: npt.NDArray[np.integer], size: int, group_bytes: float) -> None:
    """Raise the complaint about a size whose answer of ``group_bytes`` a group takes more than the memory,
    as ``validation.check_size_fits_memory``: a label beyond the size is the complaint first."""
    if count_groups(group_idx) > size:
        raise_too_large_for_size(size)
    raise OutOfRangeError(
        compose_beyond_memory_message(ANSWER_OF_SIZE + str(size) + THE_ANSWER, float(size) * group_bytes)
    )


def _answer_itemsize(dtype: Any) -> int:
    """The bytes of an element of the answer, of the numba type of its dtype argument (a dtype or a
    scalar class)."""
    scalar = dtype.dtype if isinstance(dtype, nb.types.DType) else dtype.instance_type
    return max(cast(np.dtype, resolve_numpy_dtype(scalar)).itemsize, 1)


@register_overload(check_size_fits_memory)
def _check_size_fits_memory_overload(group_idx: Any, size: Any, dtype: Any, cells: Any = 1) -> Callable[..., None]:
    """``validation.check_size_fits_memory`` in compiled code; the bytes of an element of the dtype are known
    when it is compiled, the cells of a group (the ``k`` of a topk) when it runs."""
    itemsize = _answer_itemsize(dtype)

    def check(group_idx: Any, size: Any, dtype: Any, cells: Any = 1) -> None:
        if size > count_groups_fitting_memory(itemsize, cells):
            raise_size_beyond_memory(group_idx, size, count_group_bytes(itemsize, cells))

    return check


@register_overload(count_groups, inline="always")
def _count_groups_overload(group_idx: Any, dtype: Any = None, cells: Any = 1) -> Callable[..., int]:
    """``validation.count_groups`` in compiled code; inlined, so a parallel
    caller spreads the scan over the threads.

    With the dtype of the answer, the largest label is compared with the
    largest one an answer of that dtype (and ``cells`` values a group) may
    hold, in the dtype of the labels: before the count is read as an int64,
    which a label of uint64 beyond int64 would wrap (and a comparison of a
    uint64 with an int64 is one of floats).
    """
    if dtype is None or isinstance(dtype, (nb.types.NoneType, nb.types.Omitted)):

        def count(group_idx: Any, dtype: Any = None, cells: Any = 1) -> int:
            # (empty labels are no group, and np.max has no identity)
            if group_idx.size == 0:
                return 0
            n_groups: int = max(np.max(group_idx) + 1, 0)
            return n_groups

        return count

    itemsize = _answer_itemsize(dtype)
    if group_idx.dtype == nb.types.uint64:

        def count_uint64(group_idx: Any, dtype: Any = None, cells: Any = 1) -> int:
            if group_idx.size == 0:
                return 0
            largest = np.max(group_idx)
            if largest > np.uint64(count_groups_fitting_memory(itemsize, cells) - 1):
                raise_label_beyond_memory(largest, count_group_bytes(itemsize, cells))
            n_groups: int = int(largest) + 1
            return n_groups

        return count_uint64

    def count_checked(group_idx: Any, dtype: Any = None, cells: Any = 1) -> int:
        if group_idx.size == 0:
            return 0
        largest = np.max(group_idx)
        if largest > count_groups_fitting_memory(itemsize, cells) - 1:
            raise_label_beyond_memory(int(largest), count_group_bytes(itemsize, cells))
        n_groups: int = max(int(largest) + 1, 0)
        return n_groups

    return count_checked


@njit_stable
def checked_max_groups(group_idx: npt.NDArray[np.integer], n_groups_requested: int, out_dtype: np.dtype) -> int:
    """``n_groups`` with every index known to be below it: the counted one,
    or the requested one where it is no smaller.  The scan is taken in any
    case, for the loops that check only the sign of an index (first, last,
    the arg reductions).  An answer of ``out_dtype`` beyond the memory of
    the machine is refused (``validation.check_result_fits_memory``).
    """
    if n_groups_requested < 0:
        n_groups: int = count_groups(group_idx, out_dtype)
        return n_groups
    check_size_fits_memory(group_idx, n_groups_requested, out_dtype)
    # a requested number may be larger than the largest index, never smaller
    if count_groups(group_idx) > n_groups_requested:
        raise_too_large_for_size(n_groups_requested)
    return n_groups_requested


@njit_stable
def resolve_max_groups(
    group_idx: npt.NDArray[np.integer], n_groups_requested: int, out_dtype: np.dtype, cells: int = 1
) -> int:
    """``n_groups``: the requested one, or the counted one where none is
    requested (-1).  A requested number that is too small is refused by the
    bounds check of the kernel; an answer of ``cells`` values of ``out_dtype``
    a group beyond the memory of the machine is refused
    (``validation.check_result_fits_memory``).
    """
    if n_groups_requested >= 0:
        check_size_fits_memory(group_idx, n_groups_requested, out_dtype, cells)
        return n_groups_requested
    n_groups_counted: int = count_groups(group_idx, out_dtype, cells)
    return n_groups_counted
