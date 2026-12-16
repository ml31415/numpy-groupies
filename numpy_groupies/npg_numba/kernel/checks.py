"""What a kernel asks of its input before it runs: the shapes and dtypes, the
fill value, the number of the groups.
"""

import functools
from collections.abc import Callable, Hashable
from typing import Any, cast

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    TEMPORAL_KINDS,
    resolve_held_fill,
    widen_for_fill,
)
from numpy_groupies.fills import resolve_fill_value, resolve_result_fill_value
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.typing import AFillScalar, AFillValue, AResult, AScalar
from numpy_groupies.validation import (
    ANSWER_OUT_OF_RANGE,
    EMPTY_GROUP_IDX,
    FILL_IS_STRING_OF_ARRAY,
    FILL_NOT_A_STRING,
    FILL_NOT_HELD,
    FILL_OUT_OF_RANGE,
    FILL_STRING_TOO_LONG,
    FILL_WORDS,
    HELD_FILL_KINDS,
    INT64_MIN,
    INTEGER_KINDS,
    KIND_WORDS,
    LENGTH_MISMATCH,
    NON_INTEGER_GROUP_IDX,
    OBJECT_COLUMN_NOT_FOR_NUMBA,
    STRINGS_NOT_COMPILED,
    TOO_LARGE_SIZE_PREFIX,
    LossyConversionError,
    OutOfRangeError,
    check_string_function,
    count_groups,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
    name_numpy_dtype,
    resolve_float_range,
    resolve_integer_range,
    string_width,
)

# the largest tick and the largest bound compiled code compares an integer with
INT64_MAX = int(np.iinfo(np.int64).max)


def resolve_default_fill(fill_default: AScalar, out_dtype: np.dtype) -> AFillScalar:
    """The njit-kernel twin of the DEFAULT_FILL_VALUE resolution: a nan default
    only fits inexact outputs (a complex output needs the nan in both parts),
    a temporal output takes its unit's zero or NaT as the scalar (an int cannot
    be written into a temporal array), integer and bool fall back to 0."""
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


# What the drivers of this package are written for: two flat 1d arrays, of
# integer labels and of values - numbers, dates, durations or strings - of the
# same length and not empty.
# Shape and dtype are what a type knows - jitted code is answered by the
# typing function of the kernel, a python call by its body, and the two value
# checks go into both entry points (see ``make_stub``).  ``aggregate()`` is
# the entry point that knows an axis, an indexed ``group_idx`` and a single
# value repeated over every label, and it validates all of that in
# ``numpy_groupies.inputs.validate_input`` before a driver sees anything.  The
# words of the complaints live in ``numpy_groupies.validation`` - python call
# and kernels say the same things about the same faults.
FLAT_INPUT = "the kernels take flat one-dimensional input"
_SCALAR_INPUT = "the kernels take one value per label - a scalar is not supported"
NUMERIC_VALUES = "the kernels take numeric values"


# what only the kernel of an operation that cannot place a fill value has to
# say - the collecting one, whose absent group holds an empty sequence
NO_FILL_REFUSAL = "The {name} kernel has no fill_value - an absent group holds an empty sequence"


def _ndim(x: Any) -> int:
    """The number of dimensions of an argument, before it is converted - the
    conversion would promote a scalar to a one-element array and mask the
    right complaint."""
    ndim = getattr(x, "ndim", None)
    if ndim is None:
        return int(np.ndim(x))
    return int(ndim)


def kernel_inputs(group_idx: Any, a: Any) -> tuple[Any, Any]:
    """The two arrays of a python call of a kernel, contiguous and checked.

    What the typing function answers for jitted code by type - a shape it can
    see, a dtype it can name - the python call answers here, where the arrays
    are values again and it can name the entry point that knows an axis.
    """
    ndim_group_idx = _ndim(group_idx)
    ndim_a = _ndim(a)
    if ndim_a == 0:
        raise ValueError(_SCALAR_INPUT)
    if ndim_group_idx != 1 or ndim_a != 1:
        raise ValueError(f"{FLAT_INPUT} - use aggregate() for an axis or an indexed group_idx")
    group_idx = np.ascontiguousarray(group_idx)
    a = np.ascontiguousarray(a)
    if not is_integer_dtype(group_idx.dtype):
        # the same complaint the python-level call makes about the labels
        raise TypeError(NON_INTEGER_GROUP_IDX)
    if a.dtype.kind == "O":
        # the compiled driver has no dtype for the values of an object column
        # - the complaint is the one of the package and not the TypingError
        # of the compiler behind it
        raise TypeError(OBJECT_COLUMN_NOT_FOR_NUMBA)
    if not is_numeric_dtype(a.dtype) and not is_string_dtype(a.dtype) and a.dtype.kind not in TEMPORAL_KINDS:
        raise ValueError(f"{NUMERIC_VALUES}, not {a.dtype}")
    return group_idx, a


def numpy_dtype(dtype: Any) -> np.dtype | None:
    """The numpy dtype of a dtype of either world (numba translates its element
    types, and the ``numpy_groupies.validation`` predicates ask the translated
    one)."""
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return dtype
    return nb.np.numpy_support.as_dtype(dtype)


def fill_type_is_integer(fill_type: Any) -> bool:
    """Whether the type of the fill value is an integer or a bool, or asks for
    the default - the fill of a position and of a count, as compiled code sees
    it.  A date and a duration are no integers here (numba keeps them apart)."""
    if fill_type is None or isinstance(fill_type, (nb.types.NoneType, nb.types.Integer, nb.types.Boolean)):
        return True
    if isinstance(fill_type, nb.types.Omitted):
        return fill_type.value is None
    if isinstance(fill_type, nb.types.Optional):
        return isinstance(fill_type.type, (nb.types.Integer, nb.types.Boolean))
    return False


def resolve_fill_type(fill_type: Any) -> Any:
    """The type of a fill value the rules are asked of: the type an optional
    one holds where it holds one, without the literal value numba may know."""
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
    """The kind of a fill value as numpy spells it, of its numba type alone -
    the twin of ``validation.resolve_fill_kind`` - ``None`` for a type that
    is no scalar (a sequence, an array)."""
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
    """The words of a complaint before and after the fill value: compiled code
    writes an integer or a string by concatenation, and the words are those of
    the python call."""
    head, tail = template.split("{fill!r}")
    return head.format(**words), tail.format(**words)


def resolve_fill_plan(
    func: str, out_dtype: np.dtype, fill_value: AFillValue, requested: bool
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer and the fill value as it holds it - the one check
    of a fill of the numba backend, asked by ``aggregate()`` and by the python
    call of a kernel alike: the default of the function resolved, the derived
    dtype widened for the fill where no dtype was requested
    (``dtypes.widen_for_fill``) and the rule of ``validation`` asked of the two
    (``fills.resolve_result_fill_value``).  A fill is never cut.

    Memoized for a hashable fill (a refusal is not, and is raised anew); its
    type is part of the key, as ``5 == 5.0`` and ``1 == True``.  The memo is
    the one of the python call of a kernel and of the slow path of
    ``aggregate()``; the fast path of ``aggregate()`` memoizes the dtype of
    the values with it (``dispatching._dtype_fill_plan``), which this one
    does not know.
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
    resolved = resolve_fill_value(func, fill_value, out_dtype)
    if not requested:
        out_dtype = widen_for_fill(func, out_dtype, resolved)
    resolve_result_fill_value(resolved, out_dtype, func=func, requested=requested)
    held = resolve_held_fill(out_dtype, resolved)
    if type(held) is int and held > INT64_MAX:
        # numba types a python integer by its size, and converts one beyond
        # int64 to the int64 of a signature compiled for a smaller fill before,
        # which it cannot (#317): it is handed over as the uint64 it is, the
        # one dtype whose answer holds it
        return out_dtype, np.uint64(held)
    return out_dtype, held


def plan_fill(fill_type: Any, out_dtype: np.dtype) -> tuple[np.dtype, Callable[..., Any], tuple[Any, ...]]:
    """The rule of ``resolve_fill_plan`` for a result of numbers, flags or
    strings, asked of the type of the fill by the typing function of a kernel:
    the dtype of the answer, the compiled function that hands the fill to the
    driver and the plan it takes.

    A kernel takes no dtype, so the answer widens by the type of the fill: a
    float fill of integers gives float64, whatever its value.  What depends on
    the value - an integer or a float beyond the range of the answer, a string
    longer than the strings of the values - is asked at run time and refused,
    with an ``OutOfRangeError`` and a ``LossyConversionError``: the answer
    cannot widen for a value compiled code meets after its type is fixed.  What depends on the type alone is refused
    here, in the words of the python call - with the type where the value
    would stand.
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
    fill_dtype = cast("np.dtype", numpy_dtype(fill_type))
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
    """Whether the fill value is the caller's own rather than the forced default.

    A temporal fill is compared by its tick, since numba knows no comparison of
    a temporal scalar with a number.  The comparison asks no unit question: the
    zero this decision is given is the zero of the unit as well as the number
    zero, and a default that is no whole number - the nan of the operations
    that fill with nan - is no tick at all, so no date and no duration is ever
    equal to it.  What differs, the NaT included, is the caller's own and
    belongs into the groups the loop never touched.  The isinstance is dead
    code for the numeric dtypes.
    """
    if isinstance(fill_value, (np.datetime64, np.timedelta64)):
        if forced_fill != forced_fill or forced_fill != int(forced_fill):
            return True
        return bool(np.int64(fill_value) != np.int64(int(forced_fill)))
    return bool(fill_value != forced_fill)


# the kernels that hash their values: no hash of a string is compiled, and
# ``aggregate()`` hands a column of them to the numpy implementation
KERNELS_WITHOUT_STRINGS = ("nunique", "mode")


def check_string_kernel(name: str) -> None:
    """Refuse a kernel that does not take a column of strings: the functions
    that compute with their values, and the ones not compiled for strings."""
    check_string_function(name)
    if name.removeprefix("nan") in KERNELS_WITHOUT_STRINGS:
        raise TypeError(STRINGS_NOT_COMPILED.format(func=name))


def is_compiled_for(dtype: np.dtype | None) -> bool:
    """Whether the kernels of ``KERNELS_WITHOUT_STRINGS`` take the dtype."""
    return not is_string_dtype(dtype)


@njit_stable
def require_inputs(group_idx: Any, a: Any) -> None:
    """The two value checks a call of a kernel cannot be trusted to skip: an
    empty ``group_idx`` leaves the driver nothing to reduce, and a short ``a``
    has it read past the end of the array, which numba never catches.  The
    python call asks the same two questions in ``_python_prologue``."""
    if len(group_idx) == 0:
        raise ValueError(EMPTY_GROUP_IDX)
    if len(a) != len(group_idx):
        raise ValueError(LENGTH_MISMATCH)


# What compiled code does with a fill value the typing function let through:
# one of the functions below, picked by ``plan_fill`` for the type of the fill,
# hands it to the driver - once per call, outside the loops - with the plan
# the typing function resolved, the bounds and the words of the complaint.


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
    """The integer fill value of an answer of integers or flags, refused out of
    the range of the answer - ``plan`` holds its bounds and the words before
    and after the fill.  The function itself is never called - jitted code
    reaches the implementation of the overload below.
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


# What compiled code does with an answer it writes into a narrower integer
# dtype than the one it computed it in (#318): one store, and the answer
# checked against the range of the narrower dtype - the running kernels at the
# write of every row (``build.build_kernel``), the answers of the groups in one
# pass after the kernel (``narrow_answers``).  The first answer beyond it is
# refused in the words of ``validation.ANSWER_OUT_OF_RANGE``, by the loop that
# met it: raised in a function handed the array, the check would make numba
# count the references of the array for every value (measured ten times
# slower).


def write_narrowed(out: npt.NDArray[np.integer], i: int, answer: Any) -> bool:
    """Write an answer into ``out[i]`` and tell whether it is beyond the range
    of the dtype of ``out`` - checked where that one is a narrower integer
    dtype than the one of the answer (#318), a plain store answering False
    everywhere else, decided when the caller is compiled.  The function
    itself is never called - jitted code reaches the implementation of the
    overload below.
    """
    raise NotImplementedError("the overload of write_narrowed provides the implementation")


def _narrowed_bounds(answer_type: Any, out_type: Any) -> tuple[np.integer, np.integer, bool, bool] | None:
    """The bounds of the narrower dtype of ``out`` in the type of the answer,
    and whether each end can be passed at all - None where nothing is
    narrowed: no integers, or a dtype that holds every answer."""
    if not isinstance(answer_type, nb.types.Integer) or not isinstance(out_type, nb.types.Integer):
        return None
    answer_dtype = cast("np.dtype", numpy_dtype(answer_type))
    narrow_dtype = cast("np.dtype", numpy_dtype(out_type))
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
    """The complaint about an answer beyond the range of the narrower integer
    dtype of ``out`` - replaced per dtype by the overload below, whose words
    are formatted while the caller is compiled."""
    raise NotImplementedError("the overload of raise_answer_out_of_range provides the implementation")


@register_overload(raise_answer_out_of_range)
def _raise_answer_out_of_range_overload(out: Any, answer: Any) -> Callable[..., None]:
    if _narrowed_bounds(answer, out.dtype) is None:
        # (no answer is beyond a dtype that holds every answer: the caller
        # never reaches this)
        def _hold(out: Any, answer: Any) -> None:
            pass

        return _hold

    narrow_dtype = cast("np.dtype", numpy_dtype(out.dtype))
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
    """The answers written into the narrower dtype of ``out``, one after
    another, the first beyond its range refused (``write_narrowed``) - asked
    of every answer at once, and looked for where one is: a branch per
    answer keeps the loop from being vectorized (measured three times
    slower)."""
    is_beyond = False
    for i in range(answers.shape[0]):
        is_beyond |= write_narrowed(out, i, answers[i])
    if is_beyond:
        for i in range(answers.shape[0]):
            if write_narrowed(out, i, answers[i]):
                raise_answer_out_of_range(out, answers[i])


def narrow_answers(answers: AResult, requested: np.dtype) -> AResult:
    """The answers of a call computed in the derived dtype, in the narrower
    integer dtype the caller asked for - one compiled pass that checks the
    range and writes (#318), in the order of the memory of the answers, which
    the operation wrote them in.  The answers of an operation that writes
    into the narrower dtype itself (``KernelHandle.narrows_at_write``) never
    come through here."""
    integers = cast("npt.NDArray[np.integer]", answers)
    out = np.empty_like(integers, dtype=requested)
    _write_narrowed_answers(out.reshape(-1, order="A"), integers.reshape(-1, order="A"))
    return cast("AResult", out)


@njit_stable
def _is_beyond_float32(part: float) -> bool:
    """Whether a finite float turns into an infinity in float32 - the compiled
    twin of ``validation.is_beyond_float_range``."""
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
    """The complaint about a fill longer than the strings of the answer, in a
    function of its own (see ``raise_too_large_for_size``).  The fill is
    quoted as the ``repr`` of the python words quotes a plain string - one
    with a quote, a backslash or a control character in it is written as it
    is."""
    raise LossyConversionError(head + "'" + fill_value + "'" + tail)


@njit_stable
def fit_string_fill(fill_value: str, plan: tuple[int, str, str]) -> str:
    """The string fill of an answer of strings, refused where it is longer than
    they are - the width of the answer is fixed with its type, and compiled
    code writes no longer string into it (#268)."""
    if len(fill_value) > plan[0]:
        raise_fill_string_too_long(plan[1], fill_value, plan[2])
    return fill_value


@functools.cache
def array_type(dtype: np.dtype) -> nb.types.Type:
    """The numba type of a contiguous 1d array of *dtype*.

    The dtype rules are read through this type from the python call too, so the
    two calls of one kernel cannot disagree about the output dtype.  One type
    per dtype is enough, and cached - ``typeof`` of an array costs a dozen
    microseconds, more than the whole call of a small kernel.
    """
    return cast("nb.types.Type", nb.typeof(np.empty(0, dtype=dtype)))


@njit_stable
def raise_too_large_for_size(n_groups: int) -> None:
    """The complaint of an explicit number of the groups (the ``size`` of the
    call) that is too small.

    Built in a function of its own: the numba string machinery inlined into
    the caller cost the hot loops of every operation ~15% - more than the
    size in the message is worth.
    """
    raise ValueError(TOO_LARGE_SIZE_PREFIX + str(n_groups))


@register_overload(count_groups, inline="always")
def _count_groups_overload(group_idx: Any) -> Callable[..., int]:
    """``validation.count_groups`` in compiled code, where the labels are an
    array: one past the largest label, none where every label is negative.

    Inlined into its caller: in a parallel function the compiler spreads the
    scan of the labels over the threads (5 million labels: 0.5 ms against
    1.5 ms), which a call of a function of its own would keep sequential.
    """

    def count(group_idx: Any) -> int:
        n_groups: int = max(np.max(group_idx) + 1, 0)
        return n_groups

    return count


@njit_stable
def checked_max_groups(group_idx: npt.NDArray[np.integer], n_groups_requested: int) -> int:
    """The number of the groups of one aggregation (``n_groups``), with every
    index known to be below it: ``n_groups_counted``, one past the largest
    index, or ``n_groups_requested`` where one is requested (-1: none) and it
    is no smaller.

    The scan for the largest index is taken in any case.  It is for the scans
    that check no more than the sign of an index themselves - the first, the
    last and the arg-reductions: a check of the upper end in their loop
    measured 0.04 ms per half a million values, this scan 0.06 ms, and a
    loop that checks would pay for both where no number is requested.
    """
    n_groups_counted: int = count_groups(group_idx)
    if n_groups_requested < 0:
        return n_groups_counted
    # a requested number may be larger than the largest index, never smaller
    if n_groups_counted > n_groups_requested:
        raise_too_large_for_size(n_groups_requested)
    return n_groups_requested


@njit_stable
def resolve_max_groups(group_idx: npt.NDArray[np.integer], n_groups_requested: int) -> int:
    """The number of the groups of one aggregation (``n_groups``):
    ``n_groups_requested``, or ``n_groups_counted`` - one past the largest
    group index - where none is requested (-1).

    The scan of the indices for their largest is a pass over all of them
    (3ms per ten million indices), so it is only worth its price when the
    number is not known yet.  A requested number that is too small is not
    complained about here: the kernel knows the number and keeps the bounds
    check of the indices - the complaint comes from there.
    """
    if n_groups_requested >= 0:
        return n_groups_requested
    n_groups_counted: int = count_groups(group_idx)
    return n_groups_counted
