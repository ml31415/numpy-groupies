"""What the kernels refuse: the input their drivers were not written for, in the
same words from python and from jitted code.
"""

import re
from functools import cache

import numba as nb
import numpy as np
import pytest

from numpy_groupies import LossyConversionError, OutOfRangeError, aggregate, npg_numba
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.tests.kernels.helpers import BOOL_A, FLOAT_A, GROUP_IDX, INT_A
from numpy_groupies.validation import (
    EMPTY_GROUP_IDX,
    FILL_NOT_COUNT,
    FILL_NOT_POSITION,
    LENGTH_MISMATCH,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    TOO_LARGE_FOR_SIZE,
)

# the kernels of ``make_stub``, which is where the input checks are written - as
# many of the tests below ask them all.  ``step_count`` and ``step_indices`` are
# jitted functions with a signature of their own, ``unpack`` and ``unpack_into``
# gather a result back onto the input, ``aggregate`` is the python-level
# dispatcher of the module and ``to_labels`` and ``factorize`` label the values
# into the group labels the kernels take: none of them is such an entry point
_ALL_KERNELS = [
    name
    for name in npg_numba.__all__
    if name
    not in (
        "aggregate",
        "factorize",
        "step_count",
        "step_indices",
        "to_labels",
        "unpack",
        "unpack_into",
    )
]


# The input checks of a kernel are written in one place - the stub of the
# operation, which every kernel has - so the faults of every kernel are the
# faults of one of them.  The tests below therefore ask a representative set
# of the kernels, one of every family: the plain reduction, its nan variant,
# the order statistic, the sort, a function with an argument of its own (the
# quantile, the variance and the trapezoid - one per builder of a variant),
# the cumulative one, the collecting one, the count of the distinct values
# and the arg reduction.
#
# Every kernel of the backend is asked once whether it refuses the empty
# labels - the smoke test of the whole family, which a new kernel joins
# without anyone adding it to a list.
_FAULT_KERNELS = [
    "sum",
    "nansum",
    "median",
    "sort",
    "quantile",
    "var",
    "trapezoid",
    "cumsum",
    "array",
    "nunique",
    "argmax",
]


def _make_jitted_caller(kernel, name):
    """A jitted caller of one kernel, with the name the kernel has.

    A caller that reaches a kernel from jitted code is a dispatcher of its
    own and compiles the first time it is called, so the callers are built
    once per kernel and shared by the tests - per test, every test would
    compile its own copy of the very same wrapper, the most expensive thing
    the suite does.  Every caller carries the name of the kernel it calls:
    two callers that differ only in their closure share the symbol numba
    mangles their code into, and one of them may bind the calls of the
    other - the same types and the wrong kernel.
    """

    def caller(group_idx, values, size):
        return kernel(group_idx, values, size=size, fill_value=None)

    caller.__qualname__ = caller.__name__ = name
    return njit_stable(caller)


def test_collecting_kernel_refuses_fill_value():
    """The collecting kernel cannot place a fill value.

    An absent group holds an empty sequence, and the driver cannot put
    anything else there - so the kernel says so instead of ignoring the
    argument, as no other kernel does.
    """

    @njit_stable
    def caller(group_idx, a, fill_value):
        return npg_numba.array(group_idx, a, -1, fill_value)

    with pytest.raises(nb.TypingError, match="has no fill_value"):
        caller(GROUP_IDX, FLOAT_A, 7.0)


def test_pure_python_call_refuses_fill_value_as_jitted_code_does():
    """The refusal of the collecting kernel is the same sentence in both worlds.

    Jitted code is answered with a typing error, a python call with the plain
    ValueError of its own world - but with the words of the same complaint.
    """
    with pytest.raises(ValueError, match="has no fill_value"):
        npg_numba.array(GROUP_IDX, FLOAT_A, -1, 7.0)


# the three ways a caller reaches a kernel: as a python call, from jitted code,
# and through the python-level aggregate() that shares the driver with them.
# The input checks run once per call in each of them - at the entry point of the
# kernel for the first two (the body of the stub and the implementation of its
# overload), in numpy_groupies.inputs.validate_input for the third - and no call ever runs
# them twice, which is what the fast path of the wrapper exists to avoid.  Each
# style is a function of the kernel it is asked of: a kernel is an overload, and
# an overload cannot be passed into jitted code as an argument.
@cache
def _styles(kernel_name):
    """The three ways a caller reaches the kernel of ``kernel_name``.

    The three of them are built once per kernel and shared by the tests: the
    jitted one is a dispatcher of its own, and a dispatcher compiles the first
    time it is called - built per test, every test would compile its own copy
    of the very same wrapper.
    """
    kernel = getattr(npg_numba, kernel_name)

    def call_python(group_idx, values, size):
        return kernel(group_idx, values, size=size, fill_value=None)

    call_jitted = _make_jitted_caller(kernel, name=f"call_jitted_{kernel_name}")

    def call_aggregate(group_idx, values, size):
        return aggregate(group_idx, values, func=kernel_name, size=size)

    return [call_python, call_jitted, call_aggregate]


_SAME_WORDS = [
    # (group_idx, values, size, the words of the kernel, the words of aggregate())
    #
    # the kernel and the python-level call do not say the very same thing
    # about a length that does not match: the call knows that a scalar is a
    # value of its own, the kernel does not
    (GROUP_IDX[:0], FLOAT_A[:0], -1, EMPTY_GROUP_IDX, EMPTY_GROUP_IDX),
    (np.array([0, 1, 2]), FLOAT_A[:2], -1, LENGTH_MISMATCH, LENGTH_MISMATCH_OR_SCALAR),
    (GROUP_IDX, np.append(FLOAT_A, 1.0), -1, LENGTH_MISMATCH, LENGTH_MISMATCH_OR_SCALAR),
    (np.array([0, -1]), FLOAT_A[:2], -1, NEGATIVE_INDICES, NEGATIVE_INDICES),
    (GROUP_IDX, FLOAT_A, 1, TOO_LARGE_FOR_SIZE.format(size=1), TOO_LARGE_FOR_SIZE.format(size=1)),
]


# what only a kernel is strict about: aggregate() spreads a multidimensional a
# over an axis, coerces a dtype it can not index with and repeats a single value
# over every label, and a kernel has none of those freedoms.  Jitted code is
# answered by the typing function of the kernel, which knows the shape and the
# dtype at compile time and answers with a TypingError.
#
# The complaint about the labels is the one the python-level call makes as
# well - a TypeError there and here, in the same words.
_STRICT_ONLY = [
    (np.tile(GROUP_IDX, (2, 1)), FLOAT_A, "flat one-dimensional", -1, ValueError),
    (GROUP_IDX, np.tile(FLOAT_A, (2, 1)), "flat one-dimensional", -1, ValueError),
    (GROUP_IDX.astype(np.float64), FLOAT_A, "group_idx must be of integer type", -1, TypeError),
    (GROUP_IDX.astype(bool), FLOAT_A, "group_idx must be of integer type", -1, TypeError),
    # bytes are neither numbers nor the strings the kernels order and hand out
    (GROUP_IDX, FLOAT_A.astype(np.bytes_), "numeric values", -1, ValueError),
]


# the temporal dtypes a kernel takes: the comparisons of compiled code order
# datetime64 and timedelta64 values (NaT is the smallest tick) and ``val !=
# val`` detects NaT like a nan, so the selection and the reduction kernels run
# on temporal values directly.  The mean and the sum of a datetime64 have no
# unit to accumulate, and the arithmetic of the squared moments has no
# temporal unit at all - numpy refuses those as well.
_TEMPORAL_KERNELS = frozenset(
    {
        "allnan",
        "anynan",
        "argmax",
        "argmin",
        "array",
        "cummax",
        "cummin",
        "first",
        "last",
        "len",
        "max",
        "min",
        "nanargmax",
        "nanargmin",
        "nancummax",
        "nancummin",
        "nanfirst",
        "nanlast",
        "nanlen",
        "nanmax",
        "nanmin",
        "nunique",
        "nannunique",
        # the mean, the median and the quantile are computed on the int64
        # ticks of the values - the arithmetic of the ticks is exact, where
        # the arithmetic of the values would be in float64
        "mean",
        "nanmean",
        "quantile",
        "nanquantile",
        "percentile",
        "nanpercentile",
        # the topk orders the values of a group and leaves the missing ones
        # out - a NaT is neither the largest nor the smallest value.  The
        # mode counts them and leaves the missing ones out as well - a NaT
        # is never the most frequent value of a group.
        "topk",
        "mode",
    }
)


# the durations add up (NaT included, which the addition propagates), so the
# sum and the cumulative sums of a timedelta64 are taken as well - and so is
# its median, which averages two durations where two dates have no middle
# (numpy refuses the median of a datetime64, and so does aggregate())
_TEMPORAL_TIMEDELTA_KERNELS = frozenset({"cumsum", "median", "nancumsum", "nanmedian", "nansum", "sum"})


@pytest.mark.parametrize("kernel_name", _ALL_KERNELS)
def test_every_kernel_refuses_empty_labels(kernel_name):
    """Every kernel of the backend refuses the empty labels.

    The check is written in the stub of the operation, and every stub has it -
    but a kernel that loses it would go unnoticed if only a few of them were
    asked.  This test asks all of them, once; the jitted way into a kernel is
    asked of the representatives of :data:`_FAULT_KERNELS`, where the whole
    matrix of the faults is checked.
    """
    call = _styles(kernel_name)[0]
    with pytest.raises(ValueError, match=EMPTY_GROUP_IDX):
        call(GROUP_IDX[:0], FLOAT_A[:0], -1)


@pytest.mark.parametrize("style", [0, 1, 2], ids=["python", "jitted", "aggregate()"])
@pytest.mark.parametrize("kernel_name", _FAULT_KERNELS)
@pytest.mark.parametrize("group_idx, values, size, kernel_words, call_words", _SAME_WORDS)
def test_every_call_refuses_input_driver_cannot_read(
    kernel_name, style, group_idx, values, size, kernel_words, call_words
):
    """The value checks of a kernel call, in both worlds and through aggregate().

    The drivers take one value per label and numba never looks at the bounds
    of what it reads, so the entry points of the kernel ask the two lengths
    and the bounds of the labels before the driver runs - the same questions
    ``validate_input`` asks the python-level call.  The words of the
    complaint are the ones of ``numpy_groupies.validation``, and every way
    of calling a kernel says the very same ones.
    """
    call = _styles(kernel_name)[style]
    with pytest.raises(ValueError) as excinfo:
        call(group_idx, values, size)
    assert str(excinfo.value) == (call_words if style == 2 else kernel_words)


@pytest.mark.parametrize("style", [0, 1], ids=["python", "jitted"])
@pytest.mark.parametrize("kernel_name", _FAULT_KERNELS)
@pytest.mark.parametrize("group_idx, values, message, size, python_error", _STRICT_ONLY)
def test_every_kernel_refuses_unsupported_input(kernel_name, style, group_idx, values, message, size, python_error):
    call = _styles(kernel_name)[style]
    # the jitted style is answered before anything runs, by the typing function
    # of the kernel, which knows the shape and the dtype at compile time
    error = nb.TypingError if style == 1 else python_error
    with pytest.raises(error, match=message):
        call(group_idx, values, size)


@pytest.mark.parametrize("style", [0, 1], ids=["python", "jitted"])
@pytest.mark.parametrize("kernel_name", sorted(_ALL_KERNELS))
def test_every_kernel_says_whether_temporal_values_are_taken(kernel_name, style):
    """The temporal dtypes a kernel takes, and the ones it refuses.

    The comparisons of compiled code order datetime64 and timedelta64 values
    (NaT is the smallest tick), and ``val != val`` detects NaT like a nan, so
    the selection and the reduction kernels run on temporal values directly -
    as a python call and as a jitted one.  The kernels that cannot take them
    say so by name, instead of refusing every temporal value alike.
    """
    call = _styles(kernel_name)[style]
    group_idx = np.array([0, 0, 1, 1])
    datetime_a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01"], dtype="datetime64[s]")
    timedelta_a = np.array([5, "NaT", 3, 1], dtype="timedelta64[s]")
    takes_datetime = kernel_name in _TEMPORAL_KERNELS
    takes_timedelta = takes_datetime or kernel_name in _TEMPORAL_TIMEDELTA_KERNELS
    if takes_datetime:
        call(group_idx, datetime_a, 2)
    else:
        with pytest.raises((TypeError, nb.TypingError), match="takes no datetime64"):
            call(group_idx, datetime_a, 2)
    if takes_timedelta:
        call(group_idx, timedelta_a, 2)
    else:
        with pytest.raises((TypeError, nb.TypingError), match="takes no timedelta64"):
            call(group_idx, timedelta_a, 2)


@cache
def _fill_caller(kernel_name):
    """A jitted caller of the kernel of ``kernel_name`` that hands the fill on,
    one per kernel (see ``_make_jitted_caller``)."""
    kernel = getattr(npg_numba, kernel_name)

    def caller(group_idx, values, fill):
        return kernel(group_idx, values, -1, fill)

    caller.__qualname__ = caller.__name__ = f"fill_caller_{kernel_name}"
    return njit_stable(caller)


@pytest.mark.parametrize("style", ["python", "jitted"])
@pytest.mark.parametrize(
    ("kernel_name", "message"),
    [("argmax", FILL_NOT_POSITION), ("nanargmin", FILL_NOT_POSITION), ("len", FILL_NOT_COUNT)],
    ids=["argmax", "nanargmin", "len"],
)
def test_kernel_refuses_duration_as_fill_of_position_or_count(kernel_name, message, style):
    """A kernel called on its own refuses a duration as the fill of a position
    or a count of durations, in the words of the integer rule: no temporal
    operation stands before a kernel, as it stands before ``aggregate()`` and
    refuses it in words of its own, and the tick would be read as the fill."""
    # (jitted code names the fill by its type, python by its value)
    words = message.partition("{fill!r}")[0].format(func=kernel_name)
    with pytest.raises(TypeError, match=re.escape(words)):
        _call_kernel(style, kernel_name, FLOAT_A.astype("m8[s]"), np.timedelta64(5, "s"))


# The fill rule of ``aggregate()`` (#249, #268, #274) holds for a kernel called
# on its own (#292): the python call answers and refuses as ``aggregate()`` of
# this backend does - one and the same check - and so does compiled code, with
# the one difference a compiler forces.  A kernel takes no dtype, so the answer
# widens by the fill: in compiled code by its type, which is known at typing (a
# float among integers gives float64), while its value is known only at run
# time - a value the answer cannot hold is refused there instead of widening
# it, one out of its range with an ``OutOfRangeError``.  A fill of a
# type the answer does not hold is refused at typing, with the exception and
# the words of ``aggregate()``, the type of the fill in place of its value.
_INT8_A = INT_A.astype(np.int8)
_UINT64_A = INT_A.astype(np.uint64)
_FLOAT32_A = FLOAT_A.astype(np.float32)
_STRING_A = np.array(["bb", "a", "c", "dd", "e", "f"])
_DURATION_A = INT_A.astype("m8[s]")
_DATE_A = INT_A.astype("M8[s]")
_DAY_A = INT_A.astype("M8[D]")

# the fills the answer holds, from python and from compiled code alike: the
# kernel, the values, the fill, and the dtype compiled code answers in where
# the type of the fill decides it and ``aggregate()`` asks the value
_FILL_ANSWERS = [
    ("sum", INT_A, 1.5, None),
    # a whole float fills integers for aggregate(), a float for compiled code
    ("sum", INT_A, 5.0, np.float64),
    ("any", BOOL_A, 1, None),
    ("max", _FLOAT32_A, np.inf, None),
    ("max", _STRING_A, "zz", None),
    # a position and a count take an integer and a bool
    ("argmax", FLOAT_A, 7, None),
    ("len", FLOAT_A, True, None),
    # a nan is the default of the function (#297, #300): the NaT, and the
    # zero of the sum
    ("mean", _DURATION_A, np.nan, None),
    ("sum", _DURATION_A, np.nan, None),
    ("max", _DATE_A, 5, None),
    # a date and a duration are read in the unit of the values where it holds
    # them exactly - a duration of years as the seconds numpy counts
    ("max", _DURATION_A, np.timedelta64(5000, "ms"), None),
    ("max", _DURATION_A, np.timedelta64(1, "Y"), None),
    ("max", _DATE_A, np.datetime64("1970-01-02"), None),
    ("last", _DATE_A, np.datetime64("NaT", "ms"), None),
]

# the fills the python call answers by their value, widening the answer as
# ``aggregate()`` does, and compiled code refuses - its answer is fixed with
# the type: the kernel, the values, the fill and the refusal of compiled code
_FILL_ANSWERED_BY_VALUE = [
    ("max", _INT8_A, 300, OutOfRangeError),
    # a 0-d array is the scalar it holds (#304) - compiled code knows it as an array
    ("max", _INT8_A, np.array(300), TypeError),
    ("sum", _UINT64_A, -1, OutOfRangeError),
    ("max", INT_A, np.uint64(2**63), OutOfRangeError),
    ("sum", _FLOAT32_A, 1e300, OutOfRangeError),
    # a string longer than the strings of the values (#268)
    ("max", _STRING_A, "long string", LossyConversionError),
    # a month is a day of the calendar, which compiled code does not count
    ("max", _DAY_A, np.datetime64("1970-02", "M"), TypeError),
    # a number is decided by its value (#344) - in compiled code by its type:
    # a whole float of a position and of a flag, a complex number without an
    # imaginary part among floats
    ("argmax", FLOAT_A, 2.0, TypeError),
    ("any", BOOL_A, 1.0, TypeError),
    ("sum", FLOAT_A, 5 + 0j, TypeError),
]

# the fills the answer does not hold, refused alike: the kernel, the values,
# the fill, and whether the words of compiled code name the type of the fill
# where ``aggregate()`` names its value - compiled code writes in an integer,
# and no float
_FILL_REFUSALS = [
    ("sum", FLOAT_A, 5 + 1j, True),
    ("any", BOOL_A, -1, False),
    ("sum", INT_A, "x", True),
    ("sum", INT_A, b"x", True),
    ("max", _STRING_A, 5, True),
    ("sum", FLOAT_A, np.datetime64(1, "s"), True),
    ("max", _DATE_A, np.timedelta64(5, "s"), True),
    # a fraction of a tick names no date and no duration (#297): on the ticks
    # and on the values as they are
    ("mean", _DURATION_A, 2.5, True),
    ("max", _DURATION_A, 2.5, True),
    ("sum", _DURATION_A, "5", True),
    # a fill the unit of the values holds no whole number of ticks of (#335)
    ("mean", _DURATION_A, np.timedelta64(-1500, "ms"), True),
    ("max", _DATE_A, np.uint64(2**63), True),
]


# the float fills a position, a count or a flag does not hold by their value -
# no whole number, or none of the two flags: the python call refuses them as
# ``aggregate()`` does, with a LossyConversionError (an OutOfRangeError for a
# flag), and compiled code by their type, with a TypeError
_FILL_REFUSED_BY_VALUE = [
    ("argmax", FLOAT_A, 2.5),
    ("len", FLOAT_A, np.nan),
    ("any", BOOL_A, 2.0),
]


def _fill_case_id(value):
    """The id of a value of the rows above: the dtype of the values, a scalar
    of numpy as numpy writes it - pytest names the rest itself."""
    if isinstance(value, np.ndarray):
        return str(value.dtype)
    if isinstance(value, np.generic):
        return repr(value)
    return None


def _call_kernel(style, kernel_name, values, fill_value):
    """The answer of a kernel to a fill, called from python or from jitted code."""
    if style == "python":
        return getattr(npg_numba, kernel_name)(GROUP_IDX, values, -1, fill_value)
    return _fill_caller(kernel_name)(GROUP_IDX, values, fill_value)


@pytest.mark.parametrize(
    ("style", "kernel_name", "values", "fill_value", "jitted_dtype"),
    [("python", *row[:3], None) for row in _FILL_ANSWERS + _FILL_ANSWERED_BY_VALUE]
    + [("jitted", *row) for row in _FILL_ANSWERS],
    ids=_fill_case_id,
)
def test_kernel_answers_fill_as_aggregate_does(style, kernel_name, values, fill_value, jitted_dtype):
    desired = aggregate(GROUP_IDX, values, func=kernel_name, fill_value=fill_value)
    actual = _call_kernel(style, kernel_name, values, fill_value)
    np.testing.assert_array_equal(actual, desired)
    assert actual.dtype == (desired.dtype if jitted_dtype is None else jitted_dtype)


@pytest.mark.parametrize(
    ("kernel_name", "values", "fill_value", "error"),
    _FILL_ANSWERED_BY_VALUE
    + [(*row, TypeError) for row in _FILL_REFUSED_BY_VALUE]
    # a duration whose tick in the unit of the values is beyond int64 -
    # numpy before 2.5 wraps the cast of ``aggregate()`` silently, which then
    # refuses it as no whole number of the ticks, so it stands here alone
    + [("max", INT_A.astype("m8[ns]"), np.timedelta64(2**62, "s"), OutOfRangeError)],
    ids=_fill_case_id,
)
def test_jitted_kernel_refuses_fill_its_answer_cannot_widen_for(kernel_name, values, fill_value, error):
    with pytest.raises(error) as refusal:
        _call_kernel("jitted", kernel_name, values, fill_value)
    assert refusal.type is error


@pytest.mark.parametrize(
    ("style", "kernel_name", "values", "fill_value", "names_type"),
    [(style, *row) for row in _FILL_REFUSALS for style in ("python", "jitted")]
    + [("python", *row, False) for row in _FILL_REFUSED_BY_VALUE],
    ids=_fill_case_id,
)
def test_kernel_refuses_fill_as_aggregate_does(style, kernel_name, values, fill_value, names_type):
    with pytest.raises((TypeError, ValueError)) as refusal:
        aggregate(GROUP_IDX, values, func=kernel_name, fill_value=fill_value)
    words = str(refusal.value)
    if style == "jitted" and names_type:
        # (the value as a word of its own: the nan of a nanargmin is none)
        words = re.sub(rf"(?<!\w){re.escape(repr(fill_value))}(?!\w)", str(nb.typeof(fill_value)), words)
    with pytest.raises(type(refusal.value)) as actual:
        _call_kernel(style, kernel_name, values, fill_value)
    assert actual.type is refusal.type
    assert str(actual.value) == words


def test_scalar_input_refused_in_own_words():
    """A scalar is one value, and a kernel takes one value per label.

    The python-level call repeats a scalar over every label; a kernel has
    none of that freedom and says so - in its own words, not in the words of
    a length mismatch, which is a different fault.
    """
    with pytest.raises(ValueError, match="one value per label"):
        npg_numba.sum(GROUP_IDX, 3.0)


def test_size_too_small_raises():

    @njit_stable
    def caller(group_idx, a, size):
        return npg_numba.sum(group_idx, a, size, None)

    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=1))):
        caller(GROUP_IDX, FLOAT_A, 1)


def test_float16_input_is_widened_from_python_and_refused_from_jit():
    """The one dtype numba has no world for.

    The python entry of a kernel widens float16 values to float32 ahead of
    the driver and rounds an inexact result back - the float32 plan is the
    one ``aggregate()`` runs them on as well.  From jitted code a float16
    never arrives at a kernel, and the typing function says so: numba
    answers the one numeric dtype it cannot place with a NotImplementedError
    of its own.
    """
    values = FLOAT_A.astype(np.float16)
    actual = npg_numba.mean(GROUP_IDX, values)
    widened = npg_numba.mean(GROUP_IDX, values.astype(np.float32))
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, widened.astype(np.float16))

    @njit_stable
    def caller(group_idx, a):
        return npg_numba.mean(group_idx, a)

    with pytest.raises(NotImplementedError, match="float16"):
        caller(GROUP_IDX, values)

    # a fill beyond the range of float16 keeps the answer in float32, as it
    # does for aggregate()
    beyond = npg_numba.sum(GROUP_IDX, values, -1, 1e5)
    desired = aggregate(GROUP_IDX, values, func="sum", fill_value=1e5)
    np.testing.assert_array_equal(beyond, desired)
    assert beyond.dtype == desired.dtype == np.float32
