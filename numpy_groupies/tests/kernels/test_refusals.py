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
from numpy_groupies.npg_numba.mt import MT_MIN_VALUES
from numpy_groupies.tests.kernels.helpers import (
    ALL_KERNELS,
    BOOL_A,
    FLOAT_A,
    FROM_JITTED,
    FROM_PYTHON,
    GROUP_IDX,
    INT_A,
)
from numpy_groupies.validation import (
    FILL_NOT_HELD,
    KERNEL_TEMPORAL_NOT_TAKEN,
    LENGTH_MISMATCH,
    LENGTH_MISMATCH_OR_SCALAR,
    MOMENTS_NOT_FOR_COMPLEX,
    NEGATIVE_INDICES,
    RESULT_BEYOND_MEMORY,
    TOO_LARGE_FOR_SIZE,
)

# the input checks are written once, in the stub of the operation: one kernel
# of every family is asked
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
    """A jitted caller of one kernel, named after it.

    Built once per kernel, as a dispatcher compiles on its first call; the name keeps
    two callers that differ only in their closure from sharing numba's mangled symbol.
    """

    def caller(group_idx, a, size):
        return kernel(group_idx, a, size=size, fill_value=None)

    caller.__qualname__ = caller.__name__ = name
    return njit_stable(caller)


def test_collecting_kernel_refuses_fill_value():
    """The collecting kernel cannot place a fill value.

    An absent group holds an empty sequence, and the collection takes no fill:
    the kernel refuses one as aggregate() does.
    """

    @njit_stable
    def caller(group_idx, a, fill_value):
        return npg_numba.array(group_idx, a, -1, fill_value)

    with pytest.raises(TypeError, match="takes no fill_value"):
        caller(GROUP_IDX, FLOAT_A, 7.0)


def test_pure_python_call_refuses_fill_value_as_jitted_code_does():
    """The refusal of the collecting kernel is the same sentence in both worlds,
    the TypeError of a function that takes no fill.
    """
    with pytest.raises(TypeError, match="takes no fill_value"):
        npg_numba.array(GROUP_IDX, FLOAT_A, -1, 7.0)


# the third way to a kernel, beside a python call and jitted code
_THROUGH_AGGREGATE = "aggregate()"


# the three ways to a kernel: a python call, jitted code, and aggregate(); a
# style is built per kernel, as an overload cannot be passed into jitted code
@cache
def _styles(kernel_name):
    """The three ways to the kernel of ``kernel_name`` by the name of each, built once per kernel."""
    kernel = getattr(npg_numba, kernel_name)

    def call_python(group_idx, a, size):
        return kernel(group_idx, a, size=size, fill_value=None)

    call_jitted = _make_jitted_caller(kernel, name=f"call_jitted_{kernel_name}")

    def call_aggregate(group_idx, a, size):
        return aggregate(group_idx, a, func=kernel_name, size=size)

    return {FROM_PYTHON: call_python, FROM_JITTED: call_jitted, _THROUGH_AGGREGATE: call_aggregate}


# the answers of an order of magnitude no memory holds, of 8 bytes a group - as
# every answer of the kernels of ``_FAULT_KERNELS`` of float64 values takes


_SAME_WORDS = [
    # (group_idx, a, size, the words of the kernel, the words of aggregate())
    #
    # the kernel and the python-level call do not say the very same thing
    # about a length that does not match: the call knows that a scalar is a
    # value of its own, the kernel does not
    (np.array([0, 1, 2]), FLOAT_A[:2], -1, LENGTH_MISMATCH, LENGTH_MISMATCH_OR_SCALAR),
    (GROUP_IDX, np.append(FLOAT_A, 1.0), -1, LENGTH_MISMATCH, LENGTH_MISMATCH_OR_SCALAR),
    (np.array([0, -1]), FLOAT_A[:2], -1, NEGATIVE_INDICES, NEGATIVE_INDICES),
    # a negative label ahead of one beyond the size is refused as negative
    (np.array([0, -1, 5]), FLOAT_A[:3], 3, NEGATIVE_INDICES, NEGATIVE_INDICES),
    (GROUP_IDX, FLOAT_A, 1, TOO_LARGE_FOR_SIZE.format(size=1), TOO_LARGE_FOR_SIZE.format(size=1)),
    # an answer larger than the memory of the machine, refused before it is
    # allocated
    (np.array([0, 2**50]), FLOAT_A[:2], -1, RESULT_BEYOND_MEMORY, RESULT_BEYOND_MEMORY),
    (GROUP_IDX, FLOAT_A, 2**50, RESULT_BEYOND_MEMORY, RESULT_BEYOND_MEMORY),
]


# what only a kernel is strict about (an axis, a dtype of labels, a scalar);
# jitted code is answered at typing with a TypingError
_STRICT_ONLY = [
    # (group_idx, a, the words, size, the error of the python call)
    (np.tile(GROUP_IDX, (2, 1)), FLOAT_A, "flat one-dimensional", -1, ValueError),
    (GROUP_IDX, np.tile(FLOAT_A, (2, 1)), "flat one-dimensional", -1, ValueError),
    (GROUP_IDX.astype(np.float64), FLOAT_A, "group_idx must be of integer type", -1, TypeError),
    (GROUP_IDX.astype(bool), FLOAT_A, "group_idx must be of integer type", -1, TypeError),
    # bytes are neither numbers nor the strings the kernels order and hand out
    (GROUP_IDX, FLOAT_A.astype(np.bytes_), "numeric values", -1, ValueError),
    # a size counts groups: a float is none, also a whole one (aggregate() refuses it in the same words)
    (GROUP_IDX, FLOAT_A, "size must be an integer", 3.0, TypeError),
]


# complex values have no skewness and no kurtosis: refused by their dtype, in either width, whatever the length
# (the long input is one of the parallel path)
_COMPLEX_VALUES_OF_MOMENTS = [
    (kernel_name, np.zeros(n_values, dtype=int), np.ones(n_values, dtype), MOMENTS_NOT_FOR_COMPLEX, -1, TypeError)
    for kernel_name in ("skew", "kurt", "nanskew", "nankurt")
    for dtype in (np.complex64, np.complex128)
    for n_values in (10, 2 * MT_MIN_VALUES)
]


# the kernels that take temporal values directly: compiled comparisons order
# them and ``val != val`` finds NaT; what numpy refuses, the kernels refuse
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


@pytest.mark.parametrize("style", [FROM_PYTHON, FROM_JITTED, _THROUGH_AGGREGATE])
@pytest.mark.parametrize("kernel_name", _FAULT_KERNELS)
@pytest.mark.parametrize("group_idx, a, size, kernel_words, call_words", _SAME_WORDS)
def test_every_call_refuses_input_driver_cannot_read(kernel_name, style, group_idx, a, size, kernel_words, call_words):
    """The lengths and the bounds of the labels are checked before the driver runs, in the
    words of ``validation``, by every way of calling a kernel.
    """
    call = _styles(kernel_name)[style]
    with pytest.raises(ValueError) as excinfo:
        call(group_idx, a, size)
    assert str(excinfo.value) == (call_words if style == _THROUGH_AGGREGATE else kernel_words)


@pytest.mark.parametrize("style", [FROM_PYTHON, FROM_JITTED])
@pytest.mark.parametrize(
    "kernel_name, group_idx, a, message, size, python_error",
    [(kernel_name, *row) for kernel_name in _FAULT_KERNELS for row in _STRICT_ONLY] + _COMPLEX_VALUES_OF_MOMENTS,
)
def test_every_kernel_refuses_unsupported_input(kernel_name, style, group_idx, a, message, size, python_error):
    call = _styles(kernel_name)[style]
    # the jitted style is answered before anything runs, by the typing function
    # of the kernel, which knows the shape and the dtype at compile time
    error = nb.TypingError if style == FROM_JITTED else python_error
    with pytest.raises(error, match=message):
        call(group_idx, a, size)


@pytest.mark.parametrize("style", [FROM_PYTHON, FROM_JITTED])
@pytest.mark.parametrize("kernel_name", sorted(ALL_KERNELS))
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
        with pytest.raises(
            (TypeError, nb.TypingError),
            match=re.escape(KERNEL_TEMPORAL_NOT_TAKEN.format(func=kernel_name, dtype=datetime_a.dtype.name)),
        ):
            call(group_idx, datetime_a, 2)
    if takes_timedelta:
        call(group_idx, timedelta_a, 2)
    else:
        with pytest.raises(
            (TypeError, nb.TypingError),
            match=re.escape(KERNEL_TEMPORAL_NOT_TAKEN.format(func=kernel_name, dtype=timedelta_a.dtype.name)),
        ):
            call(group_idx, timedelta_a, 2)


@cache
def _fill_caller(kernel_name):
    """A jitted caller of the kernel of ``kernel_name`` that hands the fill on,
    one per kernel (see ``_make_jitted_caller``)."""
    kernel = getattr(npg_numba, kernel_name)

    def caller(group_idx, a, fill):
        return kernel(group_idx, a, -1, fill)

    caller.__qualname__ = caller.__name__ = f"fill_caller_{kernel_name}"
    return njit_stable(caller)


@pytest.mark.parametrize("style", [FROM_PYTHON, FROM_JITTED])
@pytest.mark.parametrize(
    ("kernel_name", "result"),
    [
        pytest.param("argmax", "positions", id="argmax"),
        pytest.param("nanargmin", "positions", id="nanargmin"),
        pytest.param("len", "counts", id="len"),
    ],
)
def test_kernel_refuses_duration_as_fill_of_position_or_count(kernel_name, result, style):
    """A kernel called on its own refuses a duration as the fill of a position
    or a count of durations, in the words of every fill of another kind, as
    ``aggregate()`` does: the tick would be read as the fill."""
    # (jitted code names the fill by its type, python by its value)
    words = FILL_NOT_HELD.partition("{fill!r}")[2].format(fill_word="a duration", result=result)
    with pytest.raises(TypeError, match=re.escape(words)):
        _call_kernel(style, kernel_name, FLOAT_A.astype("m8[s]"), np.timedelta64(5, "s"))


# the fill rule of ``aggregate()`` holds for a kernel called on its own;
# compiled code widens by the type of the fill and range-checks its value at
# run time (an ``OutOfRangeError``)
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
_FILLS_HELD = [
    ("sum", INT_A, 1.5, None),
    # a whole float fills integers for aggregate(), a float for compiled code
    ("sum", INT_A, 5.0, np.float64),
    ("any", BOOL_A, 1, None),
    ("max", _FLOAT32_A, np.inf, None),
    ("max", _STRING_A, "zz", None),
    # a position and a count take an integer and a bool
    ("argmax", FLOAT_A, 7, None),
    ("len", FLOAT_A, True, None),
    # a nan is the default of the function: the NaT, and the
    # zero of the sum
    ("mean", _DURATION_A, np.nan, None),
    ("sum", _DURATION_A, np.nan, None),
    ("max", _DATE_A, 5, None),
    # a date and a duration are read in the unit of the values where it holds
    # them exactly - a duration of years as the seconds numpy counts
    ("max", _DURATION_A, np.timedelta64(5000, "ms"), None),
    ("max", _DURATION_A, np.timedelta64(1, "Y"), None),
    # months whose ticks beyond int64 times the ratio of the units are read
    # in days within it
    ("max", INT_A.astype("m8[D]"), np.timedelta64(16000 * 2**40, "M"), None),
    ("max", _DATE_A, np.datetime64("1970-01-02"), None),
    # a day among picoseconds, of which numpy forms no common unit
    ("max", INT_A.astype("M8[ps]"), np.datetime64(1, "D"), None),
    ("last", _DATE_A, np.datetime64("NaT", "ms"), None),
    # near the lower end of int64, where numpy's cast back overflows
    ("max", INT_A.astype("M8[ns]"), np.datetime64("1677-09-22", "D"), None),
    ("max", INT_A.astype("m8[ns]"), np.timedelta64(-9223372036, "s"), None),
]

# the fills the python call answers by their value, widening the answer as
# ``aggregate()`` does, and compiled code refuses - its answer is fixed with
# the type: the kernel, the values, the fill and the refusal of compiled code
_FILL_ANSWERED_BY_VALUE = [
    ("max", _INT8_A, 300, OutOfRangeError),
    # a 0-d array is the scalar it holds - compiled code knows it as an array
    ("max", _INT8_A, np.array(300), TypeError),
    ("sum", _UINT64_A, -1, OutOfRangeError),
    ("max", INT_A, np.uint64(2**63), OutOfRangeError),
    ("sum", _FLOAT32_A, 1e300, OutOfRangeError),
    # a string longer than the strings of the values
    ("max", _STRING_A, "long string", LossyConversionError),
    # a month is a day of the calendar, which compiled code does not count
    ("max", _DAY_A, np.datetime64("1970-02", "M"), TypeError),
    # a pair of units whose ratio is beyond int64 (a day is 8.64e22 attoseconds) is refused while the kernel is
    # planned, the zero and the NaT that python reads as well
    ("max", INT_A.astype("m8[as]"), np.timedelta64(0, "D"), TypeError),
    # a number is decided by its value - in compiled code by its type:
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
    # a fraction of a tick names no date and no duration: on the ticks
    # and on the values as they are
    ("mean", _DURATION_A, 2.5, True),
    ("max", _DURATION_A, 2.5, True),
    ("sum", _DURATION_A, "5", True),
    # a fill the unit of the values holds no whole number of ticks of
    ("mean", _DURATION_A, np.timedelta64(-1500, "ms"), True),
    ("max", _DATE_A, np.uint64(2**63), True),
    # a duration whose tick in the unit of the values is beyond int64
    ("max", INT_A.astype("m8[ns]"), np.timedelta64(2**62, "s"), True),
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


def _call_kernel(style, kernel_name, a, fill_value):
    """The answer of a kernel to a fill, called from python or from jitted code."""
    if style == FROM_PYTHON:
        return getattr(npg_numba, kernel_name)(GROUP_IDX, a, -1, fill_value)
    return _fill_caller(kernel_name)(GROUP_IDX, a, fill_value)


@pytest.mark.parametrize(
    ("style", "kernel_name", "a", "fill_value", "jitted_dtype"),
    [(FROM_PYTHON, *row[:3], None) for row in _FILLS_HELD + _FILL_ANSWERED_BY_VALUE]
    + [(FROM_JITTED, *row) for row in _FILLS_HELD],
    ids=_fill_case_id,
)
def test_kernel_matches_aggregate_on_fill(style, kernel_name, a, fill_value, jitted_dtype):
    desired = aggregate(GROUP_IDX, a, func=kernel_name, fill_value=fill_value)
    actual = _call_kernel(style, kernel_name, a, fill_value)
    np.testing.assert_array_equal(actual, desired)
    assert actual.dtype == (desired.dtype if jitted_dtype is None else jitted_dtype)


@pytest.mark.parametrize(
    ("kernel_name", "a", "fill_value", "error"),
    _FILL_ANSWERED_BY_VALUE + [(*row, TypeError) for row in _FILL_REFUSED_BY_VALUE],
    ids=_fill_case_id,
)
def test_jitted_kernel_refuses_fill_its_result_cannot_widen_for(kernel_name, a, fill_value, error):
    with pytest.raises(error) as refusal:
        _call_kernel(FROM_JITTED, kernel_name, a, fill_value)
    assert refusal.type is error


@pytest.mark.parametrize(
    ("style", "kernel_name", "a", "fill_value", "names_type"),
    [(style, *row) for row in _FILL_REFUSALS for style in (FROM_PYTHON, FROM_JITTED)]
    + [(FROM_PYTHON, *row, False) for row in _FILL_REFUSED_BY_VALUE],
    ids=_fill_case_id,
)
def test_kernel_refuses_fill_as_aggregate_does(style, kernel_name, a, fill_value, names_type):
    with pytest.raises((TypeError, ValueError)) as refusal:
        aggregate(GROUP_IDX, a, func=kernel_name, fill_value=fill_value)
    words = str(refusal.value)
    if style == FROM_JITTED and names_type:
        # (the value as a word of its own: the nan of a nanargmin is none)
        words = re.sub(rf"(?<!\w){re.escape(repr(fill_value))}(?!\w)", str(nb.typeof(fill_value)), words)
    with pytest.raises(type(refusal.value)) as actual:
        _call_kernel(style, kernel_name, a, fill_value)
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
    """The python entry widens float16 and rounds back once, as ``aggregate()``; from jitted code numba refuses
    float16 with a ``NotImplementedError``.
    """
    # (behind the middle of 1 and the next float16 by less than float32 holds: 1.0 where it is rounded twice)
    actual = npg_numba.sum(np.zeros(3, dtype=int), np.array([1, 2**-11, 2**-24], np.float16))
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, np.float16([1.001]))
    a = FLOAT_A.astype(np.float16)

    @njit_stable
    def caller(group_idx, a):
        return npg_numba.mean(group_idx, a)

    with pytest.raises(NotImplementedError, match="float16"):
        caller(GROUP_IDX, a)

    # a fill beyond the range of float16 keeps the answer in float32, as it
    # does for aggregate()
    beyond = npg_numba.sum(GROUP_IDX, a, -1, 1e5)
    desired = aggregate(GROUP_IDX, a, func="sum", fill_value=1e5)
    np.testing.assert_array_equal(beyond, desired)
    assert beyond.dtype == desired.dtype == np.float32
