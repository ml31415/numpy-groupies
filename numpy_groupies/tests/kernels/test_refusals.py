"""What the kernels refuse: the input their drivers were not written for, in the
same words from python and from jitted code.
"""

from functools import cache

import numba as nb
import numpy as np
import pytest

from numpy_groupies import aggregate, npg_numba
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.kernels.helpers import BOOL_A, FLOAT_A, GROUP_IDX, INT_A
from numpy_groupies.validation import (
    EMPTY_GROUP_IDX,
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


# the fill value of a call has to fit the output it fills - the same rule the
# python-level call applies (numpy_groupies.fills.check_fill_value), in the same words:
# a nan does not fit an integer output, a boolean output takes the two
# booleans, and a value that is no number at all fits nothing.  A kernel reads
# the fill of a flag by its value; ``aggregate()`` does what the group loop of
# the reference does: it refuses a float for a flag by its type (#249), and
# derives an output of floats for a nan among integers (#268) - the output of
# a kernel is fixed when it is compiled
_FILL_CASES = [
    ("sum", INT_A, np.nan, "fill_value must be convertible into int64"),
    ("sum", INT_A, 2.0**63, "fill_value must be convertible into int64"),
    ("all", BOOL_A, 2.0, "Value not boolean"),
    ("any", BOOL_A, 0.5, "Value not boolean"),
]


@pytest.mark.parametrize("style", [0, 1, 2], ids=["python", "jitted", "aggregate()"])
@pytest.mark.parametrize("kernel_name, values, fill_value, message", _FILL_CASES)
def test_every_call_checks_fill_value_against_its_output(kernel_name, style, values, fill_value, message):
    """The fill value is checked like the python-level call checks it.  The
    output of a kernel is fixed when it is compiled, so the kernel refuses a
    fill it does not hold; ``aggregate()`` derives its output from the fill as
    well, and answers or refuses as the group loop does (#268).

    A nan in an integer output is not a number the output can hold: numba
    writes the integer garbage of a converted nan into the group, and the
    python-level call refuses the value before it reaches the driver.
    """
    kernel = getattr(npg_numba, kernel_name)
    if style == 2:
        try:
            want = aggregate_ref(GROUP_IDX, values, func=kernel_name, fill_value=fill_value)
        except (TypeError, ValueError) as refusal:
            with pytest.raises(type(refusal)) as got:
                aggregate(GROUP_IDX, values, func=kernel_name, fill_value=fill_value)
            assert str(got.value) == str(refusal)
            return
        got = aggregate(GROUP_IDX, values, func=kernel_name, fill_value=fill_value)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
        return
    if style == 0:

        def call():
            return kernel(GROUP_IDX, values, -1, fill_value)

    else:

        @njit_stable
        def call_jitted(group_idx, a, fill):
            return kernel(group_idx, a, -1, fill)

        def call():
            return call_jitted(GROUP_IDX, values, fill_value)

    with pytest.raises(ValueError, match=message):
        call()


@cache
def _fill_caller(kernel_name):
    """A jitted caller of the kernel of ``kernel_name`` that hands the fill on,
    one per kernel (see ``_make_jitted_caller``)."""
    kernel = getattr(npg_numba, kernel_name)

    def caller(group_idx, values, fill):
        return kernel(group_idx, values, -1, fill)

    caller.__qualname__ = caller.__name__ = f"fill_caller_{kernel_name}"
    return njit_stable(caller)


@pytest.mark.parametrize("style", [0, 1], ids=["python", "jitted"])
@pytest.mark.parametrize(
    ("kernel_name", "answer"),
    [("argmax", "the position of a row"), ("nanargmin", "the position of a row"), ("len", "a count of rows")],
)
@pytest.mark.parametrize(
    ("values", "fill_value"),
    [(FLOAT_A, 2.0), (FLOAT_A, np.nan), (FLOAT_A.astype("m8[s]"), np.timedelta64(5, "s"))],
    ids=["whole float", "nan", "duration"],
)
def test_kernel_takes_an_integer_fill_of_position_or_count_alone(kernel_name, answer, style, values, fill_value):
    """A kernel called on its own refuses the fill of a position or a count
    that is no integer, as ``aggregate()`` does - a python call by its value,
    compiled code by its type.  A duration too: no temporal operation stands
    before a kernel, and its tick would be read as the fill."""
    if style == 0:
        with pytest.raises(TypeError, match=f"answers {answer} - fill_value must be an integer"):
            getattr(npg_numba, kernel_name)(GROUP_IDX, values, -1, fill_value)
    else:
        with pytest.raises(nb.TypingError, match=f"answers {answer} - fill_value must be an integer"):
            _fill_caller(kernel_name)(GROUP_IDX, values, fill_value)
    # an integer and a bool it takes
    assert _fill_caller(kernel_name)(GROUP_IDX, values, 7)[2] == 7
    assert _fill_caller(kernel_name)(GROUP_IDX, values, True)[2] == 1


def test_jitted_call_refuses_nonnumeric_fill_value():
    """The one check the jitted world can make before anything runs.

    The typing function of the kernel sees the type of the fill value, not its
    value - a fill that is not a number cannot go into any output, and the
    typing error says so instead of leaving it to the driver.
    """
    with pytest.raises(nb.TypingError, match="fill_value must be convertible into int64"):

        @njit_stable
        def caller(group_idx, a, fill):
            return npg_numba.sum(group_idx, a, -1, fill)

        caller(GROUP_IDX, INT_A, "x")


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

    with pytest.raises(ValueError, match="too large"):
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
    result = npg_numba.mean(GROUP_IDX, values)
    widened = npg_numba.mean(GROUP_IDX, values.astype(np.float32))
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, widened.astype(np.float16))

    @njit_stable
    def caller(group_idx, a):
        return npg_numba.mean(group_idx, a)

    with pytest.raises(NotImplementedError, match="float16"):
        caller(GROUP_IDX, values)
