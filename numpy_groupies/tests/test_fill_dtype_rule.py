"""The rule of the fill value and the dtype, the same in every backend (#249),
and the fill checked before the input (#256).

Without ``dtype=`` the dtype of the answer is derived from the values and the
fill, as the numpy backend derives it: a fraction takes the integers of a sum
or of a value handed out to floats, a fill the derived dtype holds no number
of is refused.  With ``dtype=`` the fill is a value of that dtype - one of
another type is refused with a ``TypeError``, one outside the range with a
``ValueError`` - and the dtype is one of the kind of the answer, refused before
anything is computed.  The fill, the dtype and the arguments of a function of
its own are checked before the input, so a call that is wrong twice is refused
for the same reason by every backend and by the group loop of the reference.
"""

import re

import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.functions import QUANTILE_METHODS
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import is_numba, is_purepy
from numpy_groupies.validation import (
    DTYPE_BOOL_NOT_HELD,
    DTYPE_NOT_COUNT,
    DTYPE_NOT_FLAG,
    DTYPE_NOT_POSITION,
    DTYPE_STRING_NOT_ANSWERED,
    DTYPE_TEMPORAL_NOT_ANSWERED,
    FILL_NOT_A_VALUE_OF_THESE,
    FILL_NOT_CONVERTIBLE,
    FILL_NOT_COUNT,
    FILL_NOT_HELD,
    FILL_NOT_POSITION,
    FILL_OUT_OF_RANGE,
    PERCENTILE_OUT_OF_RANGE,
    QUANTILE_METHOD_UNKNOWN,
    QUANTILE_OUT_OF_RANGE,
    TOPK_K_NEGATIVE,
)

GROUP_IDX = np.array([0, 0, 2])
INTS = np.array([1, 2, 3])
INTS8 = INTS.astype(np.int8)
FLOATS = np.array([1.0, 2.0, 3.0])
DATES = INTS.astype("M8[D]")
DURATIONS = INTS.astype("m8[s]")


def _held(fill, fill_word, dtype):
    return FILL_NOT_HELD.format(fill=fill, fill_word=fill_word, dtype=dtype)


def _out_of_range(fill, dtype, low, high):
    return FILL_OUT_OF_RANGE.format(fill=fill, dtype=dtype, low=low, high=high)


# a call of the table of #249 per row: the values, the keywords of the call,
# the exception and its words - the group loop of the reference, which knows
# numbers alone, is asked as well
_REFUSALS = {
    "a float for an integer dtype": (
        INTS,
        {"func": "sum", "fill_value": 1.5, "dtype": np.int64},
        TypeError,
        _held(1.5, "a float", "int64"),
    ),
    "a nan among integers": (
        INTS,
        {"func": "sum", "fill_value": np.nan},
        ValueError,
        FILL_NOT_CONVERTIBLE.format(dtype="int64"),
    ),
    "a complex number for floats": (
        FLOATS,
        {"func": "sum", "fill_value": 5 + 0j},
        TypeError,
        _held(5 + 0j, "a complex number", "float64"),
    ),
    "a complex number for a float dtype": (
        FLOATS,
        {"func": "mean", "fill_value": 1j, "dtype": np.float32},
        TypeError,
        _held(1j, "a complex number", "float32"),
    ),
    "300 for int8": (
        INTS,
        {"func": "sum", "fill_value": 300, "dtype": np.int8},
        ValueError,
        _out_of_range(300, "int8", -128, 127),
    ),
    "-1 for uint8": (
        INTS,
        {"func": "sum", "fill_value": -1, "dtype": np.uint8},
        ValueError,
        _out_of_range(-1, "uint8", 0, 255),
    ),
    "300 for the max of int8": (
        INTS8,
        {"func": "max", "fill_value": 300},
        ValueError,
        _out_of_range(300, "int8", -128, 127),
    ),
    "the default position for uint8": (
        INTS,
        {"func": "argmax", "dtype": np.uint8},
        ValueError,
        _out_of_range(-1, "uint8", 0, 255),
    ),
    "a position as a float": (
        INTS,
        {"func": "argmax", "dtype": np.float64},
        TypeError,
        DTYPE_NOT_POSITION.format(func="argmax", dtype="float64"),
    ),
    "a position as a duration": (
        INTS,
        {"func": "nanargmin", "dtype": "m8[s]"},
        TypeError,
        DTYPE_NOT_POSITION.format(func="nanargmin", dtype="m8[s]"),
    ),
    "a count as a duration": (
        INTS,
        {"func": "len", "dtype": "m8[s]"},
        TypeError,
        DTYPE_NOT_COUNT.format(func="len", dtype="m8[s]"),
    ),
    "a count as a float": (
        INTS,
        {"func": "nunique", "dtype": np.float64},
        TypeError,
        DTYPE_NOT_COUNT.format(func="nunique", dtype="float64"),
    ),
    "a flag as an integer": (
        INTS,
        {"func": "any", "dtype": np.int64},
        TypeError,
        DTYPE_NOT_FLAG.format(func="any", dtype="int64"),
    ),
    "a sum as a flag": (
        INTS,
        {"func": "sum", "dtype": bool},
        TypeError,
        DTYPE_BOOL_NOT_HELD.format(func="sum", dtype="bool"),
    ),
    "a sum as strings": (
        INTS,
        {"func": "sum", "dtype": "U3"},
        TypeError,
        DTYPE_STRING_NOT_ANSWERED.format(func="sum", values="int64", dtype="U3"),
    ),
    "a sum of numbers as dates": (
        INTS,
        {"func": "sum", "dtype": "M8[D]"},
        TypeError,
        DTYPE_TEMPORAL_NOT_ANSWERED.format(func="sum", values="int64", kind_word="date", dtype="M8[D]"),
    ),
    "the max of numbers as durations": (
        FLOATS,
        {"func": "max", "dtype": "m8[s]"},
        TypeError,
        DTYPE_TEMPORAL_NOT_ANSWERED.format(func="max", values="float64", kind_word="duration", dtype="m8[s]"),
    ),
    "a float for a flag": (
        INTS,
        {"func": "any", "fill_value": 2.0},
        TypeError,
        _held(2.0, "a float", "bool"),
    ),
    "a whole float for a flag": (
        INTS,
        {"func": "allnan", "fill_value": 1.0},
        TypeError,
        _held(1.0, "a float", "bool"),
    ),
    "-1 for a flag": (INTS, {"func": "any", "fill_value": -1}, ValueError, _out_of_range(-1, "bool", 0, 1)),
    "2 for a flag": (INTS, {"func": "nanall", "fill_value": 2}, ValueError, _out_of_range(2, "bool", 0, 1)),
    "a float for a bool dtype": (
        INTS,
        {"func": "all", "fill_value": 0.5, "dtype": bool},
        TypeError,
        _held(0.5, "a float", "bool"),
    ),
    "a string for floats": (FLOATS, {"func": "max", "fill_value": "x"}, TypeError, _held("x", "a string", "float64")),
    "a byte string for floats": (
        FLOATS,
        {"func": "max", "fill_value": b"1.5"},
        TypeError,
        _held(b"1.5", "a byte string", "float64"),
    ),
    "a count of the nan form as a float": (
        INTS,
        {"func": "nanlen", "dtype": np.float32},
        TypeError,
        DTYPE_NOT_COUNT.format(func="nanlen", dtype="float32"),
    ),
    "a flag of the nan form as an integer": (
        INTS,
        {"func": "nanany", "dtype": np.int8},
        TypeError,
        DTYPE_NOT_FLAG.format(func="nanany", dtype="int8"),
    ),
    "300 for int8 of the nan form": (
        INTS,
        {"func": "nansum", "fill_value": 300, "dtype": np.int8},
        ValueError,
        _out_of_range(300, "int8", -128, 127),
    ),
}

# the refusals of temporal values: the reference knows numbers alone
_TEMPORAL_REFUSALS = {
    "the default position of dates for uint8": (
        DATES,
        {"func": "argmax", "dtype": np.uint8},
        ValueError,
        _out_of_range(-1, "uint8", 0, 255),
    ),
    "a count of dates as dates": (
        DATES,
        {"func": "len", "dtype": "M8[D]"},
        TypeError,
        DTYPE_NOT_COUNT.format(func="len", dtype="M8[D]"),
    ),
    "the max of durations as dates": (
        DURATIONS,
        {"func": "max", "dtype": "M8[s]"},
        TypeError,
        DTYPE_TEMPORAL_NOT_ANSWERED.format(func="max", values="timedelta64[s]", kind_word="date", dtype="M8[s]"),
    ),
    "a float for an integer dtype of dates": (
        DATES,
        {"func": "max", "fill_value": 1.5, "dtype": np.int64},
        TypeError,
        _held(1.5, "a float", "int64"),
    ),
}


def _refused_alike(call, error, message):
    with pytest.raises(error, match=re.escape(message)):
        call()


@pytest.mark.parametrize("case", list(_REFUSALS), ids=list(_REFUSALS))
def test_fill_and_dtype_refused_alike(impl, case):
    """Every backend refuses the call of the row of the table, with the same
    exception in the same words - the group loop of the reference as well."""
    values, kwargs, error, message = _REFUSALS[case]
    _refused_alike(lambda: impl.aggregate(GROUP_IDX, values, **kwargs), error, message)
    _refused_alike(lambda: aggregate_ref(GROUP_IDX, values, **kwargs), error, message)


@pytest.mark.parametrize("case", list(_TEMPORAL_REFUSALS), ids=list(_TEMPORAL_REFUSALS))
def test_fill_and_dtype_of_temporal_values_refused_alike(impl, case):
    """The rule of the dtype and of the fill holds for dates and durations as
    well: the pure python backend, which computes with no temporal value,
    refuses them in the same words before it gets to say so."""
    values, kwargs, error, message = _TEMPORAL_REFUSALS[case]
    _refused_alike(lambda: impl.aggregate(GROUP_IDX, values, **kwargs), error, message)


# a call wrong twice, after #256: the fill, the dtype and the arguments of the
# function are refused before the input - the lengths, the empty labels, the
# negative ones, the ones beyond the size
_POSITION_FILL = FILL_NOT_POSITION.format(func="argmax", fill=2.0)
_WRONG_TWICE = {
    "position fill, lengths": (GROUP_IDX, FLOATS[:2], {"func": "argmax", "fill_value": 2.0}, TypeError, _POSITION_FILL),
    "count fill, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "len", "fill_value": 2.0},
        TypeError,
        FILL_NOT_COUNT.format(func="len", fill=2.0),
    ),
    "position fill, negative label": (
        np.array([0, -1, 2]),
        FLOATS,
        {"func": "argmax", "fill_value": 2.0},
        TypeError,
        _POSITION_FILL,
    ),
    "position fill, label beyond the size": (
        np.array([0, 1, 5]),
        FLOATS,
        {"func": "argmax", "fill_value": 2.0, "size": 3},
        TypeError,
        _POSITION_FILL,
    ),
    "position fill, empty labels": (
        np.array([], dtype=int),
        np.array([], dtype=float),
        {"func": "argmax", "fill_value": 2.0},
        TypeError,
        _POSITION_FILL,
    ),
    "date fill, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
        TypeError,
        FILL_NOT_A_VALUE_OF_THESE.format(
            fill=f"fill_value {np.datetime64(1, 'D')!r}",
            fill_kind="date",
            value_word="number",
            dtype="float64",
        ),
    ),
    "dtype, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "any", "dtype": np.int64},
        TypeError,
        DTYPE_NOT_FLAG.format(func="any", dtype="int64"),
    ),
    "fill out of the range, negative label": (
        np.array([0, -1, 2]),
        INTS,
        {"func": "sum", "fill_value": 300, "dtype": np.int8},
        ValueError,
        _out_of_range(300, "int8", -128, 127),
    ),
    "quantile, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "quantile", "q": 2},
        ValueError,
        QUANTILE_OUT_OF_RANGE,
    ),
    "percentile, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "nanpercentile", "q": 200},
        ValueError,
        PERCENTILE_OUT_OF_RANGE,
    ),
    "quantile method, negative label": (
        np.array([0, -1, 2]),
        FLOATS,
        {"func": "quantile", "method": "cubic"},
        ValueError,
        QUANTILE_METHOD_UNKNOWN.format(method="cubic", known=sorted(QUANTILE_METHODS)),
    ),
    "topk k, lengths": (GROUP_IDX, FLOATS[:2], {"func": "topk", "k": -1}, ValueError, TOPK_K_NEGATIVE.format(k=-1)),
    "position fill, lengths, skipping": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": "argmax", "fill_value": 2.0, "skip_negative_idx": True},
        TypeError,
        _POSITION_FILL,
    ),
    "position fill, labels of two dimensions with a negative one": (
        np.array([[0, -1, 1], [0, 0, 1]]),
        FLOATS,
        {"func": "argmax", "fill_value": 2.0, "size": (2, 2)},
        TypeError,
        _POSITION_FILL,
    ),
    "position fill, a list of values of another length": (
        GROUP_IDX,
        [1.0, 2.0],
        {"func": "argmax", "fill_value": 2.0},
        TypeError,
        _POSITION_FILL,
    ),
    "callable with a dtype, lengths": (
        GROUP_IDX,
        FLOATS[:2],
        {"func": np.ptp, "fill_value": 1.5, "dtype": np.int64},
        TypeError,
        _held(1.5, "a float", "int64"),
    ),
}

# the same along an axis: the reference answers an axis by its own function
_WRONG_TWICE_ALONG_AXIS = {
    "position fill, an axis of another length": (
        GROUP_IDX,
        np.ones((2, 4)),
        {"func": "argmax", "fill_value": 2.0, "axis": 1},
        TypeError,
        _POSITION_FILL,
    ),
    "dtype, an axis of another length": (
        GROUP_IDX,
        np.ones((4, 2)),
        {"func": "len", "dtype": np.float64, "axis": 0},
        TypeError,
        DTYPE_NOT_COUNT.format(func="len", dtype="float64"),
    ),
}


_ALL_WRONG_TWICE = {**_WRONG_TWICE, **_WRONG_TWICE_ALONG_AXIS}


@pytest.mark.parametrize("case", list(_ALL_WRONG_TWICE), ids=list(_ALL_WRONG_TWICE))
def test_call_wrong_twice_refused_for_its_fill_first(impl, case):
    """A call whose fill, dtype or argument is wrong and whose input is wrong
    as well is refused for the first in every backend - the order the
    compiled backend has to keep, since it refuses the type of a fill at
    typing, before it sees any data.  Labels of two dimensions, an axis, the
    skipping of negative labels and a list of values change nothing about it
    (the pure python backend takes no axis at all, and says so first; its
    labels of two dimensions it refuses after the fill)."""
    group_idx, values, kwargs, error, message = _ALL_WRONG_TWICE[case]
    _refused_alike(lambda: impl.aggregate(group_idx, values, **kwargs), error, message)


def test_list_of_values_asks_the_kind_of_the_fill_after_its_validation(impl):
    """A list of values has no dtype to ask the kind of a fill of before its
    validation: a date for a list of numbers is refused after it in every
    backend, and a list of another length for its length first."""
    date = np.datetime64(1, "D")
    _refused_alike(
        lambda: impl.aggregate(GROUP_IDX, [1.0, 2.0], func="sum", fill_value=date),
        ValueError,
        "group_idx and a must be of the same length, or a can be scalar",
    )
    _refused_alike(
        lambda: impl.aggregate(GROUP_IDX, [1.0, 2.0, 3.0], func="sum", fill_value=date),
        TypeError,
        f"fill_value {date!r} is a date, the values are numbers",
    )


@pytest.mark.parametrize(
    "case", [case for case in _WRONG_TWICE if not any(word in case for word in ("quantile", "percentile", "callable"))]
)
def test_reference_refuses_wrong_twice_for_its_fill_first(case):
    """The group loop of the reference keeps the order of the package (its
    quantile asks numpy, which knows no such words, and it knows no callable)."""
    group_idx, values, kwargs, error, message = _WRONG_TWICE[case]
    _refused_alike(lambda: aggregate_ref(group_idx, values, **kwargs), error, message)


def test_length_mismatch_said_alike(impl):
    """The pure python backend takes a single value as well, and says so in
    the words of the others (#256)."""
    _refused_alike(
        lambda: impl.aggregate(GROUP_IDX, FLOATS[:2], func="sum"),
        ValueError,
        "group_idx and a must be of the same length, or a can be scalar",
    )


# the functions whose result the derivation widens for a fill it does not
# hold, and the ones of integers it leaves as it is
_WIDENED = [
    "sum",
    "prod",
    "first",
    "last",
    "min",
    "max",
    "nansum",
    "nanprod",
    "nanfirst",
    "nanlast",
    "nanmin",
    "nanmax",
]


# (a result of the flags the values are holds a flag: the values handed out
# are bools, and so their fill)
_WIDENED_CALLS = [
    (func, values)
    for func in _WIDENED
    for values in (INTS, INTS8, INTS.astype(np.uint64), np.array([True, False, True]))
    if values.dtype != bool or func.removeprefix("nan") in ("sum", "prod")
]


@pytest.mark.parametrize(("func", "values"), _WIDENED_CALLS, ids=str)
@pytest.mark.parametrize("fill_value", [1.5, 0.1, 2.0, True, 7])
def test_derived_dtype_widens_for_fill_alike(impl, func, values, fill_value):
    """Without ``dtype=`` a fraction takes a result of integers to floats in
    every backend, as the numpy backend has always done - the numba backend
    used to cut it to an integer.  A whole float and an integer leave the
    dtype as it is."""
    want = npg_numpy.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value)
    got = impl.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value)
    assert got[1] == fill_value
    np.testing.assert_array_equal(np.asarray(got, dtype=want.dtype), want)
    if not is_purepy(impl):
        assert np.asarray(got).dtype == want.dtype
    if isinstance(fill_value, float) and not fill_value.is_integer():
        assert want.dtype == np.float64


def test_widened_answer_into_out():
    """The widened answer of the numba backend is the one its ``out=`` takes."""
    out = np.empty(3)
    got = npg_numba.aggregate(GROUP_IDX, INTS, func="sum", fill_value=1.5, out=out)
    assert got is out
    np.testing.assert_array_equal(out, [3.0, 1.5, 3.0])


@pytest.mark.parametrize("fill_value", [100, 200])
def test_derived_dtype_counts_the_rows_in_groups(impl, fill_value):
    """The sum of flags climbs its ladder with the number of the rows in
    groups - the skipped ones are in none - and refuses a fill the dtype it
    climbed to does not hold: 120 rows hold in int8, 130 would not."""
    if is_numba(impl) and fill_value > 127:
        pytest.xfail("numba counts the skipped rows for the ladder (#274)")
    group_idx = np.r_[np.zeros(120, int), -np.ones(10, int)]
    values = np.ones(130, bool)
    kwargs = {"func": "sum", "size": 2, "skip_negative_idx": True, "fill_value": fill_value}
    if fill_value <= 127:
        assert list(impl.aggregate(group_idx, values, **kwargs)) == [120, fill_value]
        return
    _refused_alike(
        lambda: impl.aggregate(group_idx, values, **kwargs), ValueError, _out_of_range(fill_value, "int8", -128, 127)
    )


@pytest.mark.parametrize(
    ("values", "kwargs"),
    [
        (INTS, {"func": "sum", "fill_value": 100, "dtype": np.int8}),
        (INTS, {"func": "sum", "fill_value": 1, "dtype": np.float32}),
        (FLOATS, {"func": "mean", "fill_value": 1.5, "dtype": np.complex128}),
        (INTS, {"func": "argmax", "dtype": np.int32}),
        (INTS, {"func": "argmin", "fill_value": 255, "dtype": np.uint8}),
        (INTS, {"func": "len", "fill_value": True, "dtype": np.int16}),
        (INTS, {"func": "any", "fill_value": 1}),
        (INTS, {"func": "all", "fill_value": np.True_, "dtype": bool}),
        (INTS, {"func": "anynan", "fill_value": False}),
        (INTS, {"func": "max", "fill_value": -128, "dtype": np.int8}),
    ],
    ids=str,
)
def test_fill_the_requested_dtype_holds(impl, values, kwargs):
    """A fill of the type of the requested dtype and inside its range is taken,
    in that dtype, as the group loop of the reference answers."""
    got = impl.aggregate(GROUP_IDX, values, **kwargs)
    want = aggregate_ref(GROUP_IDX, values, **kwargs)
    np.testing.assert_array_equal(np.asarray(got, dtype=want.dtype), want)
    if not is_purepy(impl):
        assert np.asarray(got).dtype == want.dtype


@pytest.mark.parametrize("func", ["mean", "median", "var", "sum", "max"])
def test_python_integer_beyond_int64_fills_floats(impl, func):
    """A python integer beyond 64 bits fills a result of floats as the float
    it is - the numba backend typed it as an integer and refused it, the numpy
    mean asked a nan of it."""
    got = impl.aggregate(GROUP_IDX, FLOATS, func=func, fill_value=2**70)
    assert got[1] == float(2**70)
    if not is_purepy(impl):
        assert np.asarray(got).dtype == np.float64
