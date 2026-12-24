"""datetime64 and timedelta64 values in the numpy and numba backends: NaT in the
reductions, the order statistics and sums of durations, the dtype and fill of the
answer, and the refusals numpy shares.  Pure python knows no temporal values.

The exact arithmetic of the ticks: :mod:`.test_temporal_ticks`; the bare kernels:
:mod:`.kernels.test_temporal`.
"""

import re
from functools import partial

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.functions import has_one_result_per_item
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_refuses_alike,
    assert_same_result,
    is_numpy,
    not_purepy,
    xfail_when,
)
from numpy_groupies.validation import KERNEL_NO_NUMBA_TYPE, SCALAR_INPUT_REFUSED

pytestmark = not_purepy("the pure python backend knows no datetime64 or timedelta64 values")

# the datetime64 cases run on a coarse unit and on nanoseconds - the ns ticks
# are the ones float64 cannot represent exactly
DTYPES = ["M8[s]", "M8[ns]", "m8[s]", "m8[ns]"]

# the functions whose answer is a value of the input for both kinds: the
# package refuses the sum and the median of dates on the words of numpy, and
# answers the mean of dates on the ticks although numpy itself refuses it
NAT_FILL_FUNCS = ["min", "max", "first", "last", "mean"]
# the sum of durations answers a value of the input as well, where the sum of
# dates names nothing
DURATION_FILL_FUNCS = [*NAT_FILL_FUNCS, "sum", "nansum"]

NAT = np.iinfo(np.int64).min
# the ticks of dates and durations with a NaT inside a group (0), first and last in one where it is the most
# frequent value (1), alone in one (2) and in none, beside a repeated value (3); group 4 holds no value.  The
# middles of the groups without their NaT are halves, one of them negative
NAT_LABELS = np.array([0, 1, 0, 2, 1, 3, 0, 1, 2, 3, 1, 3])
NAT_TICKS = np.array([-30, NAT, NAT, NAT, 60, 5, 11, 15, NAT, 5, NAT, 4])
# the functions of dates whose answer the NaT decides: the plain forms take it, the nan forms leave it out, and
# the mode counts it never (the positions and the counts: _POSITIONS_AND_COUNTS_OF_DATES)
NAT_DATE_FUNCS = [
    *NAT_FILL_FUNCS,
    *["sort", "mode", "allnan", "anynan", "quantile"],
    *["nanmin", "nanmax", "nanfirst", "nanlast", "nanmean", "nanquantile"],
]
# and of durations, which numpy sums as well
NAT_DURATION_FUNCS = [*NAT_FILL_FUNCS, "sort", "median", "nanmedian", "sum", "nansum", "cumsum", "nancumsum", "cummax"]
# a date at a whole second in nanoseconds, and one of five nanoseconds, which no coarser unit holds
WHOLE_SECOND_IN_NS = np.datetime64("2012-01-01T00:00:00", "ns")
NANOSECOND_DATE = np.datetime64(5, "ns")
LARGEST = np.iinfo(np.int64).max
# the largest tick beside NaT, the smallest tick, in groups of their own and with values between
EXTREME_TICKS = np.array([LARGEST, NAT, NAT, NAT + 1]).view("M8[ns]")
LARGEST_TICK_BESIDE_NAT = np.array([LARGEST, NAT, 0, 5, LARGEST, NAT, LARGEST]).view("M8[ns]")


# the labels of the positions and the counts of dates: a NaT, a group of nothing but NaT, an absent group and a
# skipped row
POSITION_LABELS = np.array([0, 0, 0, 1, 1, 3, -1, 0])
POSITION_DATES = np.array(
    ["2021-01-03", "NaT", "2021-01-05", "NaT", "NaT", "2021-01-02", "2021-01-09", "2021-01-01"], "M8[D]"
)
# a value per row, the values of a group handed out, one answered by the kernel
# that takes the values as they are, ones answered on the ticks, and a position
NO_VALUE_FILL_FUNCS = ["cumsum", "sort", "max", "nanmax", "first", "mean", "nanmedian", "quantile", "sum", "argmax"]


def _nat_calls(dtype, funcs, **common):
    """The calls of ``funcs`` over :data:`NAT_TICKS` in ``dtype``, with the keywords handed over."""
    values = NAT_TICKS.view(dtype)
    return [
        (NAT_LABELS, values, {"func": func, "size": 5, **({"q": 0.5} if "quantile" in func else {}), **common})
        for func in funcs
    ]


def _fill_call(group_idx, kind, func, **kwargs):
    """A call of ``func`` over four values of ``kind``, with the keywords handed over, a size where the result has
    a cell per group and the q of a quantile."""
    kwargs = {"func": func, **kwargs}
    if not has_one_result_per_item(func):
        kwargs["size"] = 3
    if func == "quantile":
        kwargs["q"] = 0.5
    return group_idx, np.array([3, 5, 1, 2]).astype(kind), kwargs


# a NaT in a group of dates, on a coarse unit and on nanoseconds: the plain forms answer NaT, the nan forms leave it
# out, the mode never counts it
_NAT_IN_A_GROUP_OF_DATES = [*_nat_calls("M8[s]", NAT_DATE_FUNCS), *_nat_calls("M8[ns]", NAT_DATE_FUNCS)]

# a NaT in a group of durations, which numpy sums as well: the plain and the running forms carry it on, the nan
# forms leave it out
_NAT_IN_A_GROUP_OF_DURATIONS = [*_nat_calls("m8[s]", NAT_DURATION_FUNCS), *_nat_calls("m8[ns]", NAT_DURATION_FUNCS)]

# the median of an even group of durations is the middle of its two middles, cut towards zero
_MEDIAN_OF_AN_EVEN_GROUP_OF_DURATIONS = [
    (np.array([0, 0, 1, 1, 2, 2]), np.array([1, 4, 2, 5, -5, -2], dtype="m8[s]"), {"func": "median"}),
]

# the functions whose fill the empty group 4 of NAT_LABELS takes, and of the nan forms also the group 2 of nothing
# but NaT: of durations, and of dates
_NAT_DURATION_FILL_FUNCS = [*DURATION_FILL_FUNCS, "nanmin", "nanmean"]
_NAT_DATE_FILL_FUNCS = [*NAT_FILL_FUNCS, "nanmin", "nanmax", "nanfirst", "nanlast", "nanmean"]

# a fill in the unit of the values is the value of the groups it fills
_FILL_IN_THE_UNIT_OF_THE_VALUES = [
    *_nat_calls("m8[s]", _NAT_DURATION_FILL_FUNCS, fill_value=np.timedelta64(5, "s")),
    *_nat_calls("M8[ns]", _NAT_DATE_FILL_FUNCS, fill_value=NANOSECOND_DATE),
]

# a fill in another unit is read in the unit of the values: one of a finer unit that the values hold exactly, and
# one of a coarser unit
_FILL_IN_ANOTHER_UNIT = [
    *_nat_calls("m8[s]", _NAT_DURATION_FILL_FUNCS, fill_value=np.timedelta64(5_000_000_000, "ns")),
    *_nat_calls("M8[s]", _NAT_DATE_FILL_FUNCS, fill_value=WHOLE_SECOND_IN_NS),
    *_nat_calls("m8[ns]", _NAT_DURATION_FILL_FUNCS, fill_value=np.timedelta64(5, "s")),
]

# a fill of NaT is the missing value: the groups it fills hold NaT
_NAT_AS_THE_FILL = [
    *_nat_calls("m8[s]", _NAT_DURATION_FILL_FUNCS, fill_value=np.timedelta64("NaT", "s")),
    *_nat_calls("m8[ns]", _NAT_DURATION_FILL_FUNCS, fill_value=np.timedelta64("NaT", "ns")),
    *_nat_calls("M8[s]", _NAT_DATE_FILL_FUNCS, fill_value=np.datetime64("NaT", "s")),
]

# a whole number as the fill of dates is a number of ticks: 0 is the epoch
_TICKS_AS_THE_FILL = _nat_calls("M8[s]", _NAT_DATE_FILL_FUNCS, fill_value=0)

# the nan positions leave out a NaT beside the extreme ticks, which the numpy backend stands in for it
_NAN_POSITIONS_BESIDE_THE_EXTREME_TICKS = [
    (np.array([0, 0, 1, 1]), EXTREME_TICKS, {"func": func}) for func in ("nanargmin", "nanargmax")
]

# the largest tick stands in for the NaT while a group is sorted: a group that holds that very tick as a value
# keeps it, and as many NaT as it had, in both orders
_SORT_OF_THE_LARGEST_TICK_BESIDE_NAT = [
    (np.array([0, 0, 1, 0, 2, 2, 2]), LARGEST_TICK_BESIDE_NAT, {"func": "sort", "reverse": reverse})
    for reverse in (False, True)
]

# a unit with a count, which numba has no type of and hands to numpy: a kernel that takes temporal values as they
# are, a count (filled with a number), a function answered on the ticks, and a running one
_UNIT_WITH_A_COUNT = [
    (np.array([0, 0, 2, 2]), values, {"func": func, "fill_value": 0 if func == "len" else values[1]})
    for values in (np.array([1, 3, 5, 4]).view("M8[2s]"), np.array([1, 3, 5, 4]).view("m8[7s]"))
    for func in ("max", "len", "mean", "cummin")
]

# a callable of the caller sees the values as they came, and its result comes back in the dtype asked for
_CALLABLE_OF_THE_CALLER = [
    (np.array([0, 0]), np.array([1, 3], dtype="M8[s]"), {"func": lambda values: values[0], "dtype": "M8[s]"}),
]

# the positions and the counts of dates, whatever the fill and the dtype: the numba backend answers them with the
# kernel that takes dates as they are, the numpy backend on their ticks
_DATE_POSITION_AND_COUNT_FUNCS = (
    *("argmin", "argmax", "nanargmin", "nanargmax"),
    *("len", "nanlen", "nunique", "nannunique"),
)
_POSITION_AND_COUNT_KEYWORDS = ({}, {"fill_value": 7}, {"dtype": np.int32}, {"fill_value": 7, "dtype": np.int32})

# a group holding a NaT answers the fill of the plain forms, as for a nan; the nan forms leave the NaT out
_POSITIONS_AND_COUNTS_OF_DATES = [
    (
        POSITION_LABELS[POSITION_LABELS >= 0],
        POSITION_DATES[POSITION_LABELS >= 0],
        {"func": func, "size": 4, "skip_negative_idx": False, **kwargs},
    )
    for func in _DATE_POSITION_AND_COUNT_FUNCS
    for kwargs in _POSITION_AND_COUNT_KEYWORDS
]

# the same with a skipped row, which counts nothing and is named by no position
_POSITIONS_AND_COUNTS_OF_DATES_BESIDE_A_SKIPPED_ROW = [
    (POSITION_LABELS, POSITION_DATES, {"func": func, "size": 4, "skip_negative_idx": True, **kwargs})
    for func in _DATE_POSITION_AND_COUNT_FUNCS
    for kwargs in _POSITION_AND_COUNT_KEYWORDS
]

# the fills that name a value of either kind, as the reference reads them: a whole number of ticks, and the missing
# value as a nan, of every type
_FILLS_NAMING_A_VALUE = (7, np.int32(7), True, np.nan, np.float32("nan"), np.array(7), np.array(np.nan))
# the functions of dates whose fill such a value is: those of NO_VALUE_FILL_FUNCS but the position, whose fill is
# a whole number of no kind, and but the running sum, the median and the sum, which numpy refuses of dates
_DATE_FUNCS_FILLED_WITH_A_VALUE = ("sort", "max", "nanmax", "first", "mean", "quantile")
# the functions of durations whose fill such a value is: numpy sums durations, and takes their median
_DURATION_FUNCS_FILLED_WITH_A_VALUE = (*_DATE_FUNCS_FILLED_WITH_A_VALUE, "cumsum", "nanmedian", "sum")

# a fill that names a duration is taken - and one in another unit: the empty group holds it, and a row of a skipped
# label of the functions with a result per row
_FILLS_NAMING_A_DURATION = [
    _fill_call(np.array([0, 2, 0, -1]), "m8[s]", func, fill_value=fill_value, skip_negative_idx=True)
    for func in _DURATION_FUNCS_FILLED_WITH_A_VALUE
    for fill_value in (*_FILLS_NAMING_A_VALUE, np.timedelta64(1000, "ms"))
]

# a fill that names a date is taken the same way - and one in another unit
_FILLS_NAMING_A_DATE = [
    _fill_call(np.array([0, 2, 0, -1]), "M8[s]", func, fill_value=fill_value, skip_negative_idx=True)
    for func in _DATE_FUNCS_FILLED_WITH_A_VALUE
    for fill_value in (*_FILLS_NAMING_A_VALUE, np.datetime64(1000, "ms"))
]

# the calls of temporal values the reference answers: labels, values and keywords
_ANSWERED_CALLS = [
    *_NAT_IN_A_GROUP_OF_DATES,
    *_NAT_IN_A_GROUP_OF_DURATIONS,
    *_MEDIAN_OF_AN_EVEN_GROUP_OF_DURATIONS,
    *_FILL_IN_THE_UNIT_OF_THE_VALUES,
    *_FILL_IN_ANOTHER_UNIT,
    *_NAT_AS_THE_FILL,
    *_TICKS_AS_THE_FILL,
    *_NAN_POSITIONS_BESIDE_THE_EXTREME_TICKS,
    *_SORT_OF_THE_LARGEST_TICK_BESIDE_NAT,
    *_UNIT_WITH_A_COUNT,
    *_CALLABLE_OF_THE_CALLER,
    *_POSITIONS_AND_COUNTS_OF_DATES,
    *_POSITIONS_AND_COUNTS_OF_DATES_BESIDE_A_SKIPPED_ROW,
    *_FILLS_NAMING_A_DURATION,
    *_FILLS_NAMING_A_DATE,
]


def _call_id(call):
    """The id of a call: the dtype of the values and the keywords, a function by its name."""
    _, values, kwargs = call
    return f"{values.dtype}-" + ",".join(f"{key}={getattr(value, '__name__', value)}" for key, value in kwargs.items())


@xfail_when(
    lambda impl, call: is_numpy(impl) and call[1] is EXTREME_TICKS and call[2]["func"] == "nanargmax",
    reason="the numpy backend stands in the extreme ticks for NaT, which collide with timestamps of their own",
)
@pytest.mark.parametrize("call", _ANSWERED_CALLS, ids=_call_id)
def test_matches_the_reference(impl, call):
    """Every backend answers what the group loop answers, in the dtype of the loop."""
    group_idx, values, kwargs = call
    actual = impl.aggregate(group_idx, values, **kwargs)
    desired = aggregate_ref(group_idx, values, **kwargs)
    np.testing.assert_array_equal(actual, desired, strict=True)


# a big-endian column of dates answers as the native one
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]", ">M8[s]"])
@pytest.mark.parametrize("func", ["argmin", "argmax"])
def test_plain_argreductions_take_nat_like_nan(impl, func, kind):
    # a NaT and a nan answer the same: the group holding one takes the fill
    # value, the others the position of their extreme - wherever the missing
    # value sits in its group, first, last or between
    group_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4])
    ticks = np.array([15, -1, 1, 5, 2, 4, 6, -1, -1, -1, 3, 2])
    missing = ticks == -1
    floats = np.where(missing, np.nan, ticks.astype(float))
    temporal = np.where(missing, np.iinfo(np.int64).min, ticks).astype(kind)
    # the default fill reaches the kernel that takes temporal values as they
    # are, a number the ticks, and a dtype of the caller the ticks as well
    for kwargs in ({}, {"fill_value": -1}, {"fill_value": 9}, {"fill_value": 9, "dtype": np.int32}):
        desired = impl.aggregate(group_idx, floats, func=func, size=6, **kwargs)
        actual = impl.aggregate(group_idx, temporal, func=func, size=6, **kwargs)
        np.testing.assert_array_equal(actual, desired)
        assert actual.dtype == desired.dtype
        np.testing.assert_array_equal(actual, aggregate_ref(group_idx, temporal, func=func, size=6, **kwargs))


@pytest.mark.parametrize("fill_value", [-1, 9])
@pytest.mark.parametrize("func", ["argmin", "argmax"])
def test_plain_argreductions_take_nat_like_nan_along_axis(impl, func, fill_value):
    # every slice beside the axis has groups of its own: a NaT poisons the
    # group of its slice and no other
    group_idx = np.array([0, 0, 1, 2])
    ticks = np.array([[1, 5, 3, 2], [4, -1, 6, -1], [-1, 7, 8, 9]])
    missing = ticks == -1
    floats = np.where(missing, np.nan, ticks.astype(float))
    temporal = np.where(missing, np.iinfo(np.int64).min, ticks).view("M8[s]")
    desired = impl.aggregate(group_idx, floats, func=func, axis=1, size=4, fill_value=fill_value)
    actual = impl.aggregate(group_idx, temporal, func=func, axis=1, size=4, fill_value=fill_value)
    np.testing.assert_array_equal(actual, desired)


# nanargmin/nanargmax skip NaT, as nanmin/nanmax do. numpy's nanarg forms do not
# (numpy/numpy#5222); this deviation is on purpose.


def test_nan_argreductions_of_temporal_group_differ_from_numpy(impl):
    # the deviation pinned: should numpy change, this test says so
    group_idx = np.array([0, 0, 0])
    a = np.array(["2020-03-15", "NaT", "2020-01-01"], dtype="datetime64[s]")
    assert np.nanargmin(a) == 1  # numpy names the NaT
    assert np.nanmin(a) == np.datetime64("2020-01-01", "s")  # and skips it here
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=1)) == [2]
    # the plain form answers the fill value, as for a nan
    assert np.argmin(a) == 1
    assert list(impl.aggregate(group_idx, a, func="argmin", size=1)) == [-1]


@pytest.mark.parametrize("kind", DTYPES)
@pytest.mark.parametrize("func", ["all", "any", "nanall", "nanany"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_all_and_any_take_nat_as_truthy_like_nan(impl, func, kind, skip):
    # a NaT is true like the nan of floats, and like numpy reads it - the zero
    # duration and the epoch are the false values - and the nan forms leave
    # it out as they leave a nan out.  The floats with a nan in the
    # place of the NaT, and the reference, which asks numpy, are the measure
    nat = np.iinfo(np.int64).min
    group_idx = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5])
    ticks = np.array([nat, 9, nat, 0, nat, 0, 0, 5, 7, 0])
    if skip:
        # (a skipped row in no group, whatever it holds)
        group_idx[-1] = -1
    temporal = ticks.view(kind)
    floats = np.where(ticks == nat, np.nan, ticks.astype(float))
    kwargs = {"size": 6, "skip_negative_idx": skip}
    actual = impl.aggregate(group_idx, temporal, func=func, **kwargs)
    np.testing.assert_array_equal(actual, impl.aggregate(group_idx, floats, func=func, **kwargs))
    np.testing.assert_array_equal(actual, aggregate_ref(group_idx, temporal, func=func, **kwargs))


@pytest.mark.parametrize("method", ["linear", "lower", "higher", "nearest", "midpoint"])
@pytest.mark.parametrize("q", [0.0, 0.1, 0.25, 1 / 3, 0.5, 0.6, 0.75, 0.9, 1.0])
@pytest.mark.parametrize("func", ["quantile", "percentile"])
def test_temporal_quantile_matches_reference(impl, rng, func, method, q):
    # exact between two ticks and cut towards zero, as the mean and the median;
    # numpy differs by a tick where it anchors at the upper one
    # (numpy/numpy#33692): [31s, 59s, 120s] at 0.75 is 89s here, 90s in numpy
    ticks = np.r_[rng.integers(-(10**18), 10**18, 24), -6 * 10**18 - 7, 6 * 10**18 + 3, 120, 31, 59]
    group_idx = np.r_[rng.integers(0, 3, 24), 3, 3, 4, 4, 4]
    kwargs = {"q": 100 * q if func == "percentile" else q, "method": method, "size": 6}
    for unit in ("M8[ns]", "m8[ns]"):
        a = ticks.astype(np.int64).view(unit)
        actual = impl.aggregate(group_idx, a, func=func, **kwargs)
        np.testing.assert_array_equal(actual, aggregate_ref(group_idx, a, func=func, **kwargs))


def test_array_collects_values(impl):
    """The collecting function hands out the dates of every group, NaT among them, in their dtype."""
    actual = impl.aggregate(NAT_LABELS, NAT_TICKS.view("M8[s]"), func="array", size=5)
    assert_same_result(actual, aggregate_ref(NAT_LABELS, NAT_TICKS.view("M8[s]"), func="array", size=5), "array")


# ---------------------------------------------------------------------------
# the refusals

# the quantile and the percentile are not among the refusals of dates: numpy
# computes them of a datetime64 (numpy/numpy#11620, closed with
# numpy/numpy#11627), while the median it cannot - it adds two middles, and
# numpy has no addition of datetime64 values
_DATETIME_REFUSED = [
    "sum",
    "prod",
    "cumsum",
    "cumprod",
    "median",
    "var",
    "std",
    "skew",
    "kurt",
    "trapezoid",
    "sumofsquares",
]
_TIMEDELTA_REFUSED = ["prod", "cumprod", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"]
# the positions and the counts, which a duration names none of
POSITION_AND_COUNT_FUNCS = ["argmin", "argmax", "nanargmin", "nanargmax", "len", "nunique"]

# what numpy refuses of dates and of durations
_REFUSED_BY_NUMPY = [*_nat_calls("M8[s]", _DATETIME_REFUSED), *_nat_calls("m8[s]", _TIMEDELTA_REFUSED)]

# the methods numpy knows are the ones the package knows
_UNKNOWN_QUANTILE_METHOD = _nat_calls("M8[s]", ["quantile"], method="weibull")

# a fill of the other kind: astype across kinds re-reads ticks - five seconds become 1970-01-05 - which fills
# nothing
_FILL_OF_THE_OTHER_KIND = [
    *_nat_calls("m8[s]", NAT_FILL_FUNCS, fill_value=np.datetime64("2012-01-01", "s")),
    *_nat_calls("M8[s]", NAT_FILL_FUNCS, fill_value=np.timedelta64(5, "s")),
]

# a duration names no position and no count - writing its tick into the int64 answer, or bending the answer into
# the dtype of the fill, would swallow the fill (along an axis: test_fill_dtype_rule)
_DURATION_FILLS_OF_POSITIONS_AND_COUNTS = _nat_calls(
    "m8[s]", POSITION_AND_COUNT_FUNCS, fill_value=np.timedelta64(5, "s")
)

# the same with a skipped row, where the mark of an absent group could stand in for the fill on its way
_DURATION_FILLS_OF_POSITIONS_AND_COUNTS_BESIDE_A_SKIPPED_ROW = [
    (
        np.array([0, -1, 2]),
        np.array([10, 20, 30], dtype="m8[s]"),
        {"func": func, "size": 3, "fill_value": np.timedelta64(5, "s"), "skip_negative_idx": True},
    )
    for func in POSITION_AND_COUNT_FUNCS
]

# the fills that name no value of either kind: a fraction of a tick, an infinity, a string, a sequence
_FILLS_NAMING_NO_VALUE = (2.5, -0.5, np.float32(1.5), np.inf, np.array(2.5), "5", [1])

# a fill that names no date and no duration is refused with one TypeError before any stage reads it
_FILLS_NAMING_NO_TEMPORAL_VALUE = [
    _fill_call(np.array([0, 1, 0, 1]), kind, func, fill_value=fill_value, skip_negative_idx=False)
    for kind in ("M8[s]", "m8[s]")
    for func in NO_VALUE_FILL_FUNCS
    for fill_value in _FILLS_NAMING_NO_VALUE
]

# the same with a skipped label
_FILLS_NAMING_NO_TEMPORAL_VALUE_BESIDE_A_SKIPPED_LABEL = [
    _fill_call(np.array([0, -1, 0, 1]), kind, func, fill_value=fill_value, skip_negative_idx=True)
    for kind in ("M8[s]", "m8[s]")
    for func in NO_VALUE_FILL_FUNCS
    for fill_value in _FILLS_NAMING_NO_VALUE
]

# the calls of temporal values the reference refuses: labels, values and keywords, nothing about the refusal
_REFUSED_CALLS = [
    *_REFUSED_BY_NUMPY,
    *_UNKNOWN_QUANTILE_METHOD,
    *_FILL_OF_THE_OTHER_KIND,
    *_DURATION_FILLS_OF_POSITIONS_AND_COUNTS,
    *_DURATION_FILLS_OF_POSITIONS_AND_COUNTS_BESIDE_A_SKIPPED_ROW,
    *_FILLS_NAMING_NO_TEMPORAL_VALUE,
    *_FILLS_NAMING_NO_TEMPORAL_VALUE_BESIDE_A_SKIPPED_LABEL,
]


@pytest.mark.parametrize("call", _REFUSED_CALLS, ids=_call_id)
def test_refuses_what_the_reference_refuses(impl, call):
    """Every backend refuses what the group loop refuses, in the same words."""
    group_idx, values, kwargs = call
    assert_refuses_alike(
        partial(impl.aggregate, group_idx, values, **kwargs), partial(aggregate_ref, group_idx, values, **kwargs)
    )


@pytest.mark.parametrize("values", [np.array([1, 3, 5], dtype="M8[2s]"), np.array([1, 3, 5], dtype=np.longdouble)])
def test_kernel_refuses_values_numba_has_no_type_of(values):
    """The python call of a kernel takes no values numba has no type of, in the words of the package."""
    if values.dtype == np.float64:
        pytest.skip("the longdouble of this platform is a float64")
    with pytest.raises(NotImplementedError, match=re.escape(KERNEL_NO_NUMBA_TYPE.format(dtype=values.dtype.name))):
        npg_numba.max(np.array([0, 0, 1]), values)


# ---------------------------------------------------------------------------
# scalar temporal input


def test_timedelta_scalar_sum(impl):
    actual = impl.aggregate(np.array([0, 0, 1]), np.timedelta64(5, "s"), func="sum", size=2)
    np.testing.assert_array_equal(actual, np.array([10, 5], dtype="m8[s]"))
    assert actual.dtype == np.dtype("m8[s]")


def test_temporal_scalar_len(impl):
    actual = impl.aggregate(np.array([0, 0, 1]), np.datetime64("2021-01-01"), func="len", size=2)
    np.testing.assert_array_equal(actual, [2, 1])


@pytest.mark.parametrize("func", ["mean", "median", "min", "first", "nansum"])
@pytest.mark.parametrize("value", [np.timedelta64(5, "s"), np.datetime64("2021-01-01")], ids=["duration", "date"])
def test_temporal_scalar_is_refused_like_number(impl, func, value):
    """A single date or duration stands for a column where a single number
    does - for the sum and the count, and for nothing that needs the values."""
    with pytest.raises(ValueError, match=re.escape(SCALAR_INPUT_REFUSED)):
        impl.aggregate(np.array([0, 0, 1]), value, func=func, size=2)
