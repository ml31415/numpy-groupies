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
    is_numpy,
    not_purepy,
    row,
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
# and the rows of these but the skipped one
POSITION_LABELS_KEPT = POSITION_LABELS[POSITION_LABELS >= 0]
POSITION_DATES_KEPT = POSITION_DATES[POSITION_LABELS >= 0]
# a value per row, the values of a group handed out, one answered by the kernel
# that takes the values as they are, ones answered on the ticks, and a position
NO_VALUE_FILL_FUNCS = ["cumsum", "sort", "max", "nanmax", "first", "mean", "nanmedian", "quantile", "sum", "argmax"]


def _nat_calls(dtype, funcs, **common):
    """The calls of ``funcs`` over :data:`NAT_TICKS` in ``dtype``, with the keywords handed over."""
    values = NAT_TICKS.view(dtype)
    return [
        row(values, func, group_idx=NAT_LABELS, size=5, **({"q": 0.5} if "quantile" in func else {}), **common)
        for func in funcs
    ]


def _fill_call(group_idx, kind, func, **kwargs):
    """A call of ``func`` over four values of ``kind``, with the keywords handed over, a size where the result has
    a cell per group and the q of a quantile."""
    if not has_one_result_per_item(func):
        kwargs["size"] = 3
    if func == "quantile":
        kwargs["q"] = 0.5
    return row(np.array([3, 5, 1, 2]).astype(kind), func, group_idx=group_idx, **kwargs)


# a NaT in a group of dates, on a coarse unit and on nanoseconds: the plain forms answer NaT, the nan forms leave it
# out, the mode never counts it
_NAT_IN_A_GROUP_OF_DATES = [*_nat_calls("M8[s]", NAT_DATE_FUNCS), *_nat_calls("M8[ns]", NAT_DATE_FUNCS)]

# a NaT in a group of durations, which numpy sums as well: the plain and the running forms carry it on, the nan
# forms leave it out
_NAT_IN_A_GROUP_OF_DURATIONS = [*_nat_calls("m8[s]", NAT_DURATION_FUNCS), *_nat_calls("m8[ns]", NAT_DURATION_FUNCS)]

# the median of an even group of durations is the middle of its two middles, cut towards zero
_MEDIAN_OF_AN_EVEN_GROUP_OF_DURATIONS = [
    row(np.array([1, 4, 2, 5, -5, -2], dtype="m8[s]"), "median", group_idx=np.array([0, 0, 1, 1, 2, 2])),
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
    row(EXTREME_TICKS, func, group_idx=np.array([0, 0, 1, 1])) for func in ("nanargmin", "nanargmax")
]

# the largest tick stands in for the NaT while a group is sorted: a group that holds that very tick as a value
# keeps it, and as many NaT as it had, in both orders
_SORT_OF_THE_LARGEST_TICK_BESIDE_NAT = [
    row(LARGEST_TICK_BESIDE_NAT, "sort", group_idx=np.array([0, 0, 1, 0, 2, 2, 2]), reverse=reverse)
    for reverse in (False, True)
]

# a unit with a count, which numba has no type of and hands to numpy: a kernel that takes temporal values as they
# are, a count (filled with a number), a function answered on the ticks, and a running one
_UNIT_WITH_A_COUNT = [
    row(values, func, group_idx=np.array([0, 0, 2, 2]), fill_value=0 if func == "len" else values[1])
    for values in (np.array([1, 3, 5, 4]).view("M8[2s]"), np.array([1, 3, 5, 4]).view("m8[7s]"))
    for func in ("max", "len", "mean", "cummin")
]


# a callable of the caller sees the values as they came, and its result comes back in the dtype asked for
def _first_value(values):
    return values[0]


_CALLABLE_OF_THE_CALLER = [
    row(np.array([1, 3], dtype="M8[s]"), _first_value, group_idx=np.array([0, 0]), dtype="M8[s]"),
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
    row(POSITION_DATES_KEPT, func, group_idx=POSITION_LABELS_KEPT, size=4, skip_negative_idx=False, **kwargs)
    for func in _DATE_POSITION_AND_COUNT_FUNCS
    for kwargs in _POSITION_AND_COUNT_KEYWORDS
]

# the same with a skipped row, which counts nothing and is named by no position
_POSITIONS_AND_COUNTS_OF_DATES_BESIDE_A_SKIPPED_ROW = [
    row(POSITION_DATES, func, group_idx=POSITION_LABELS, size=4, skip_negative_idx=True, **kwargs)
    for func in _DATE_POSITION_AND_COUNT_FUNCS
    for kwargs in _POSITION_AND_COUNT_KEYWORDS
]

# the fills that name a value of either kind, as the reference reads them: a whole number of ticks, and the missing
# value as a nan, of every type
_FILLS_NAMING_A_VALUE = (7, np.int32(7), True, np.nan, np.float32("nan"), np.array(7), np.array(np.nan))
# the functions of dates whose fill such a value is: those of NO_VALUE_FILL_FUNCS but the position, whose fill is
# a whole number of no kind, but the sort, which takes no fill, and but the running sum, the median and the sum,
# which numpy refuses of dates
_DATE_FUNCS_FILLED_WITH_A_VALUE = ("max", "nanmax", "first", "mean", "quantile")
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

# the nan forms of the running extremes fill as nanmax and nanmin do: the rows of a group before its first value that
# is no NaT (group 1 of NAT_LABELS), and of a group of nothing but NaT (group 2), hold NaT
_NAT_BEFORE_THE_FIRST_VALUE_OF_A_RUNNING_EXTREME = [
    *_nat_calls("M8[s]", ["nancummax", "nancummin"]),
    *_nat_calls("m8[s]", ["nancummax", "nancummin"]),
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
    *_NAT_BEFORE_THE_FIRST_VALUE_OF_A_RUNNING_EXTREME,
]


@xfail_when(
    lambda impl, values, func: is_numpy(impl) and values is EXTREME_TICKS and func == "nanargmax",
    reason="the numpy backend stands in the extreme ticks for NaT, which collide with timestamps of their own",
)
@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _ANSWERED_CALLS)
def test_matches_the_reference(impl, group_idx, values, func, kwargs):
    """Every backend answers what the group loop answers, in the dtype of the loop."""
    actual = impl.aggregate(group_idx, values, func=func, **kwargs)
    desired = aggregate_ref(group_idx, values, func=func, **kwargs)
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
    if func in ("all", "any"):
        # the plain forms: [NaT, 9s] all true, [NaT, 0s] one true, [NaT] true
        assert list(actual[:3]) == ([True, False, True] if func == "all" else [True, True, True])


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


# ---------------------------------------------------------------------------
# the answers checked by hand of small groups: the NaT in the reductions, the order statistics and sums of the
# durations, the dtype and the fill of the answer


@pytest.mark.parametrize("unit", ["s", "ns"])
@pytest.mark.parametrize("func", ["min", "max", "first", "last"])
def test_order_reductions_propagate_nat(impl, unit, func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "2011-01-15"], dtype=f"M8[{unit}]")
    actual = impl.aggregate(group_idx, a, func=func, size=2)
    assert actual.dtype == a.dtype
    desired = {
        # numpy propagates the NaT of a group into both extremes
        "min": ["NaT", "2011-01-15"],
        "max": ["NaT", "2011-02-01"],
        "first": ["2011-01-03", "2011-02-01"],
        "last": ["2011-01-01", "2011-01-15"],
    }[func]
    np.testing.assert_array_equal(actual, np.array(desired, dtype=a.dtype))


@pytest.mark.parametrize("unit", ["s", "ns"])
@pytest.mark.parametrize("func", ["nanmin", "nanmax", "nanfirst", "nanlast"])
def test_nan_order_reductions_skip_nat(impl, unit, func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT"], dtype=f"M8[{unit}]")
    actual = impl.aggregate(group_idx, a, func=func, size=2)
    desired = {
        "nanmin": ["2011-01-01", "2011-02-01"],
        "nanmax": ["2011-01-03", "2011-02-01"],
        "nanfirst": ["2011-01-03", "2011-02-01"],
        "nanlast": ["2011-01-01", "2011-02-01"],
    }[func]
    np.testing.assert_array_equal(actual, np.array(desired, dtype=a.dtype))


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_mode_skips_nat(impl, unit):
    """The mode has no nan variant, and the NaT is in no selection: it is
    never the most frequent value of a group, and a group of nothing but NaT
    has no mode at all - it keeps the fill value, which is the NaT of the
    unit for a value function like this one."""
    group_idx = np.array([0, 0, 0, 0, 1, 1])
    a = np.array(["2011-01-01", "NaT", "2011-01-01", "2011-01-03", "NaT", "NaT"], dtype=f"M8[{unit}]")
    actual = impl.aggregate(group_idx, a, func="mode", size=2)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, np.array(["2011-01-01", "NaT"], dtype=a.dtype))


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_argmin_and_argmax_fill_group_holding_nat(impl, unit):
    # a group holding a NaT has no minimum or maximum to name, so the plain
    # argreductions answer the fill value for it, like for a nan - and the
    # nan variants skip it
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "NaT", "2011-02-01"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="argmin", size=2)) == [-1, -1]
    assert list(impl.aggregate(group_idx, a, func="argmax", size=2)) == [-1, -1]
    assert list(impl.aggregate(group_idx, a, func="argmax", size=2, fill_value=7)) == [7, 7]
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [2, 4]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 4]


def test_nan_argreductions_of_temporal_group_skip_nat(impl):
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(["2020-03-15", "NaT", "2020-01-01", "2020-05-05", "2020-02-02", "2020-04-04"], dtype="datetime64[s]")
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [2, 4]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 3]
    # and the float nanarg skips the nan as well - the two agree
    f = np.array([2.0, np.nan, 1.0, 4.0, 3.0, 5.0])
    for func in ("nanargmin", "nanargmax"):
        ours = list(impl.aggregate(group_idx, f, func=func, size=2))
        numpy = [int(getattr(np, func)(f[group_idx == g])) + int(np.flatnonzero(group_idx == g)[0]) for g in range(2)]
        assert ours == numpy


@pytest.mark.parametrize(
    ("group_idx", "a", "desired_min", "desired_max"),
    [
        # a group that holds nothing but NaT has nothing to name, and answers
        # the fill value - like the plain forms of a group without any item;
        # the group 1 names the positions of its extremes
        pytest.param(
            [0, 0, 1, 1], ["NaT", "NaT", "2020-01-01", "2020-02-01"], [-1, 2], [-1, 3], id="group of NaT alone"
        ),
        # the positions are the ones of the input - the NaT at the position 3
        # is skipped, and does not shift the positions behind it
        pytest.param(
            [0, 0, 1, 1, 1],
            ["NaT", "2020-01-01", "2020-03-01", "NaT", "2020-02-01"],
            [1, 4],
            [1, 2],
            id="positions of input",
        ),
    ],
)
def test_nan_argreductions_of_temporal_group_name_positions_of_input(impl, group_idx, a, desired_min, desired_max):
    group_idx = np.array(group_idx)
    a = np.array(a, dtype="datetime64[s]")
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == desired_min
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == desired_max


@xfail_when(
    is_numpy,
    reason="the numpy backend stands in the extreme ticks for NaT, which collide with timestamps of their own",
)
def test_nan_argreductions_of_temporal_group_skip_nat_beside_extreme_ticks(impl):
    hi, lo = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    group_idx = np.array([0, 0, 1, 1])
    a = np.array(
        [np.datetime64(hi, "ns"), "NaT", "NaT", np.datetime64(lo + 1, "ns")],
        dtype="M8[ns]",
    )
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [0, 3]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 3]


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_allnan_and_anynan_read_nat(impl, unit):
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array(["2011-01-01", "NaT", "2011-02-01", "2011-03-01", "NaT"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="allnan", size=3)) == [False, False, True]
    assert list(impl.aggregate(group_idx, a, func="anynan", size=3)) == [True, False, True]


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_nunique_counts_nat_once(impl, unit):
    group_idx = np.array([0, 0, 0, 1])
    a = np.array(["2011-01-01", "NaT", "2011-01-01", "NaT"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="nunique", size=2)) == [2, 1]
    assert list(impl.aggregate(group_idx, a, func="nannunique", size=2)) == [1, 0]


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_len_ignores_nothing(impl, unit):
    group_idx = np.array([0, 0, 1, 1])
    a = np.array(["2011-01-01", "NaT", "NaT", "2011-02-01"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="len", size=2)) == [2, 2]
    assert list(impl.aggregate(group_idx, a, func="nanlen", size=2)) == [1, 1]


def test_timedelta_median(impl):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([120, 31, 59, 1, 2], dtype="m8[s]")
    actual = impl.aggregate(group_idx, a, func="median", size=2)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, np.array([59, 1], dtype=a.dtype))
    # an even group averages its middles exactly and cuts the half towards
    # zero, as np.median does: (1 + 4) / 2 is 2, (2 + 5) / 2 is 3, and
    # (-5 + -2) / 2 is -3
    for pair, middle in (([1, 4], 2), ([2, 5], 3), ([-5, -2], -3)):
        values = np.array(pair, dtype="m8[s]")
        actual_even = impl.aggregate(np.array([0, 0]), values, func="median", size=1)
        assert int(np.asarray(actual_even).view(np.int64)[0]) == middle == int(np.median(values).view(np.int64))


def test_timedelta_median_nat_poisons(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array([1, "NaT", 7], dtype="m8[s]")
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="median", size=2), np.array(["NaT", 7], dtype=a.dtype)
    )
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="nanmedian", size=2), np.array([1, 7], dtype=a.dtype)
    )


def test_datetime_quantile_propagates_nat(impl):
    # the plain quantile of numpy propagates the NaT of its group, the nan
    # variant leaves it out
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(["2020-01-01", "NaT", "2020-03-01", "2020-01-01", "2020-02-01", "2020-04-01"], dtype="M8[s]")
    actual = impl.aggregate(group_idx, a, func="quantile", q=0.5, size=2)
    assert np.isnat(actual[0])
    assert actual[1] == np.datetime64("2020-02-01", "s")
    actual_nan = impl.aggregate(group_idx, a, func="nanquantile", q=0.5, size=2)
    assert actual_nan[0] == np.datetime64("2020-01-31", "s")  # the middle of the two values that are left
    assert actual_nan[1] == np.datetime64("2020-02-01", "s")


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_timedelta_sum(impl, func):
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array([1, 2, "NaT", 5, "NaT"], dtype="m8[s]")
    actual = impl.aggregate(group_idx, a, func=func, size=3)
    assert actual.dtype == a.dtype
    if func == "sum":
        # numpy adds NaT into a temporal sum, and the answer is NaT
        np.testing.assert_array_equal(actual, np.array([3, "NaT", "NaT"], dtype=a.dtype))
    else:
        np.testing.assert_array_equal(actual, np.array([3, 5, 0], dtype=a.dtype))


@pytest.mark.parametrize("func", ["cumsum", "nancumsum"])
def test_timedelta_cumsum_propagates_nat(impl, func):
    # numpy propagates NaT through the accumulation of temporal input, the
    # nan variant included
    group_idx = np.array([0, 0, 0, 0])
    a = np.array([1, "NaT", 5, 7], dtype="m8[s]")
    actual = impl.aggregate(group_idx, a, func=func, size=1)
    np.testing.assert_array_equal(actual, np.array([1, "NaT", "NaT", "NaT"], dtype=a.dtype))


def test_datetime_sort_puts_nat_last(impl):
    group_idx = np.array([0, 0, 0, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "NaT"], dtype="M8[s]")
    actual = impl.aggregate(group_idx, a, func="sort", size=2)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, np.array(["2011-01-01", "2011-01-03", "NaT", "NaT"], dtype="M8[s]"))


def test_timedelta_cummax_carries_nat(impl):
    group_idx = np.array([0, 0, 0, 0])
    a = np.array([5, "NaT", 1, 7], dtype="m8[s]")
    actual = impl.aggregate(group_idx, a, func="cummax", size=1)
    np.testing.assert_array_equal(actual, np.array([5, "NaT", "NaT", "NaT"], dtype=a.dtype))


def test_array_collects_values(impl):
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array(["2011-01-01", "NaT", "2011-03-01", "2011-02-01", "NaT"], dtype="M8[s]")
    actual = impl.aggregate(group_idx, a, func="array", size=2)
    assert len(actual) == 2
    np.testing.assert_array_equal(np.asarray(actual[0]), np.array(["2011-01-01", "NaT"], dtype="M8[s]"))
    np.testing.assert_array_equal(np.asarray(actual[1]), np.array(["2011-03-01", "2011-02-01", "NaT"], dtype="M8[s]"))


@pytest.mark.parametrize("unit", ["M8[s]", "M8[ns]", "m8[s]", "m8[ns]"])
def test_unit_of_input_is_unit_of_result(impl, unit):
    group_idx = np.array([0, 0, 1, 1])
    if unit.startswith("M8"):
        a = np.array(["2011-01-01", "2011-06-01", "NaT", "2011-03-01"], dtype=unit)
    else:
        a = np.array([10, 20, "NaT", 15], dtype=unit)
    for func in ["min", "max", "mean", "first", "last", "sort"]:
        assert impl.aggregate(group_idx, a, func=func, size=2).dtype == np.dtype(unit)


def test_empty_groups_return_nat_by_default(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    for func in ["min", "max", "mean", "first", "last"]:
        actual = impl.aggregate(group_idx, a, func=func, size=4)
        assert np.isnat(actual[2])
        assert np.isnat(actual[3])


def test_user_fill_value_dates_empties(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    actual = impl.aggregate(group_idx, a, func="min", size=2, fill_value=np.datetime64("2000-01-01", "s"))
    assert actual[1] == np.datetime64("2000-01-01", "s")


def test_user_fill_value_int_is_tick(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    actual = impl.aggregate(group_idx, a, func="min", size=2, fill_value=0)
    assert actual[1] == np.datetime64("1970-01-01", "s")


# np.timedelta64 subclasses np.integer: as a number it reaches int(), which
# drops its unit and refuses NaT and units coarser than nanoseconds
@pytest.mark.parametrize("func", DURATION_FILL_FUNCS)
def test_duration_fill_reads_own_unit(impl, func):
    group_idx = np.array([0, 0])
    a = np.array([10, 20], dtype=np.int64).view("m8[s]")
    # seconds of the fill stay seconds where values count seconds
    actual = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64(5, "s"))
    assert actual[1] == np.timedelta64(5, "s")
    # finer unit read in unit of values where it holds it exactly
    actual = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64(5_000_000_000, "ns"))
    assert actual[1] == np.timedelta64(5, "s")
    # unit of input is unit of answer
    actual = impl.aggregate(group_idx, a.astype("m8[ns]"), func=func, size=2, fill_value=np.timedelta64(5, "s"))
    assert actual[1] == np.timedelta64(5_000_000_000, "ns")


@pytest.mark.parametrize("func", NAT_FILL_FUNCS)
def test_date_fill_reads_own_unit(impl, func):
    group_idx = np.array([0, 0])
    a = np.asarray(["2011-01-01", "2011-01-02"], dtype="M8[s]")
    fine = np.datetime64("2012-01-01T00:00:00", "ns")
    # nanoseconds of the fill read in unit of values, which holds them exactly
    actual = impl.aggregate(group_idx, a, func=func, size=2, fill_value=fine)
    assert actual[1] == np.datetime64("2012-01-01T00:00:00", "s")
    actual = impl.aggregate(group_idx, a.astype("M8[ns]"), func=func, size=2, fill_value=fine)
    assert actual[1] == fine


@pytest.mark.parametrize("dtype", ["m8[s]", "M8[s]", "m8[ns]"])
@pytest.mark.parametrize("func", NAT_FILL_FUNCS)
def test_nat_fill_is_missing_tick(impl, func, dtype):
    group_idx = np.array([0, 0])
    if dtype.startswith("M"):
        a = np.asarray(["2011-01-01", "2011-01-02"], dtype=dtype)
    else:
        a = np.array([10, 20], dtype=np.int64).view(dtype)
    actual = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.asarray("NaT", dtype=dtype)[()])
    assert actual.dtype == a.dtype
    assert not np.isnat(actual[0])
    assert np.isnat(actual[1])


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_nat_fill_of_duration_sum(impl, func):
    # sums fill empty group with zero of unit by default, so caller NaT has to
    # arrive as NaT tick and not as tick number
    group_idx = np.array([0, 0])
    a = np.array([10, 20], dtype=np.int64).view("m8[s]")
    actual = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64("NaT", "s"))
    assert np.isnat(actual[1])  # NaT compares unequal to everything, itself included


@pytest.mark.parametrize("func", DURATION_FILL_FUNCS)
def test_duration_fill_reaches_empty_groups_only(impl, func):
    group_idx = np.array([0, 0, 2])  # group 1 holds no value at all
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    actual = impl.aggregate(group_idx, a, func=func, size=3, fill_value=np.timedelta64(5, "s"))
    plain = impl.aggregate(group_idx, a, func=func, size=3)
    # groups holding values answer what their values answer
    np.testing.assert_array_equal(actual[[0, 2]], plain[[0, 2]])
    # only empty group answers the fill
    assert actual[1] == np.timedelta64(5, "s")


def test_nan_forms_of_all_nat_group_return_fill(impl):
    # group of nothing but NaT is empty to nan forms and keeps caller fill,
    # where plain forms answer the NaT they found
    group_idx = np.array([0, 0, 1, 2])
    a = np.asarray(["2011-01-01", "NaT", "NaT", "2011-01-04"], dtype="M8[ns]")
    fill = np.datetime64("2012-01-01T00:00:00.000000005", "ns")
    for func in ("nanmin", "nanmax", "nanfirst", "nanlast", "nanmean"):
        actual = impl.aggregate(group_idx, a, func=func, size=3, fill_value=fill)
        assert actual[0] == np.datetime64("2011-01-01", "ns")  # NaT left out
        assert actual[1] == fill  # group 1 holds nothing nan forms can use
        assert not np.isnat(actual[2])
    for func in ("min", "max", "mean"):
        actual = impl.aggregate(group_idx, a, func=func, size=3, fill_value=fill)
        assert np.isnat(actual[0])  # NaT poisons plain form of its group
        assert np.isnat(actual[1])  # group of nothing but NaT is no choice
        assert not np.isnat(actual[2])
    actual = impl.aggregate(group_idx, a, func="first", size=3, fill_value=fill)
    assert actual[0] == np.datetime64("2011-01-01", "ns")  # first form answers real value
    assert np.isnat(actual[1])  # group 1 holds nothing but NaT


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_duration_fill_of_sum_reaches_empty_group(impl, func):
    # sums start accumulation at zero of the unit and place their fill behind
    # the loop - group without values keeps caller fill, not start of accumulation
    group_idx = np.array([0, 0, 2])
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    actual = impl.aggregate(group_idx, a, func=func, size=3, fill_value=np.timedelta64(5, "s"))
    np.testing.assert_array_equal(actual, np.array([30, 5, 30], dtype="m8[s]"))


def test_custom_callable_sees_values(impl):
    # a callable of the caller's own sees the values as they came - and its
    # result comes back in the dtype the call asks for
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-03-01"], dtype="M8[s]")
    seen = impl.aggregate(group_idx, a, func=lambda x: x[0], size=1, dtype="M8[s]")
    assert seen[0] == np.datetime64("2011-01-01", "s")


@pytest.mark.parametrize("reverse", [False, True])
def test_sort_keeps_largest_tick_beside_nat(impl, reverse):
    """The largest tick stands in for the NaT while a group is sorted - a group
    that holds that very tick as a value keeps it, and as many NaT as it had."""
    largest, nat = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    a = np.array([largest, nat, 0, 5, largest, nat, largest], dtype=np.int64).view("M8[ns]")
    group_idx = np.array([0, 0, 1, 0, 2, 2, 2])
    actual = impl.aggregate(group_idx, a, func="sort", reverse=reverse).view(np.int64)
    if reverse:
        desired = [nat, largest, 0, 5, nat, largest, largest]
    else:
        desired = [5, largest, 0, nat, largest, largest, nat]
    np.testing.assert_array_equal(actual, desired)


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
_THREE_DURATIONS = np.array([10, 20, 30], dtype="m8[s]")
_SKIPPED_MIDDLE = np.array([0, -1, 2])
_FIVE_SECONDS = np.timedelta64(5, "s")
_DURATION_FILLS_OF_POSITIONS_AND_COUNTS_BESIDE_A_SKIPPED_ROW = [
    row(_THREE_DURATIONS, func, group_idx=_SKIPPED_MIDDLE, size=3, fill_value=_FIVE_SECONDS, skip_negative_idx=True)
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
# the sort takes no fill, of dates and durations neither: a skipped row keeps its own value
_FILLS_OF_THE_SORT = [
    _fill_call(np.array([0, 2, 0, -1]), kind, "sort", fill_value=fill_value, skip_negative_idx=True)
    for kind, fill_value in (("M8[s]", 7), ("m8[s]", np.nan), ("m8[s]", np.timedelta64(1000, "ms")))
]

_REFUSED_CALLS = [
    *_REFUSED_BY_NUMPY,
    *_FILLS_OF_THE_SORT,
    *_UNKNOWN_QUANTILE_METHOD,
    *_FILL_OF_THE_OTHER_KIND,
    *_DURATION_FILLS_OF_POSITIONS_AND_COUNTS,
    *_DURATION_FILLS_OF_POSITIONS_AND_COUNTS_BESIDE_A_SKIPPED_ROW,
    *_FILLS_NAMING_NO_TEMPORAL_VALUE,
    *_FILLS_NAMING_NO_TEMPORAL_VALUE_BESIDE_A_SKIPPED_LABEL,
]


@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _REFUSED_CALLS)
def test_refuses_what_the_reference_refuses(impl, group_idx, values, func, kwargs):
    """Every backend refuses what the group loop refuses, in the same words."""
    assert_refuses_alike(
        partial(impl.aggregate, group_idx, values, func=func, **kwargs),
        partial(aggregate_ref, group_idx, values, func=func, **kwargs),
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
