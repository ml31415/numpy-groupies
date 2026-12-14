"""The datetime64 and timedelta64 support of the numpy and numba backends.

Temporal input never reaches the kernels as datetime values: the wrapper of
``temporal`` takes it apart into its int64 ticks and turns the results back.
The tests pin the semantics that emerge - the NaT propagation of the plain
reductions, the skipping of the nan variants, the order statistics of the
durations, the unit of the answer, and the refusals numpy shares - and they
run them over the aggregate entry points of both numpy based backends.  The
pure python backend knows no temporal types: without numpy there are none, and
it refuses the values of the dtypes by name, so its parameterizations are
skipped here.

The exact arithmetic of the ticks has a module of its own
(:mod:`.test_temporal_ticks`), and the bare kernels of the numba backend
another (:mod:`.kernels.test_temporal`).
"""

from fractions import Fraction

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.functions import answers_one_per_item
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.temporal import TEMPORAL_NAT_FILL, resolve_temporal_fill_tick
from numpy_groupies.tests.helpers import impl_name, is_numba

pytestmark = pytest.mark.usefixtures("skip_purepy")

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


def is_datetime(a):
    return np.asarray(a).dtype.kind == "M"


# ---------------------------------------------------------------------------
# the reductions and their NaT semantics


@pytest.mark.parametrize("unit", ["s", "ns"])
@pytest.mark.parametrize("func", ["min", "max", "first", "last"])
def test_order_reductions_propagate_nat(impl, unit, func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "2011-01-15"], dtype=f"M8[{unit}]")
    res = impl.aggregate(group_idx, a, func=func, size=2)
    assert res.dtype == a.dtype
    expected = {
        # numpy propagates the NaT of a group into both extremes
        "min": ["NaT", "2011-01-15"],
        "max": ["NaT", "2011-02-01"],
        "first": ["2011-01-03", "2011-02-01"],
        "last": ["2011-01-01", "2011-01-15"],
    }[func]
    np.testing.assert_array_equal(res, np.array(expected, dtype=a.dtype))


@pytest.mark.parametrize("unit", ["s", "ns"])
@pytest.mark.parametrize("func", ["nanmin", "nanmax", "nanfirst", "nanlast"])
def test_nan_order_reductions_skip_nat(impl, unit, func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT"], dtype=f"M8[{unit}]")
    res = impl.aggregate(group_idx, a, func=func, size=2)
    expected = {
        "nanmin": ["2011-01-01", "2011-02-01"],
        "nanmax": ["2011-01-03", "2011-02-01"],
        "nanfirst": ["2011-01-03", "2011-02-01"],
        "nanlast": ["2011-01-01", "2011-02-01"],
    }[func]
    np.testing.assert_array_equal(res, np.array(expected, dtype=a.dtype))


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_mode_skips_nat(impl, unit):
    """The mode has no nan variant, and the NaT is in no selection: it is
    never the most frequent value of a group, and a group of nothing but NaT
    has no mode at all - it keeps the fill value, which is the NaT of the
    unit for a value function like this one."""
    group_idx = np.array([0, 0, 0, 0, 1, 1])
    a = np.array(["2011-01-01", "NaT", "2011-01-01", "2011-01-03", "NaT", "NaT"], dtype=f"M8[{unit}]")
    res = impl.aggregate(group_idx, a, func="mode", size=2)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array(["2011-01-01", "NaT"], dtype=a.dtype))


def test_mode_of_temporal_input_can_be_asked_for_in_ticks(impl):
    """The ticks the caller asked for are the ticks the mode counted."""
    group_idx = np.array([0, 0, 0, 1])
    a = np.array(["2011-01-01", "2011-01-01", "2011-01-03", "2011-01-05"], dtype="M8[s]")
    ticks = impl.aggregate(group_idx, a, func="mode", size=2, dtype=np.int64)
    np.testing.assert_array_equal(ticks, np.array([1293840000, 1294185600], dtype=np.int64))


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_argmin_and_argmax_fill_group_holding_nat(impl, unit):
    # a group holding a NaT has no minimum or maximum to name, so the plain
    # argreductions answer the fill value for it, like for a nan - and the
    # nan variants skip it (#244)
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "NaT", "2011-02-01"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="argmin", size=2)) == [-1, -1]
    assert list(impl.aggregate(group_idx, a, func="argmax", size=2)) == [-1, -1]
    assert list(impl.aggregate(group_idx, a, func="argmax", size=2, fill_value=7)) == [7, 7]
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [2, 4]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 4]


@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
@pytest.mark.parametrize("func", ["argmin", "argmax"])
def test_plain_argreductions_take_nat_like_nan(impl, func, kind):
    # a NaT and a nan answer the same: the group holding one takes the fill
    # value, the others the position of their extreme - wherever the missing
    # value sits in its group, first, last or between (#244)
    group_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4])
    ticks = np.array([15, -1, 1, 5, 2, 4, 6, -1, -1, -1, 3, 2])
    missing = ticks == -1
    floats = np.where(missing, np.nan, ticks.astype(float))
    temporal = np.where(missing, np.iinfo(np.int64).min, ticks).view(kind)
    # the default fill reaches the kernel that takes temporal values as they
    # are, a number the ticks, and a dtype of the caller the ticks as well
    for kwargs in ({}, {"fill_value": -1}, {"fill_value": 9}, {"fill_value": 9, "dtype": np.int32}):
        expected = impl.aggregate(group_idx, floats, func=func, size=6, **kwargs)
        actual = impl.aggregate(group_idx, temporal, func=func, size=6, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, aggregate_ref(group_idx, temporal, func=func, size=6, **kwargs))


@pytest.mark.parametrize("fill_value", [-1, 9])
@pytest.mark.parametrize("func", ["argmin", "argmax"])
def test_plain_argreductions_take_nat_like_nan_along_axis(impl, func, fill_value):
    # every slice beside the axis has groups of its own: a NaT poisons the
    # group of its slice and no other (#244)
    group_idx = np.array([0, 0, 1, 2])
    ticks = np.array([[1, 5, 3, 2], [4, -1, 6, -1], [-1, 7, 8, 9]])
    missing = ticks == -1
    floats = np.where(missing, np.nan, ticks.astype(float))
    temporal = np.where(missing, np.iinfo(np.int64).min, ticks).view("M8[s]")
    expected = impl.aggregate(group_idx, floats, func=func, axis=1, size=4, fill_value=fill_value)
    actual = impl.aggregate(group_idx, temporal, func=func, axis=1, size=4, fill_value=fill_value)
    np.testing.assert_array_equal(actual, expected)


def test_nan_argreductions_of_temporal_group_skip_nat(impl):
    # the nan forms skip the missing value, and that is a deliberate
    # deviation from numpy: np.nanargmin and np.nanargmax do not skip a NaT
    # of a datetime64, they answer its position like the plain forms, while
    # np.nanmin and np.nanmax of the very same dtype do skip it.  numpy
    # closed the report of that inconsistency as fixed (numpy/numpy#5222),
    # while its own closing output still shows the nanarg forms answering
    # the NaT position where the float nanarg skips - so the contract of the
    # nan forms wins here: they skip, for every dtype.
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(["2020-03-15", "NaT", "2020-01-01", "2020-05-05", "2020-02-02", "2020-04-04"], dtype="datetime64[s]")
    # the nan forms name the extreme among the values that are left: the
    # smallest of the group 0 is 2020-01-01 at the position 2, the largest
    # is 2020-03-15 at the position 0 - and the group 1 holds no NaT, so it
    # names the position of its own extremes, 2020-02-02 and 2020-05-05
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [2, 4]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 3]
    # and the float nanarg skips the nan as well - the two agree
    f = np.array([2.0, np.nan, 1.0, 4.0, 3.0, 5.0])
    for func in ("nanargmin", "nanargmax"):
        ours = list(impl.aggregate(group_idx, f, func=func, size=2))
        numpy = [int(getattr(np, func)(f[group_idx == g])) + int(np.flatnonzero(group_idx == g)[0]) for g in range(2)]
        assert ours == numpy


def test_nan_argreductions_of_temporal_group_differ_from_numpy(impl):
    # the deviation itself, pinned: numpy answers the position of the NaT
    # for the nanarg forms of a datetime64, and the package names the
    # extreme among the values that are left.  If numpy ever changes that,
    # this test says so - and the deviation can go with it.
    group_idx = np.array([0, 0, 0])
    a = np.array(["2020-03-15", "NaT", "2020-01-01"], dtype="datetime64[s]")
    assert np.nanargmin(a) == 1  # numpy names the NaT
    assert np.nanmin(a) == np.datetime64("2020-01-01", "s")  # and skips it here
    # the package skips it in both - the nanarg form names the smallest of
    # the values that are left, the position 2
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=1)) == [2]
    # the plain form deviates as well: numpy names the NaT, the package has
    # no minimum to name and answers the fill value, as for a nan (#244)
    assert np.argmin(a) == 1
    assert list(impl.aggregate(group_idx, a, func="argmin", size=1)) == [-1]


@pytest.mark.parametrize("trial", range(25))
def test_nan_argreductions_of_temporal_group_match_reference(impl, rng, trial):
    # the reference of the suite computes the nan argreductions the way the
    # contract of the nan forms says: it filters the missing values out and
    # takes the plain argmin over the values that are left, at the positions
    # they sit at in the input - a construction numpy's own nanargmin of a
    # datetime64 cannot stand for, since it does not skip.  Both backends
    # match it over data drawn at random, NaT included, whole NaT groups
    # included - those answer the fill value on both sides.
    n = int(rng.integers(1, 30))
    groups = int(rng.integers(1, 6))
    group_idx = rng.integers(0, groups, n)
    a = rng.integers(-(10**7), 10**7, n).astype("M8[s]")
    a[rng.random(n) < 0.3] = np.datetime64("NaT", "s")
    for func in ("nanargmin", "nanargmax"):
        ours = np.asarray(impl.aggregate(group_idx, a, func=func, size=groups))
        want = np.asarray(aggregate_ref(group_idx, a, func=func, size=groups))
        np.testing.assert_array_equal(ours, want)


def test_nan_argreductions_of_temporal_group_answer_fill_of_empty_one(impl):
    # a group that holds nothing but NaT has nothing to name, and answers the
    # fill value - like the plain forms of a group without any item
    group_idx = np.array([0, 0, 1, 1])
    a = np.array(["NaT", "NaT", "2020-01-01", "2020-02-01"], dtype="datetime64[s]")
    # the group 0 holds nothing but NaT and answers the fill value - the
    # group 1 holds 2020-01-01 at the position 2 and 2020-02-01 at the
    # position 3, so it names the one of its extremes
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [-1, 2]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [-1, 3]


def test_nan_argreductions_of_temporal_group_keep_positions_of_input(impl, request):
    # the positions the nan argreductions name are the ones of the input -
    # the values they skip do not shift them
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array(
        ["NaT", "2020-01-01", "2020-03-01", "NaT", "2020-02-01"],
        dtype="datetime64[s]",
    )
    # the group 0 holds 2020-01-01 at the position 1, the group 1 holds
    # 2020-02-01 at the position 4 - the NaT of the group 1 at the position 3
    # is skipped, and the position of 2020-03-01 at the position 2 is the
    # largest of the values that are left
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [1, 4]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [1, 2]
    # the numpy backend stands in a sentinel for the NaT of a row while it
    # reduces - the smallest tick for the nanargmax and the largest one for
    # the nanargmin - and both sentinels are timestamps of their own: the
    # largest ns tick is 2262-04-11T23:47:16.854775807, the smallest one
    # 1677-09-21T00:12:43.145224193.  A group that holds such a value gets
    # the position of the NaT answered where the tie of the sentinel keeps
    # the first of the equal values.  The numba backend has no sentinel: it
    # skips the NaT where it finds it.
    if impl_name(impl) == "numpy":
        # the mark is strict: should the backend answer the right positions
        # one day, the test fails and asks for the mark to go - a silent
        # xfail would hide the fix
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                reason="the sentinels of the numpy backend collide with timestamps of their own",
            )
        )
    hi, lo = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    group_idx = np.array([0, 0, 1, 1])
    a = np.array(
        [np.datetime64(hi, "ns"), "NaT", "NaT", np.datetime64(lo + 1, "ns")],
        dtype="M8[ns]",
    )
    # the nanargmin of the group 0 names the position of the largest tick -
    # the one the sentinel of the backend would stand in for - and the
    # nanargmax of the group 1 the one of the smallest tick but the NaT
    assert list(impl.aggregate(group_idx, a, func="nanargmin", size=2)) == [0, 3]
    assert list(impl.aggregate(group_idx, a, func="nanargmax", size=2)) == [0, 3]


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_allnan_and_anynan_read_nat(impl, unit):
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array(["2011-01-01", "NaT", "2011-02-01", "2011-03-01", "NaT"], dtype=f"M8[{unit}]")
    assert list(impl.aggregate(group_idx, a, func="allnan", size=3)) == [False, False, True]
    assert list(impl.aggregate(group_idx, a, func="anynan", size=3)) == [True, False, True]


@pytest.mark.parametrize("kind", DTYPES)
@pytest.mark.parametrize("func", ["all", "any", "nanall", "nanany"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_all_and_any_take_nat_as_truthy_like_nan(impl, func, kind, skip):
    # a NaT is true like the nan of floats, and like numpy reads it - the zero
    # duration and the epoch are the false values - and the nan forms leave
    # it out as they leave a nan out (#281).  The floats with a nan in the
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
    got = impl.aggregate(group_idx, temporal, func=func, **kwargs)
    np.testing.assert_array_equal(got, impl.aggregate(group_idx, floats, func=func, **kwargs))
    np.testing.assert_array_equal(got, aggregate_ref(group_idx, temporal, func=func, **kwargs))
    if func in ("all", "any"):
        # the plain forms: [NaT, 9s] all true, [NaT, 0s] one true, [NaT] true
        assert list(got[:3]) == ([True, False, True] if func == "all" else [True, True, True])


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


# ---------------------------------------------------------------------------
# the order statistics and the sums of the durations


def test_timedelta_median(impl):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([120, 31, 59, 1, 2], dtype="m8[s]")
    res = impl.aggregate(group_idx, a, func="median", size=2)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array([59, 1], dtype=a.dtype))
    # an even group averages its middles exactly and cuts the half towards
    # zero, as np.median does (#282): (1 + 4) / 2 is 2, (2 + 5) / 2 is 3, and
    # (-5 + -2) / 2 is -3
    for pair, middle in (([1, 4], 2), ([2, 5], 3), ([-5, -2], -3)):
        values = np.array(pair, dtype="m8[s]")
        res_even = impl.aggregate(np.array([0, 0]), values, func="median", size=1)
        assert int(np.asarray(res_even).view(np.int64)[0]) == middle == int(np.median(values).view(np.int64))


def test_timedelta_median_nat_poisons(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array([1, "NaT", 7], dtype="m8[s]")
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="median", size=2), np.array(["NaT", 7], dtype=a.dtype)
    )
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="nanmedian", size=2), np.array([1, 7], dtype=a.dtype)
    )


@pytest.mark.parametrize("q, want", [(0.0, 31), (0.25, 45), (0.5, 59), (0.75, 89), (1.0, 120)])
def test_timedelta_quantile_linear(impl, q, want):
    # the linear method on the sorted group [31, 59, 120]: the quantile of
    # 0.75 falls half way between the 59 and the 120, 89.5, cut towards zero
    # to 89 like the mean and the median - numpy answers 90 there, the upper
    # one minus the cut half of the difference (numpy/numpy#33692)
    group_idx = np.array([0, 0, 0])
    a = np.array([120, 31, 59], dtype="m8[s]")
    res = impl.aggregate(group_idx, a, func="quantile", q=q, size=1)
    assert int(np.asarray(res).view(np.int64)[0]) == want
    res_pct = impl.aggregate(group_idx, a, func="percentile", q=100 * q, size=1)
    assert int(np.asarray(res_pct).view(np.int64)[0]) == want


@pytest.mark.parametrize("method", ["linear", "lower", "higher", "nearest", "midpoint"])
@pytest.mark.parametrize("q", [0.0, 0.1, 0.25, 1 / 3, 0.5, 0.6, 0.75, 0.9, 1.0])
def test_temporal_quantile_is_exact_value_cut_towards_zero(impl, rng, method, q):
    # the quantile of temporal values interpolates between the two ticks it
    # falls between, exactly, and cuts the fraction of a tick towards zero -
    # the rule of the mean and the median, measured against the python
    # integers over values of every size (the ticks of a nanosecond timestamp
    # are around 1.6e18, far beyond the window a float64 holds exactly).
    # numpy's own quantile differs by a tick where it anchors at the upper
    # tick (numpy/numpy#33692); the methods that pick a tick are numpy's
    group_idx = rng.integers(0, 3, 24)
    scale = 10**18
    ticks = rng.integers(-scale, scale, 24).astype(np.int64)
    for unit in ("M8[ns]", "m8[ns]"):
        a = ticks.view(unit)
        res = impl.aggregate(group_idx, a, func="quantile", q=q, method=method, size=3)
        for g in range(3):
            mask = group_idx == g
            if not mask.any():
                continue
            ordered = sorted(int(tick) for tick in ticks[mask])
            position = q * (len(ordered) - 1)
            low, high = int(np.floor(position)), min(int(np.ceil(position)), len(ordered) - 1)
            if method in ("lower", "higher", "nearest") or low == high:
                want = int(np.quantile(a[mask], q, method=method).view(np.int64))
            else:
                fraction = Fraction(1, 2) if method == "midpoint" else Fraction(position - low)
                want = int(ordered[low] + (ordered[high] - ordered[low]) * fraction)
            assert int(np.asarray(res).view(np.int64)[g]) == want, (unit, method, q, g)


@pytest.mark.parametrize("method", ["linear", "lower", "higher", "nearest", "midpoint"])
def test_temporal_percentile_answers_like_reference(impl, method):
    # the percentile is the quantile of the fraction of a hundred, the
    # quantile the reference spells out on the python integers
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2020-01-01", "2020-05-01", "2020-03-01", "2020-02-01", "2020-06-01"], dtype="M8[s]")
    for q in (0.0, 25.0, 50.0, 75.0, 100.0):
        res = impl.aggregate(group_idx, a, func="percentile", q=q, method=method, size=2)
        for g in range(2):
            mask = group_idx == g
            want = aggregate_ref(np.zeros(int(mask.sum()), dtype=int), a[mask], func="percentile", q=q, method=method)
            assert res[g] == want[0], (method, q, g)


def test_datetime_quantile_propagates_nat(impl):
    # the plain quantile of numpy propagates the NaT of its group, the nan
    # variant leaves it out
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(["2020-01-01", "NaT", "2020-03-01", "2020-01-01", "2020-02-01", "2020-04-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="quantile", q=0.5, size=2)
    assert np.isnat(res[0])
    assert res[1] == np.datetime64("2020-02-01", "s")
    res_nan = impl.aggregate(group_idx, a, func="nanquantile", q=0.5, size=2)
    assert res_nan[0] == np.datetime64("2020-01-31", "s")  # the middle of the two values that are left
    assert res_nan[1] == np.datetime64("2020-02-01", "s")


def test_temporal_quantile_refuses_unknown_method(impl):
    # the methods numpy knows are the ones the package knows
    group_idx = np.array([0, 0])
    a = np.array(["2020-01-01", "2020-02-01"], dtype="M8[s]")
    with pytest.raises(ValueError, match="unknown interpolation method"):
        impl.aggregate(group_idx, a, func="quantile", q=0.5, method="weibull", size=1)


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_timedelta_sum(impl, func):
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array([1, 2, "NaT", 5, "NaT"], dtype="m8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=3)
    assert res.dtype == a.dtype
    if func == "sum":
        # numpy adds NaT into a temporal sum, and the answer is NaT
        np.testing.assert_array_equal(res, np.array([3, "NaT", "NaT"], dtype=a.dtype))
    else:
        np.testing.assert_array_equal(res, np.array([3, 5, 0], dtype=a.dtype))


@pytest.mark.parametrize("func", ["cumsum", "nancumsum"])
def test_timedelta_cumsum_propagates_nat(impl, func):
    # numpy propagates NaT through the accumulation of temporal input, the
    # nan variant included
    group_idx = np.array([0, 0, 0, 0])
    a = np.array([1, "NaT", 5, 7], dtype="m8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=1)
    np.testing.assert_array_equal(res, np.array([1, "NaT", "NaT", "NaT"], dtype=a.dtype))


def test_datetime_sort_puts_nat_last(impl):
    group_idx = np.array([0, 0, 0, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "NaT"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="sort", size=2)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array(["2011-01-01", "2011-01-03", "NaT", "NaT"], dtype="M8[s]"))


def test_timedelta_cummax_carries_nat(impl):
    group_idx = np.array([0, 0, 0, 0])
    a = np.array([5, "NaT", 1, 7], dtype="m8[s]")
    res = impl.aggregate(group_idx, a, func="cummax", size=1)
    np.testing.assert_array_equal(res, np.array([5, "NaT", "NaT", "NaT"], dtype=a.dtype))


def test_array_collects_values(impl):
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array(["2011-01-01", "NaT", "2011-03-01", "2011-02-01", "NaT"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="array", size=2)
    assert len(res) == 2
    np.testing.assert_array_equal(np.asarray(res[0]), np.array(["2011-01-01", "NaT"], dtype="M8[s]"))
    np.testing.assert_array_equal(np.asarray(res[1]), np.array(["2011-03-01", "2011-02-01", "NaT"], dtype="M8[s]"))


# ---------------------------------------------------------------------------
# the dtype and the fill value of the answer


@pytest.mark.parametrize("unit", ["M8[s]", "M8[ns]", "m8[s]", "m8[ns]"])
def test_unit_of_input_is_unit_of_answer(impl, unit):
    group_idx = np.array([0, 0, 1, 1])
    if unit.startswith("M8"):
        a = np.array(["2011-01-01", "2011-06-01", "NaT", "2011-03-01"], dtype=unit)
    else:
        a = np.array([10, 20, "NaT", 15], dtype=unit)
    for func in ["min", "max", "mean", "first", "last", "sort"]:
        assert impl.aggregate(group_idx, a, func=func, size=2).dtype == np.dtype(unit)


def test_empty_groups_answer_nat_by_default(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    for func in ["min", "max", "mean", "first", "last"]:
        res = impl.aggregate(group_idx, a, func=func, size=4)
        assert np.isnat(res[2])
        assert np.isnat(res[3])


def test_user_fill_value_dates_empties(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="min", size=2, fill_value=np.datetime64("2000-01-01", "s"))
    assert res[1] == np.datetime64("2000-01-01", "s")


def test_user_fill_value_int_is_tick(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-02-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="min", size=2, fill_value=0)
    assert res[1] == np.datetime64("1970-01-01", "s")


# np.timedelta64 subclasses np.integer: as a number it reaches int(), which
# drops its unit and refuses NaT and units coarser than nanoseconds (#205)
@pytest.mark.parametrize("func", DURATION_FILL_FUNCS)
def test_duration_fill_reads_own_unit(impl, func):
    group_idx = np.array([0, 0])
    a = np.array([10, 20], dtype=np.int64).view("m8[s]")
    # seconds of the fill stay seconds where values count seconds
    res = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64(5, "s"))
    assert res[1] == np.timedelta64(5, "s")
    # finer unit read in unit of values, np.astype truncates
    res = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64(5, "ns"))
    assert res[1] == np.timedelta64(0, "s")
    # unit of input is unit of answer
    res = impl.aggregate(group_idx, a.astype("m8[ns]"), func=func, size=2, fill_value=np.timedelta64(5, "s"))
    assert res[1] == np.timedelta64(5_000_000_000, "ns")


@pytest.mark.parametrize("func", NAT_FILL_FUNCS)
def test_date_fill_reads_own_unit(impl, func):
    group_idx = np.array([0, 0])
    a = np.asarray(["2011-01-01", "2011-01-02"], dtype="M8[s]")
    fine = np.datetime64("2012-01-01T00:00:00.000000005", "ns")
    # nanoseconds of the fill read in unit of values; what does not fit into
    # one second is gone (np.astype truncates, it does not round) - same
    # conversion as the answer of the group itself
    res = impl.aggregate(group_idx, a, func=func, size=2, fill_value=fine)
    assert res[1] == np.datetime64("2012-01-01T00:00:00", "s")
    res = impl.aggregate(group_idx, a.astype("M8[ns]"), func=func, size=2, fill_value=fine)
    assert res[1] == fine


@pytest.mark.parametrize("dtype", ["m8[s]", "M8[s]", "m8[ns]"])
@pytest.mark.parametrize("func", NAT_FILL_FUNCS)
def test_nat_fill_is_missing_tick(impl, func, dtype):
    group_idx = np.array([0, 0])
    if dtype.startswith("M"):
        a = np.asarray(["2011-01-01", "2011-01-02"], dtype=dtype)
    else:
        a = np.array([10, 20], dtype=np.int64).view(dtype)
    res = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.asarray("NaT", dtype=dtype)[()])
    assert res.dtype == a.dtype
    assert not np.isnat(res[0])
    assert np.isnat(res[1])


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_nat_fill_of_duration_sum(impl, func):
    # sums fill empty group with zero of unit by default, so caller NaT has to
    # arrive as NaT tick and not as tick number
    group_idx = np.array([0, 0])
    a = np.array([10, 20], dtype=np.int64).view("m8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=2, fill_value=np.timedelta64("NaT", "s"))
    assert np.isnat(res[1])  # NaT compares unequal to everything, itself included


@pytest.mark.parametrize("func", DURATION_FILL_FUNCS)
def test_duration_fill_reaches_empty_groups_only(impl, func):
    group_idx = np.array([0, 0, 2])  # group 1 holds no value at all
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=3, fill_value=np.timedelta64(5, "s"))
    plain = impl.aggregate(group_idx, a, func=func, size=3)
    # groups holding values answer what their values answer
    np.testing.assert_array_equal(res[[0, 2]], plain[[0, 2]])
    # only empty group answers the fill
    assert res[1] == np.timedelta64(5, "s")


def test_nan_forms_of_all_nat_group_answer_fill(impl):
    # group of nothing but NaT is empty to nan forms and keeps caller fill,
    # where plain forms answer the NaT they found
    group_idx = np.array([0, 0, 1, 2])
    a = np.asarray(["2011-01-01", "NaT", "NaT", "2011-01-04"], dtype="M8[ns]")
    fill = np.datetime64("2012-01-01T00:00:00.000000005", "ns")
    for func in ("nanmin", "nanmax", "nanfirst", "nanlast", "nanmean"):
        res = impl.aggregate(group_idx, a, func=func, size=3, fill_value=fill)
        assert res[0] == np.datetime64("2011-01-01", "ns")  # NaT left out
        assert res[1] == fill  # group 1 holds nothing nan forms can use
        assert not np.isnat(res[2])
    for func in ("min", "max", "mean"):
        res = impl.aggregate(group_idx, a, func=func, size=3, fill_value=fill)
        assert np.isnat(res[0])  # NaT poisons plain form of its group
        assert np.isnat(res[1])  # group of nothing but NaT is no choice
        assert not np.isnat(res[2])
    res = impl.aggregate(group_idx, a, func="first", size=3, fill_value=fill)
    assert res[0] == np.datetime64("2011-01-01", "ns")  # first form answers real value
    assert np.isnat(res[1])  # group 1 holds nothing but NaT


@pytest.mark.parametrize("func", ["min", "max", "mean", "median", "sum", "nansum", "first", "last"])
def test_nan_fill_equals_default_fill(impl, func):
    # nan fill means "answer without fill": NaT for the NaT-fill functions,
    # zero of the unit for the rest - same answer on ticks and on values, where
    # the numba kernel used to refuse what numpy read as a default
    group_idx = np.array([0, 0, 2])
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    named = impl.aggregate(group_idx, a, func=func, size=3, fill_value=float("nan"))
    unnamed = impl.aggregate(group_idx, a, func=func, size=3)
    np.testing.assert_array_equal(named, unnamed)


@pytest.mark.parametrize("func", ["sum", "nansum"])
def test_duration_fill_of_sum_reaches_empty_group(impl, func):
    # sums start accumulation at zero of the unit and place their fill behind
    # the loop - group without values keeps caller fill, not start of accumulation
    group_idx = np.array([0, 0, 2])
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=3, fill_value=np.timedelta64(5, "s"))
    np.testing.assert_array_equal(res, np.array([30, 5, 30], dtype="m8[s]"))


@pytest.mark.parametrize(
    ("dtype", "fill", "other"),
    [
        ("m8[s]", np.datetime64("2012-01-01", "s"), "a date"),
        ("M8[s]", np.timedelta64(5, "s"), "a duration"),
    ],
)
@pytest.mark.parametrize("func", NAT_FILL_FUNCS)
def test_fill_of_other_temporal_kind_is_refused(impl, func, dtype, fill, other):
    # astype across kinds re-reads ticks - five seconds become 1970-01-05 -
    # which fills nothing, so both backends refuse before either of the two
    group_idx = np.array([0, 0])
    a = np.array([10, 20], dtype=np.int64).view(dtype)
    with pytest.raises(TypeError, match=f"is {other}"):
        impl.aggregate(group_idx, a, func=func, size=2, fill_value=fill)


# a value per row, the values of a group handed out, one answered by the kernel
# that takes the values as they are, ones answered on the ticks, and a position
NO_VALUE_FILL_FUNCS = ["cumsum", "sort", "max", "nanmax", "first", "mean", "nanmedian", "quantile", "argmax"]


@pytest.mark.parametrize("fill_value", [2.5, -0.5, np.float32(1.5), np.inf, np.array(2.5), "5", [1]])
@pytest.mark.parametrize("func", NO_VALUE_FILL_FUNCS)
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_fill_naming_no_temporal_value_is_refused_once(impl, func, kind, fill_value, skip):
    # a fraction of a tick, a string or a sequence is no date and no duration:
    # refused with the TypeError of a fill of the wrong type, before any stage
    # reads it, in the same words in both backends and for every function -
    # numpy's words and a ValueError before, depending on backend and function
    # (#262).  A position refuses it as no integer, and what numpy refuses for
    # dates is refused for that first
    group_idx = np.array([0, 1, 0, 1])
    if skip:
        group_idx[1] = -1
    a = np.array([3, 5, 1, 2]).astype(kind)
    kwargs = {"skip_negative_idx": skip, "fill_value": fill_value}
    if not answers_one_per_item(func):
        kwargs["size"] = 3
    if func == "quantile":
        kwargs["q"] = 0.5
    with pytest.raises(TypeError) as refusal:
        impl.aggregate(group_idx, a, func=func, **kwargs)
    if func == "argmax":
        assert "answers the position of a row" in str(refusal.value)
    elif kind.startswith("M") and func in ("cumsum", "nanmedian"):
        assert "is not supported" in str(refusal.value)
    else:
        word = "date" if kind.startswith("M") else "duration"
        assert f"which names no {word} of {np.dtype(kind).name}" in str(refusal.value)
        if isinstance(fill_value, list):
            assert "is a sequence" in str(refusal.value)
        if isinstance(fill_value, np.ndarray):
            # (a 0-d array is the float it holds)
            assert "is a float" in str(refusal.value)
    if is_numba(impl):
        with pytest.raises(TypeError) as numpy_refusal:
            npg.aggregate_np(group_idx, a, func=func, **kwargs)
        assert str(refusal.value) == str(numpy_refusal.value)


@pytest.mark.parametrize("func", [func for func in NO_VALUE_FILL_FUNCS if func != "argmax"])
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
@pytest.mark.parametrize(
    ("fill_value", "tick"),
    [
        (7, 7),
        (np.int32(7), 7),
        (True, 1),
        (np.nan, np.iinfo(np.int64).min),
        (np.float32("nan"), np.iinfo(np.int64).min),
        (np.array(7), 7),
        (np.array(np.nan), np.iinfo(np.int64).min),
        ("one second in ms", 1),
    ],
)
def test_fill_naming_temporal_value_is_taken(impl, func, kind, fill_value, tick):
    # what is a value of the input is taken: a whole number of ticks, a value
    # of the same kind in another unit, and the missing value as a nan - the
    # empty group holds it, a row of a skipped label of the answers per row
    if kind.startswith("M") and func in ("cumsum", "nanmedian"):
        pytest.skip("numpy refuses it for dates")
    if fill_value == "one second in ms":
        fill_value = np.array(1000).astype(kind.replace("[s]", "[ms]"))[()]
    group_idx = np.array([0, 2, 0, -1])
    a = np.array([3, 5, 1, 2]).astype(kind)
    kwargs = {"fill_value": fill_value, "skip_negative_idx": True}
    if not answers_one_per_item(func):
        kwargs["size"] = 3
    if func == "quantile":
        kwargs["q"] = 0.5
    res = np.asarray(impl.aggregate(group_idx, a, func=func, **kwargs))
    assert res.dtype == a.dtype
    filled = res[3] if answers_one_per_item(func) else res[1]
    if fill_value != fill_value and func.removeprefix("nan") not in TEMPORAL_NAT_FILL:
        # the missing answer of a function that fills with the zero of the unit
        tick = 0
    assert int(filled.view(np.int64)) == tick


@pytest.mark.parametrize("func", ["argmin", "argmax", "nanargmin", "nanargmax", "len", "nunique"])
@pytest.mark.parametrize("form", ["plain", "along an axis", "skipping rows"])
def test_position_or_count_refuses_temporal_fill(impl, func, form):
    # duration names no position and no count - writing its tick into int64
    # answer, or bending answer into dtype of fill, would swallow explicit fill.
    # Along an axis of two dimensions and with skipped rows as well, where the
    # mark of an absent group could stand in for the fill on its way
    group_idx = np.array([0, 0, 2])
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    kwargs = {}
    if form == "along an axis":
        a, kwargs = np.stack([a, a]), {"axis": 1}
    elif form == "skipping rows":
        group_idx, kwargs = np.array([0, -1, 2]), {"skip_negative_idx": True}
    with pytest.raises(TypeError, match="names no"):
        impl.aggregate(group_idx, a, func=func, size=3, fill_value=np.timedelta64(5, "s"), **kwargs)
    # plain numbers these answers do take still name ticks
    assert (np.asarray(impl.aggregate(group_idx, a, func=func, size=3, fill_value=7, **kwargs))[..., 1] == 7).all()


@pytest.mark.parametrize("func", ["min", "max", "sum", "mean", "len", "nunique", "argmin"])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("fill", [np.datetime64("2000-01-01", "s"), np.timedelta64(5, "s")])
def test_temporal_fill_of_numbers_is_refused(impl, func, dtype, fill):
    # answer of functions over numbers holds no date and no duration: numpy
    # casts one into the other (five seconds into 5, date into seconds since
    # the epoch), numba refused with TypingError - which is no TypeError
    group_idx = np.array([0, 0, 2])
    a = np.array([1, 2, 3], dtype=dtype)
    with pytest.raises(TypeError, match="is no number"):
        impl.aggregate(group_idx, a, func=func, size=3, fill_value=fill)


@pytest.mark.parametrize("fill", [0, 1, 7, True, np.int32(7)])
@pytest.mark.parametrize("default_is_nat", [False, True], ids=["zero default", "NaT default"])
def test_fill_tick_reads_plain_number_as_tick(fill, default_is_nat):
    # a plain number names its tick whatever the default of the function -
    # the one reading of the fill every stage of the engine takes (#266)
    assert resolve_temporal_fill_tick(fill, np.dtype("m8[s]"), default_is_nat) == int(fill)


@pytest.mark.parametrize("fill", [None, np.nan, np.float32("nan"), DEFAULT_FILL_VALUE])
@pytest.mark.parametrize("default_is_nat", [False, True], ids=["zero default", "NaT default"])
def test_fill_tick_of_missing_answer_is_default_of_function(fill, default_is_nat):
    # the missing answer, unnamed or a nan, is the NaT of the functions that
    # fill with it and the zero of the others
    want = np.iinfo(np.int64).min if default_is_nat else 0
    assert resolve_temporal_fill_tick(fill, np.dtype("M8[s]"), default_is_nat) == want


def test_fill_tick_reads_temporal_fill_in_unit_of_values():
    assert resolve_temporal_fill_tick(np.timedelta64(5, "s"), np.dtype("m8[ms]"), True) == 5000
    assert resolve_temporal_fill_tick(np.datetime64("1970-01-02", "D"), np.dtype("M8[s]"), True) == 86400
    assert resolve_temporal_fill_tick(np.timedelta64("NaT", "ms"), np.dtype("m8[s]"), False) == np.iinfo(np.int64).min


def test_int64_dtype_answers_ticks(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array(["2011-01-01", "2011-03-01", "2011-02-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="min", dtype=np.int64, size=2)
    assert res.dtype == np.dtype(np.int64)
    np.testing.assert_array_equal(res, np.asarray(a).view(np.int64)[[0, 2]])


def test_cross_unit_dtype_rescales(impl):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-03-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="min", dtype="M8[ms]", size=1)
    assert res.dtype == np.dtype("M8[ms]")
    assert res[0] == np.datetime64("2011-01-01", "ms")


def test_timedelta_std_is_refused_like_numpy(impl):
    group_idx = np.array([0, 0])
    a = np.array([1, 3], dtype="m8[s]")
    with pytest.raises(TypeError, match="not supported"):
        impl.aggregate(group_idx, a, func="std", size=1)


# ---------------------------------------------------------------------------
# the refusals - numpy raises for all of these as well


@pytest.mark.parametrize(
    "func",
    [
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
    ],
)
def test_datetime_refusals(impl, func):
    # the quantile and the percentile are not among them: numpy computes
    # them of a datetime64 (numpy/numpy#11620, closed with
    # numpy/numpy#11627), while the median it cannot - it adds two
    # middles, and numpy has no addition of datetime64 values
    kwargs = {"q": 0.5} if func in ("quantile", "percentile") else {}
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-03-01"], dtype="M8[s]")
    with pytest.raises(TypeError, match="not supported"):
        impl.aggregate(group_idx, a, func=func, size=1, **kwargs)


@pytest.mark.parametrize(
    "func",
    [
        "prod",
        "cumprod",
        "var",
        "std",
        "skew",
        "kurt",
        "trapezoid",
        "sumofsquares",
    ],
)
def test_timedelta_refusals(impl, func):
    group_idx = np.array([0, 0])
    a = np.array([1, 3], dtype="m8[s]")
    with pytest.raises(TypeError, match="not supported"):
        impl.aggregate(group_idx, a, func=func, size=1)


def test_custom_callable_sees_values(impl):
    # a callable of the caller's own sees the values as they came - and its
    # result comes back in the dtype the call asks for
    if impl_name(impl) != "numpy":
        pytest.skip("the compiled callables of the numba backend take numeric values only")
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-01", "2011-03-01"], dtype="M8[s]")
    seen = impl.aggregate(group_idx, a, func=lambda x: x[0], size=1, dtype="M8[s]")
    assert seen[0] == np.datetime64("2011-01-01", "s")


# ---------------------------------------------------------------------------
# scalar temporal input


def test_timedelta_scalar_sum(impl):
    res = impl.aggregate(np.array([0, 0, 1]), np.timedelta64(5, "s"), func="sum", size=2)
    np.testing.assert_array_equal(res, np.array([10, 5], dtype="m8[s]"))
    assert res.dtype == np.dtype("m8[s]")


def test_temporal_scalar_len(impl):
    res = impl.aggregate(np.array([0, 0, 1]), np.datetime64("2021-01-01"), func="len", size=2)
    np.testing.assert_array_equal(res, [2, 1])


@pytest.mark.parametrize("func", ["mean", "median", "min", "first", "nansum"])
@pytest.mark.parametrize("value", [np.timedelta64(5, "s"), np.datetime64("2021-01-01")], ids=["duration", "date"])
def test_temporal_scalar_is_refused_like_number(impl, func, value):
    """A single date or duration stands for a column where a single number
    does - for the sum and the count, and for nothing that needs the values."""
    with pytest.raises((ValueError, TypeError), match="scalar inputs are supported only|is not supported for"):
        impl.aggregate(np.array([0, 0, 1]), value, func=func, size=2)


@pytest.mark.parametrize("reverse", [False, True])
def test_sort_keeps_largest_tick_beside_nat(impl, reverse):
    """The largest tick stands in for the NaT while a group is sorted - a group
    that holds that very tick as a value keeps it, and as many NaT as it had."""
    largest, nat = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    a = np.array([largest, nat, 0, 5, largest, nat, largest], dtype=np.int64).view("M8[ns]")
    group_idx = np.array([0, 0, 1, 0, 2, 2, 2])
    got = impl.aggregate(group_idx, a, func="sort", reverse=reverse).view(np.int64)
    if reverse:
        expected = [nat, largest, 0, 5, nat, largest, largest]
    else:
        expected = [5, largest, 0, nat, largest, largest, nat]
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "func", ["argmin", "argmax", "nanargmin", "nanargmax", "len", "nanlen", "nunique", "nannunique"]
)
@pytest.mark.parametrize("kwargs", [{}, {"fill_value": 7}, {"dtype": np.int32}, {"fill_value": 7, "dtype": np.int32}])
@pytest.mark.parametrize("skip_negative_idx", [False, True])
def test_positions_and_counts_of_dates_alike_in_both_backends(impl, func, kwargs, skip_negative_idx):
    """The positions and the counts of temporal values are answered by the kernel
    that takes them as they are in the numba backend, whatever the fill and the
    dtype (#240) - the answer of the numpy backend, which takes their ticks: a
    NaT, a group of nothing but NaT, an absent group and a skipped row.  A
    group holding a NaT answers the fill of the plain forms, as for a nan
    (#244)."""
    if not is_numba(impl):
        pytest.skip("the numba backend is measured against the numpy one")

    group_idx = np.array([0, 0, 0, 1, 1, 3, -1, 0])
    a = np.array(["2021-01-03", "NaT", "2021-01-05", "NaT", "NaT", "2021-01-02", "2021-01-09", "2021-01-01"], "M8[D]")
    if not skip_negative_idx:
        group_idx, a = group_idx[group_idx >= 0], a[group_idx >= 0]
    got = impl.aggregate(group_idx, a, func, size=4, skip_negative_idx=skip_negative_idx, **kwargs)
    want = npg.aggregate_np(group_idx, a, func, size=4, skip_negative_idx=skip_negative_idx, **kwargs)
    np.testing.assert_array_equal(got, want, strict=True)
