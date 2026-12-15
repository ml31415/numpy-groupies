"""The exact arithmetic of the temporal values.

A temporal value never reaches a kernel as a timestamp: it is taken apart
into its int64 ticks - the number of units since the epoch - and the answer
is put together again.  The ticks are numbers, and their sum leaves the
window float64 represents exactly, so the mean of a group is computed on the
deviations from its first value - the kernel of the numba backend does that
in its own pass, and the numpy backend falls back to the exact limb sums when
the values of a group reach too far apart for their sum to stay inside
int64.

One rule for the mean, the median and every quantile: the exact value on the
ticks, its fraction cut towards zero (#282, numpy/numpy#33692).  The
reference spells it out and is the yardstick where it computes exactly; the
python integers are the yardstick beyond it.  The building blocks of the rule
are measured on their own with the bare kernels (``kernels/test_temporal.py``).
"""

from fractions import Fraction

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import impl_name

pytestmark = pytest.mark.usefixtures("skip_purepy")

NAT = np.iinfo(np.int64).min
INT64_MAX = np.iinfo(np.int64).max

# the pairs of numpy/numpy#33692: numpy's median and quantile at a half differ
# where the two middles are an odd number of ticks apart and sum above zero
ISSUE_33692_PAIRS = [[0, 1], [0, 3], [-1, 2], [-3, 0], [-2, 1]]
# groups of durations whose mean, middle or quantile leaves a half or a third
# of a tick, on both sides of zero, one with a NaT among them
HALVES = [*ISSUE_33692_PAIRS, [2, 5], [-5, -2], [1, 2, 4, 6], [-6, -4, -2, -1], [NAT, 3, 4], [-1, 0, 0], [7]]


def _cut_towards_zero(fr):
    # (``int`` of a fraction cuts it towards zero, as numpy cuts the quotient of
    # a duration)
    return int(fr)


def _grouped(groups):
    """The labels and the int64 ticks of a list of groups."""
    group_idx = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    return group_idx, np.concatenate([np.array(group, dtype=np.int64) for group in groups])


# ---------------------------------------------------------------------------
# the cut of the mean, the median and the quantile


# the functions that cut a fraction of a tick towards zero, with the arguments
# that leave one: the middle of an even group and a third of the way
CUTTING_CALLS = [
    pytest.param("mean", {}, id="mean"),
    pytest.param("nanmean", {}, id="nanmean"),
    pytest.param("median", {}, id="median"),
    pytest.param("nanmedian", {}, id="nanmedian"),
    pytest.param("quantile", {}, id="quantile"),
    pytest.param("nanquantile", {"q": 0.3}, id="nanquantile-0.3"),
    pytest.param("percentile", {"q": 70, "method": "midpoint"}, id="percentile-70-midpoint"),
    pytest.param("nanpercentile", {}, id="nanpercentile"),
]


@pytest.mark.parametrize(("func", "extra"), CUTTING_CALLS)
@pytest.mark.parametrize("form", ["flat", "skipped label", "axis 0", "axis 1"])
def test_cut_of_durations_matches_reference(impl, func, extra, form):
    # the reference cuts the fraction of a tick towards zero - numpy's mean
    # and median for it, its own words for the quantile - and so do both
    # backends (#280, #282).  The pairs of numpy/numpy#33692 are among the
    # groups: the median, the quantile at a half and the percentile of fifty
    # answer alike, as in pandas, where numpy's quantile rounds a positive half
    # up.  Flat, with a skipped row, and along either axis, where every slice
    # has groups of its own
    kwargs = {**extra}
    if form.startswith("axis"):
        axis = int(form[-1])
        ticks = np.array([[0, 3, -3, 0, 2, 5], [-5, -2, 1, 4, NAT, 7], [1, 2, -2, -1, 9, 9]], dtype=np.int64)
        a = ticks.view("m8[s]")
        group_idx = np.array([0, 0, 1, 1, 2, 2]) if axis == 1 else np.array([0, 0, 1])
        got = impl.aggregate(group_idx, a, func=func, axis=axis, size=3, **kwargs)
        np.testing.assert_array_equal(
            got, aggregate_ref_along_axis(group_idx, a, func=func, axis=axis, size=3, **kwargs)
        )
        return
    group_idx, ticks = _grouped(HALVES)
    if form == "skipped label":
        # a skipped row counted into the group 0 by mistake would move its
        # answer: 6 among [0, 1] makes its mean 2 and its middle 1, not 0
        group_idx, ticks = np.r_[-1, group_idx], np.r_[6, ticks]
        kwargs["skip_negative_idx"] = True
    a = ticks.view("m8[s]")
    kwargs["size"] = len(HALVES) + 1
    got = impl.aggregate(group_idx, a, func=func, **kwargs)
    np.testing.assert_array_equal(got, aggregate_ref(group_idx, a, func=func, **kwargs))
    if form == "flat":
        # the ticks asked for as an integer dtype are the same cut (#284)
        in_ticks = impl.aggregate(group_idx, a, func=func, dtype=np.int64, **kwargs)
        np.testing.assert_array_equal(in_ticks, np.asarray(got).view(np.int64))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
@pytest.mark.parametrize("kind", ["M8[ns]", "m8[ns]"])
def test_mean_and_median_beyond_reference_are_exact(impl, rng, func, kind):
    # ticks where the sums of numpy wrap or leave float64, so the python
    # integers are the yardstick: the ends of int64, random ns timestamps
    # around 2**62 and before 1970 (the limb sums, corrected by the count of
    # the negatives), groups spanning more than int64 reaches (the kernel
    # refuses its deviations and the limb sums answer), the mean of dates,
    # which the reference does not know (#278) - and the half of a tick cut
    # towards zero on both sides of it.  The nan forms leave the NaT out
    if kind.startswith("M") and "median" in func:
        pytest.skip("numpy refuses the median of dates")
    groups = [
        [INT64_MAX - 2, INT64_MAX - 1],
        [NAT + 1, NAT + 2],
        [NAT + 1, NAT + 2, NAT + 4],
        [NAT + 1, INT64_MAX - 1],
        [NAT + 1, NAT, INT64_MAX - 1],
        [2**62, 2**62 + 1, 2**62 + 3],
        [-(2**62), -(2**62) - 1],
        [-(2**62), 2**62 + 5],
        [-(2**62) - 5, 2**62],
        [-(2**62) - 5, NAT, 2**62, 2**62 + 7],
        rng.integers(2**62, 2**62 + 10**7, 24).tolist(),
        (-rng.integers(0, 2**62, 24)).tolist(),
        rng.integers(2**62, 2**62 + 10**6, 10).tolist(),
    ]
    for group in groups:
        # (a call of its own per group: one group the kernel refuses sends the
        # whole call to the limb sums, which would answer for the others too)
        ticks = np.array(group, dtype=np.int64)
        got = int(
            np.asarray(impl.aggregate(np.zeros(len(group), dtype=int), ticks.view(kind), func=func)).view(np.int64)[0]
        )
        if NAT in group and not func.startswith("nan"):
            assert got == NAT
            continue
        values = sorted(value for value in group if value != NAT)
        middle = len(values) // 2
        if func.endswith("mean"):
            want = _cut_towards_zero(Fraction(sum(values), len(values)))
        elif len(values) % 2:
            want = values[middle]
        else:
            want = _cut_towards_zero(Fraction(values[middle - 1] + values[middle], 2))
        assert got == want, (group, func)


@pytest.mark.parametrize("pair", [[0, 3], [-3, 0]], ids=str)
def test_quantile_sweep_is_monotonic_without_jump_at_half(impl, pair):
    # the quantile grows with q and has no jump at a half: numpy's anchor
    # switches to the upper tick there, and [0s, 3s] answers 1s at 0.49 and
    # 2s at 0.5 (numpy/numpy#33692) - the exact value cut once answers 1s on
    # both sides
    a = np.array(pair, dtype=np.int64).view("m8[s]")
    group_idx = np.array([0, 0])
    qs = sorted({*np.linspace(0, 1, 101).tolist(), 0.49, 0.5, 0.51})
    got = [int(np.asarray(impl.aggregate(group_idx, a, func="quantile", q=q)).view(np.int64)[0]) for q in qs]
    want = [_cut_towards_zero(pair[0] + (pair[1] - pair[0]) * Fraction(q)) for q in qs]
    assert got == want
    assert got == sorted(got)
    assert got[qs.index(0.49)] == got[qs.index(0.5)] == _cut_towards_zero(Fraction(sum(pair), 2))


@pytest.mark.parametrize(
    ("values", "func", "q"),
    [
        *[pytest.param(pair, "quantile", 0.5, id=f"{pair}-0.5") for pair in ISSUE_33692_PAIRS],
        pytest.param(list(range(101)), "quantile", 0.29, id="0..100-0.29"),
        pytest.param(list(range(101)), "percentile", 58, id="0..100-percentile-58"),
    ],
)
def test_temporal_quantile_answers_like_pandas(impl, values, func, q):
    # the decision of numpy/numpy#33692 and its limit, against pandas: the
    # quantile at a half is the median, where numpy's rounds a positive half
    # up - and the answer is exact for the float q, whose position may lie a
    # few ulp below a whole index (0.29 * 100 is 28.999999999999996, and 28
    # is the answer, where numpy anchors at the upper tick and answers 29 -
    # #310 asks whether to snap such a position)
    pd = pytest.importorskip("pandas")
    a = np.array(values, dtype=np.int64).view("m8[ns]")
    group_idx = np.zeros(len(values), dtype=int)
    got = impl.aggregate(group_idx, a, func=func, q=q)
    fraction = q / 100 if func == "percentile" else q
    assert int(np.asarray(got).view(np.int64)[0]) == pd.Series(a).quantile(fraction).value
    np.testing.assert_array_equal(got, aggregate_ref(group_idx, a, func=func, q=q))


@pytest.mark.parametrize("func", ["mean", "nanmean"])
def test_mean_nat_semantics(impl, func):
    group_idx = np.array([0, 0, 0, 1, 1, 2])
    a = np.array(["2011-01-01", "2011-01-03", "NaT", "2011-02-01", "2011-02-03", "NaT"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func=func, size=3)
    if func == "mean":
        # a single NaT poisons its group
        np.testing.assert_array_equal(res, np.array(["NaT", "2011-02-02", "NaT"], dtype=a.dtype))
    else:
        np.testing.assert_array_equal(res, np.array(["2011-01-02", "2011-02-02", "NaT"], dtype=a.dtype))


def test_timedelta_mean_nat_semantics(impl):
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1, "NaT", 3, 5], dtype="m8[s]")
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="mean", size=2), np.array(["NaT", 4], dtype=a.dtype)
    )
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, func="nanmean", size=2), np.array([1, 4], dtype=a.dtype))


def test_mean_default_dtype_is_float_of_exact_quotient(impl):
    # an explicitly requested float64 holds the exact quotient, not the
    # rounded tick
    ticks = np.array([2**62, 2**62, 2**62 + 1], dtype=np.int64)
    a = ticks.view("M8[ns]")
    res = impl.aggregate(np.array([0, 0, 0]), a, func="mean", size=1, dtype=np.float64)
    assert res[0] == float(Fraction(int(ticks.astype(object).sum()), 3))


def test_mean_float_dtype_poisons_nat_groups(impl):
    # the float answer of a group a NaT poisons is no quotient at all - nan
    ticks = np.array([2**62, 2**62 + 2, 0, 2**62], dtype=np.int64)
    a = ticks.view("M8[ns]")
    a[1] = np.datetime64("NaT", "ns")
    group_idx = np.array([0, 0, 1, 1])
    res = impl.aggregate(group_idx, a, func="mean", size=2, dtype=np.float64)
    assert res[1] == float(Fraction(int(ticks[2]) + int(ticks[3]), 2))
    assert res[0] != res[0]  # nan


def test_nanmean_float_dtype_leaves_nat_out(impl):
    # the nan variant of the float answer averages the values it has
    ticks = np.array([2**62, 2**62 + 4, 2**62 + 8, 2**62], dtype=np.int64)
    a = ticks.view("M8[ns]")
    a[1] = np.datetime64("NaT", "ns")
    group_idx = np.array([0, 0, 0, 1])
    res = impl.aggregate(group_idx, a, func="nanmean", size=2, dtype=np.float64)
    assert res[0] == float(Fraction(int(ticks[0]) + int(ticks[2]), 2))
    assert res[1] == float(ticks[3])


@pytest.mark.parametrize("func", ["mean", "nanmean"])
@pytest.mark.parametrize("fill_value", [None, np.nan, 0, 7])
def test_mean_float_dtype_fills_absent_groups_like_a_float(impl, func, fill_value):
    # the missing answer of a float is the nan and not the tick of the NaT
    # read as a number; a number the caller names is that number
    a = np.array(["2000-01-01", "NaT"], dtype="M8[s]")
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    res = impl.aggregate(np.array([0, 1]), a, func=func, size=3, dtype=np.float64, **kwargs)
    assert res[0] == float(a[:1].view(np.int64)[0])
    # a group of nothing but a NaT: poisoned by it, or left without a value
    expected_missing = np.nan if fill_value is None or fill_value != fill_value else float(fill_value)
    np.testing.assert_array_equal(res[2], expected_missing)
    np.testing.assert_array_equal(res[1], np.nan if func == "mean" else expected_missing)


def test_mean_of_spanning_group_with_nat_answers_nat(impl):
    # a NaT and a value of this epoch: the span of the ticks alone would
    # overflow the deviations of the kernel, and the limb sums take over -
    # the poison of the NaT survives the fallback
    group_idx = np.array([0, 0, 1])
    a = np.array(["1970-01-01", "NaT", "2011-01-01"], dtype="M8[s]")
    res = impl.aggregate(group_idx, a, func="mean", size=2)
    np.testing.assert_array_equal(res, np.array(["NaT", "2011-01-01"], dtype=a.dtype))


# ---------------------------------------------------------------------------
# the mean of the ticks
#
# The mean of a temporal input is the mean of its ticks: the number of units
# since the epoch.  Their sum leaves the window float64 represents exactly,
# so the mean is computed on the deviations from the first value of the
# group - the kernel of the numba backend does that in its own pass, and the
# numpy backend falls back to the exact limb sums when the values of a group
# reach too far apart for their sum to stay inside int64.


def test_mean_of_ticks_is_exact_and_centered(impl):
    # the values of a group are close to each other - their sum fits into
    # int64, and the mean of the ticks is the exact quotient of it
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(
        [
            1577836800000000000,
            1577836800000000001,
            1577836800000000002,
            1577836800000000000,
            1577836800000000004,
            1577836800000000000,
        ],
        dtype="M8[ns]",
    )
    res = impl.aggregate(group_idx, a, func="mean", size=2)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(
        res, np.array(["2020-01-01T00:00:00.000000001", "2020-01-01T00:00:00.000000001"], dtype=a.dtype)
    )


def test_mean_of_ticks_keeps_unit(impl):
    group_idx = np.array([0, 0, 0])
    a = np.array([1, 2, 4], dtype="m8[ns]")
    res = impl.aggregate(group_idx, a, func="mean", size=1)
    assert res.dtype == a.dtype
    # 7 / 3 = 2.333... - the tick answer cuts the fraction, so 2
    np.testing.assert_array_equal(res, np.array([2], dtype="m8[ns]"))


@pytest.mark.mt
@pytest.mark.parametrize("func", ["mean", "nanmean"])
@pytest.mark.parametrize("spread", ["close", "across int64"])
def test_parallel_path_of_mean_is_exact(impl, rng, func, spread):
    # the parallel path splits the data into chunks, and every chunk measures
    # its deviations from its own origin - the mean must not depend on the
    # origin, and the chunks of the data know their values by their place in
    # the chunk, not by their place in the data.  The groups of ticks close
    # to each other stay in the kernel; the ones whose ticks lie further apart
    # than int64 reaches fold their deviations, the span of the folded
    # extrema sends them to the limb sums.  The data is big enough for the
    # parallel path to run at all
    size = 300_000
    groups = 200
    group_idx = rng.integers(0, groups, size).astype(np.int64)
    if spread == "close":
        ticks = rng.integers(2**62, 2**62 + 10**9, size, dtype=np.int64)
    else:
        ticks = rng.integers(-(2**62), 2**62, size, dtype=np.int64)
        # every group spans past int64: one tick near each end
        ticks[:groups] = NAT + 1 + rng.integers(0, 2**40, groups)
        ticks[groups : 2 * groups] = INT64_MAX - rng.integers(0, 2**40, groups)
        group_idx[: 2 * groups] = np.tile(np.arange(groups), 2)
    a = ticks.view("m8[ns]")
    # a NaT in the groups of the first half - the plain mean answers NaT there
    rows = np.arange(size)
    a[(rows >= 2 * groups) & (rows % 7 == 0) & (group_idx < groups // 2)] = np.timedelta64("NaT", "ns")
    got = np.asarray(impl.aggregate(group_idx, a, func=func, size=groups)).view(np.int64)
    good = ~np.isnat(a)
    sums = np.zeros(groups, dtype=object)
    np.add.at(sums, group_idx[good], ticks[good].astype(object))
    counts = np.bincount(group_idx[good], minlength=groups)
    has_nat = np.bincount(group_idx[~good], minlength=groups) > 0
    for g in range(groups):
        if func == "mean" and has_nat[g]:
            assert got[g] == NAT
        else:
            assert int(got[g]) == _cut_towards_zero(Fraction(int(sums[g]), int(counts[g])))


def test_bare_tick_mean_poisons_nat_of_group():
    # the kernel sees the ticks alone - the tick of the NaT is the smallest
    # one, and the plain kernel takes its group over with it, while the nan
    # kernel leaves it out
    group_idx = np.array([0, 0, 1, 1])
    ticks = np.array([10, np.iinfo(np.int64).min, 3, 5], dtype=np.int64)
    plain = npg_numba.dispatching._tick_ops["mean"](group_idx, ticks, 2)
    np.testing.assert_array_equal(plain, np.array([np.iinfo(np.int64).min, 4], dtype=np.int64))
    nan = npg_numba.dispatching._tick_ops["nanmean"](group_idx, ticks, 2)
    np.testing.assert_array_equal(nan, np.array([10, 4], dtype=np.int64))


@pytest.mark.mt
def test_parallel_path_of_median_and_quantile_answers_same(impl, rng):
    # the groups are cut into ranges the threads work on alone - the answer
    # must not depend on where the cut falls: the median is the one of the
    # sequential kernel, the plain forms answer NaT for a group holding one,
    # the nan forms the answer of the values that are left, and the quantile
    # at a half is the median.  The data is big enough for the parallel path
    # to run at all
    size = 300_000
    groups = 500
    group_idx = rng.integers(0, groups, size).astype(np.int64)
    ticks = rng.integers(-(2**62), 2**62, size, dtype=np.int64)
    a = ticks.view("m8[ns]")
    a[::5] = np.datetime64("NaT", "ns")
    good = ~np.isnat(a)
    nat_groups = np.bincount(group_idx[~good], minlength=groups) > 0
    left = impl.aggregate(group_idx[good], a[good], func="median", size=groups)
    for prefix in ("", "nan"):
        median = impl.aggregate(group_idx, a, func=prefix + "median", size=groups)
        quantile = impl.aggregate(group_idx, a, func=prefix + "quantile", q=0.5, size=groups)
        np.testing.assert_array_equal(quantile, median)
        if prefix:
            np.testing.assert_array_equal(median, left)
        else:
            assert np.isnat(median[nat_groups]).all()
            np.testing.assert_array_equal(median[~nat_groups], left[~nat_groups])
    if impl_name(impl) == "numba":
        # the sequential kernel of the nan median is the yardstick
        sequential = npg_numba.dispatching._tick_ops["nanmedian"](group_idx, ticks, groups)
        np.testing.assert_array_equal(np.asarray(left).view(np.int64), sequential)


def test_bare_tick_median_poisons_nat_of_group():
    # the plain kernel takes the group over, the way the plain kernel of the
    # numbers takes the group of a nan over - the answer of a group that
    # holds a NaT is the NaT of the unit; the nan kernel leaves the NaT out
    # on its own and answers the middle of the ticks that remain
    group_idx = np.array([0, 0, 1, 1])
    ticks = np.array([np.iinfo(np.int64).min, 10, 3, 5], dtype=np.int64)
    plain = npg_numba.dispatching._tick_ops["median"](group_idx, ticks, 2)
    # the NaT of the unit
    assert int(plain[0]) == np.iinfo(np.int64).min
    assert int(plain[1]) == 4
    nan = npg_numba.dispatching._tick_ops["nanmedian"](group_idx, ticks, 2)
    np.testing.assert_array_equal(nan, np.array([10, 4], dtype=np.int64))
    # an even group whose middles sum beyond the window of int64 - the exact
    # average of (2**62, 2**62 + 1) is a half above 2**62, and of their
    # negatives a half below -2**62: the half is cut towards zero
    edge = npg_numba.dispatching._tick_ops["nanmedian"](
        np.array([0, 0, 1, 1]), np.array([2**62, 2**62 + 1, -(2**62), -(2**62) - 1], dtype=np.int64), 2
    )
    np.testing.assert_array_equal(edge, np.array([2**62, -(2**62)], dtype=np.int64))
