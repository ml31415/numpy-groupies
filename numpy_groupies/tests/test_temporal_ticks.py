"""The exact arithmetic of the temporal values.

A temporal value never reaches a kernel as a timestamp: it is taken apart
into its int64 ticks - the number of units since the epoch - and the answer
is put together again.  The ticks are numbers, and their sum leaves the
window float64 represents exactly, so the mean of a group is computed on the
deviations from its first value - the kernel of the numba backend does that
in its own pass, and the numpy backend falls back to the exact limb sums when
the values of a group reach too far apart for their sum to stay inside
int64.

The python integers are the yardstick here: the exact quotient of the exact
total, its fraction cut towards zero - the way numpy's mean and median of
durations cut it (#282).
"""

import os
import re
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.exact import interpolate_ticks
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks, _tick_pair_average
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import impl_name
from numpy_groupies.validation import INTERPOLATION_FRACTION_OUT_OF_RANGE

pytestmark = pytest.mark.usefixtures("skip_purepy")

# ---------------------------------------------------------------------------
# the exact mean


def _cut_towards_zero(fr):
    # (``int`` of a fraction cuts it towards zero, as numpy cuts the quotient of
    # a duration)
    return int(fr)


def test_average_of_two_ticks_is_exact_over_whole_int64_range(rng):
    # the mean of the two middles of an even group must not take the sum of
    # the two: pairs at the ends of the int64 range sum past it, and the
    # wraparound answers a tick of no value of the group.  The average is
    # built from the bits the two share and the bits they differ in, and it
    # cuts the half of an odd sum towards zero - here it is checked against
    # the python integers, over the corners of the range, the halves on both
    # sides of zero and twenty thousand random pairs.

    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max

    def want(a: int, b: int) -> int:
        # the reference reads the sum as a python integer, where nothing wraps
        return _cut_towards_zero(Fraction(a + b, 2))

    corners = [lo, lo + 1, lo + 2, -2, -1, 0, 1, 2, 2**61 - 1, 2**61, 2**62 - 1, 2**62, 2**62 + 1, hi - 1, hi]
    for a in corners:
        for b in corners:
            assert int(_tick_pair_average(np.int64(a), np.int64(b))) == want(a, b)
    # the halves, spelled out: cut towards zero, as numpy's median of durations
    for a, b, mean in [(-1, 2, 0), (-2, 1, 0), (1, 2, 1), (2, 3, 2), (-3, -2, -2), (0, 1, 0), (-1, 0, 0), (0, 3, 1)]:
        assert int(_tick_pair_average(np.int64(a), np.int64(b))) == mean, (a, b)
    # the two ends of the range together, and each with itself - the sum of
    # the pair would wrap in both cases (the ends sum to -1, half of it cut
    # to zero)
    assert int(_tick_pair_average(np.int64(lo), np.int64(hi))) == 0
    assert int(_tick_pair_average(np.int64(hi), np.int64(hi))) == hi
    assert int(_tick_pair_average(np.int64(lo), np.int64(lo))) == lo
    # and twenty thousand pairs drawn over the whole range
    first = [int(v) for v in rng.integers(lo, hi, 20_000, dtype=np.int64)]
    second = [int(v) for v in rng.integers(lo, hi, 20_000, dtype=np.int64)]
    for a, b in zip(first, second):
        assert int(_tick_pair_average(np.int64(a), np.int64(b))) == want(a, b), (a, b)


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_datetime_mean_cuts_towards_zero(impl, unit):
    # two ticks of a group one day apart: their mean is the half day, and an
    # odd number of ticks leaves a half tick, cut towards zero like numpy
    # cuts the mean of durations - on the dates after the epoch and before it
    group_idx = np.array([0, 0, 0, 1, 1, 2, 2])
    a = np.array(
        ["2011-01-01", "2011-01-02", "2011-01-02", "2011-01-01", "2011-01-03", "1969-12-31", "1969-12-29"],
        dtype=f"M8[{unit}]",
    )
    a[4] += np.timedelta64(1, unit)
    a[6] -= np.timedelta64(1, unit)
    res = impl.aggregate(group_idx, a, func="mean", size=3)
    assert res.dtype == a.dtype
    ticks = np.asarray(a).view(np.int64)
    for g in range(3):
        want = _cut_towards_zero(Fraction(int(ticks[group_idx == g].astype(object).sum()), int((group_idx == g).sum())))
        assert int(np.asarray(res).view(np.int64)[g]) == want
    # the half tick is gone towards the epoch: down after it, up before it
    assert res[1] == np.datetime64("2011-01-02", unit)
    assert res[2] == np.datetime64("1969-12-30", unit)


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_timedelta_mean_and_median_cut_towards_zero_like_numpy(impl, func, unit):
    # the half of a tick is cut towards zero, positive and negative - numpy's
    # own mean and median of durations are the yardstick (#282)
    groups = [[0, 3], [-3, 0], [2, 5], [-5, -2], [1, 2], [-2, -1], [1, 2, 4], [-4, -2, -1], [7]]
    group_idx = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    a = np.concatenate([np.array(group) for group in groups]).astype(f"m8[{unit}]")
    res = impl.aggregate(group_idx, a, func=func, size=len(groups))
    assert res.dtype == a.dtype
    numpy_func = np.median if "median" in func else np.mean
    want = np.array([numpy_func(np.array(group).astype(a.dtype)) for group in groups], dtype=a.dtype)
    np.testing.assert_array_equal(res, want)


NAT = np.iinfo(np.int64).min
INT64_MAX = np.iinfo(np.int64).max

# groups of durations whose mean or middle leaves a half or a third of a tick,
# on both sides of zero, one with a NaT among them
HALVES = [[0, 3], [-3, 0], [2, 5], [-5, -2], [1, 2, 4, 6], [-6, -4, -2, -1], [NAT, 3, 4], [-1, 0, 0], [7]]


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
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_mean_and_median_of_durations_match_reference(impl, func, extra, skip):
    # the reference cuts the fraction of a tick towards zero - numpy's mean
    # and median for it, its own words for the quantile - and so do both
    # backends (#280, #282, numpy/numpy#33692)
    group_idx = np.repeat(np.arange(len(HALVES)), [len(group) for group in HALVES])
    ticks = np.concatenate([np.array(group, dtype=np.int64) for group in HALVES])
    if skip:
        # a skipped row counted into the group 0 by mistake would move its
        # answer: 6 among [0, 3] makes its mean and its middle 3, not 1
        group_idx, ticks = np.r_[-1, group_idx], np.r_[6, ticks]
    a = ticks.view("m8[s]")
    kwargs = {"size": len(HALVES) + 1, "skip_negative_idx": skip, **extra}
    got = impl.aggregate(group_idx, a, func=func, **kwargs)
    np.testing.assert_array_equal(got, aggregate_ref(group_idx, a, func=func, **kwargs))


@pytest.mark.parametrize(("func", "extra"), CUTTING_CALLS)
@pytest.mark.parametrize("axis", [0, 1])
def test_mean_and_median_of_durations_along_axis_match_reference(impl, func, extra, axis):
    # every slice beside the axis has groups of its own, and every one of them
    # cuts its half of a tick towards zero like numpy
    ticks = np.array([[0, 3, -3, 0, 2, 5], [-5, -2, 1, 4, NAT, 7], [1, 2, -2, -1, 9, 9]], dtype=np.int64)
    a = ticks.view("m8[s]")
    group_idx = np.array([0, 0, 1, 1, 2, 2]) if axis == 1 else np.array([0, 0, 1])
    got = impl.aggregate(group_idx, a, func=func, axis=axis, size=3, **extra)
    want = aggregate_ref_along_axis(group_idx, a, func=func, axis=axis, size=3, **extra)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
@pytest.mark.parametrize("kind", ["M8[ns]", "m8[ns]"])
def test_mean_and_median_of_ticks_near_ends_of_int64_cut_towards_zero(impl, func, kind):
    # ticks near the ends of int64: the sums of numpy wrap there, so the
    # python integers are the yardstick.  A group spanning the whole range
    # leaves the deviations of the kernel and is answered by the limb sums,
    # which cut the same way; the nan forms leave the NaT out of it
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
        # spanning more than int64 reaches, the mean above zero and below it
        [-(2**62), 2**62 + 5],
        [-(2**62) - 5, 2**62],
        [-(2**62) - 5, NAT, 2**62, 2**62 + 7],
    ]
    group_idx = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    a = np.concatenate([np.array(group, dtype=np.int64) for group in groups]).view(kind)
    got = np.asarray(impl.aggregate(group_idx, a, func=func, size=len(groups))).view(np.int64)
    for index, group in enumerate(groups):
        if NAT in group and not func.startswith("nan"):
            assert got[index] == NAT
            continue
        values = sorted(value for value in group if value != NAT)
        middle = len(values) // 2
        if func.endswith("mean"):
            want = _cut_towards_zero(Fraction(sum(values), len(values)))
        elif len(values) % 2:
            want = values[middle]
        else:
            want = _cut_towards_zero(Fraction(values[middle - 1] + values[middle], 2))
        assert int(got[index]) == want, (group, func)


def test_datetime_mean_is_exact_beyond_float64(impl, rng):
    # ns ticks around 2**62: their sums leave the window float64 represents
    # exactly - the limb sums of the wrapper keep the mean exact, and the
    # python integers are the yardstick
    group_idx = rng.integers(0, 8, size=200)
    ticks = rng.integers(2**62, 2**62 + 10**7, size=200, dtype=np.int64)
    a = ticks.view("M8[ns]")
    res = impl.aggregate(group_idx, a, func="mean", size=8)
    for g in range(8):
        mask = group_idx == g
        want = _cut_towards_zero(Fraction(int(ticks[mask].astype(object).sum()), int(mask.sum())))
        assert int(np.asarray(res).view(np.int64)[g]) == want


def test_datetime_mean_negative_ticks_exact(impl, rng):
    # the ticks before 1970 are negative - the limb sums of the signed
    # pattern are corrected by the count of the negatives
    group_idx = rng.integers(0, 5, size=120)
    ticks = -rng.integers(0, 2**62, size=120, dtype=np.int64)
    a = ticks.view("M8[ns]")
    res = impl.aggregate(group_idx, a, func="mean", dtype=np.int64, size=5)
    for g in range(5):
        mask = group_idx == g
        want = _cut_towards_zero(Fraction(int(ticks[mask].astype(object).sum()), int(mask.sum())))
        assert int(res[g]) == want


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
def test_parallel_path_of_mean_answers_same(impl, rng):
    # the parallel path splits the data into chunks, and every chunk measures
    # its deviations from its own origin - the mean must not depend on the
    # origin, and the chunks of the data know their values by their place in
    # the chunk, not by their place in the data.  The data is big enough for
    # the parallel path to run at all.
    size = 300_000
    groups = 500
    group_idx = rng.integers(0, groups, size).astype(np.int64)
    ticks = rng.integers(2**62, 2**62 + 10**9, size, dtype=np.int64)
    a = ticks.view("M8[ns]")
    # every fifth value is the NaT of its group
    a[::5] = np.datetime64("NaT", "ns")
    parallel = impl.aggregate(group_idx, a, func="mean", size=groups)
    if impl_name(impl) == "numba":
        # the sequential kernel of the numba backend is the yardstick
        sequential = npg_numba.dispatching._tick_ops["mean"](group_idx, ticks, groups)
        np.testing.assert_array_equal(np.asarray(parallel).view(np.int64), sequential)
    # and the answer is the exact mean of the ticks, NaT and all
    for g in range(groups):
        mask = group_idx == g
        values = ticks[mask]
        if not np.isnat(a[mask]).any():
            want = _cut_towards_zero(Fraction(int(values.astype(object).sum()), int(mask.sum())))
            assert int(np.asarray(parallel).view(np.int64)[g]) == want


@pytest.mark.mt
@pytest.mark.parametrize("func", ["mean", "nanmean"])
def test_parallel_path_of_mean_of_groups_spanning_int64_is_exact(impl, rng, func):
    # groups whose ticks lie further apart than int64 reaches, on the parallel
    # path: the chunks fold their deviations, the span of the folded extrema
    # sends them to the limb sums, and the mean is the exact one cut towards
    # zero - above zero and below it
    size = 300_000
    groups = 200
    group_idx = rng.integers(0, groups, size).astype(np.int64)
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
    sums = np.zeros(groups, dtype=object)
    np.add.at(sums, group_idx[~np.isnat(a)], ticks[~np.isnat(a)].astype(object))
    counts = np.bincount(group_idx[~np.isnat(a)], minlength=groups)
    has_nat = np.bincount(group_idx[np.isnat(a)], minlength=groups) > 0
    for g in range(groups):
        if func == "mean" and has_nat[g]:
            assert got[g] == NAT
        else:
            assert int(got[g]) == _cut_towards_zero(Fraction(int(sums[g]), int(counts[g])))
    # (the means of both signs were measured)
    assert (got > 0).any() and ((got < 0) & (got != NAT)).any()


@pytest.mark.parametrize("count", [2, 3])
def test_bare_tick_mean_refuses_exactly_the_spans_its_deviations_leave(rng, count):
    # the kernel of the tick mean sums the deviations from the first value of
    # a group, exact while the span of the group times its count stays inside
    # int64 - and refuses beyond, where the limb sums take over.  The span of
    # two ticks reaches past int64 itself, and its own difference must not
    # wrap into a span that passes the gate (on master [-2**62, 2**62 + 5]
    # answered a tick near the NaT).  Measured against the python integers,
    # over the corners of the range and random groups drawn over all of it
    limit = (2**63 - 1) // count
    corners = [NAT + 1, NAT + 2, -(2**62) - 5, -(2**62), -1, 0, 1, 2**62, 2**62 + 5, INT64_MAX - 1, INT64_MAX]
    groups = [[a, b, b][:count] for a in corners for b in corners]
    groups += [[int(v) for v in rng.integers(NAT + 1, INT64_MAX, count, dtype=np.int64)] for _ in range(2000)]
    # and groups right at the bound, on both sides of it
    groups += [[-1000, -1000 + limit, -1000][:count], [-1000, -1000 + limit + 1, -1000][:count]]
    kernel = npg_numba.dispatching._tick_ops["mean"]
    for group in groups:
        ticks = np.array(group, dtype=np.int64)
        if max(group) - min(group) > limit:
            with pytest.raises(OverflowError, match="exact mean"):
                kernel(np.zeros(count, dtype=np.int64), ticks, 1)
        else:
            want = _cut_towards_zero(Fraction(sum(group), count))
            assert int(kernel(np.zeros(count, dtype=np.int64), ticks, 1)[0]) == want, group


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


@pytest.mark.parametrize(
    "method, q",
    [("linear", 0.1), ("linear", 0.25), ("linear", 0.5), ("linear", 0.75), ("linear", 0.9), ("midpoint", 0.5)],
)
def test_quantile_of_ticks_further_apart_than_int64_reaches(impl, q, method):
    """Two durations of a nanosecond unit centuries apart: their difference
    leaves int64, and the quantile between them is the exact value of the
    python integers and the float of the fraction, cut towards zero - no
    tick is lost to a float64 product."""
    lower, upper = -6 * 10**18 - 7, 6 * 10**18 + 3
    a = np.array([lower, upper], dtype="timedelta64[ns]")
    got = impl.aggregate(np.array([0, 0]), a, func="quantile", q=q, method=method)
    gamma = 0.5 if method == "midpoint" else q
    want = _cut_towards_zero(lower + (upper - lower) * Fraction(gamma))
    assert int(np.asarray(got).view(np.int64)[0]) == want


# the pairs of numpy/numpy#33692: numpy's median and quantile at a half differ
# where the two middles are an odd number of ticks apart and sum above zero
ISSUE_33692_PAIRS = [[0, 1], [0, 3], [-1, 2], [-3, 0], [-2, 1]]


@pytest.mark.parametrize("pair", ISSUE_33692_PAIRS, ids=str)
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
def test_median_and_quantile_of_half_answer_alike(impl, pair, kind):
    # one rule for the mean, the median and every quantile of temporal values:
    # the exact value on the ticks, its fraction cut towards zero - so the
    # quantile at a half and the percentile of fifty answer the median, as
    # in pandas, where numpy's quantile rounds a positive half up
    # (numpy/numpy#33692).  The reference spells the rule out
    a = np.array(pair, dtype=np.int64).view(kind)
    group_idx = np.array([0, 0])
    want = _cut_towards_zero(Fraction(sum(pair), 2))
    calls = [
        ("mean", {}),
        ("nanmean", {}),
        ("quantile", {"q": 0.5}),
        ("nanquantile", {"q": 0.5}),
        ("quantile", {"q": 0.3, "method": "midpoint"}),
        ("percentile", {"q": 50}),
        ("nanpercentile", {"q": 50}),
    ]
    if kind.startswith("m"):
        # (numpy refuses the median of dates, and so does the package)
        calls += [("median", {}), ("nanmedian", {})]
    for func, kwargs in calls:
        got = impl.aggregate(group_idx, a, func=func, **kwargs)
        assert int(np.asarray(got).view(np.int64)[0]) == want, (func, kwargs)
        if "mean" not in func or kind.startswith("m"):
            # (the reference knows no mean of dates, #278)
            np.testing.assert_array_equal(got, aggregate_ref(group_idx, a, func=func, **kwargs))
    # the ticks asked for as an integer dtype are the same cut (#284)
    ticks = impl.aggregate(group_idx, a, func="quantile", q=0.5, dtype=np.int64)
    assert ticks.dtype == np.dtype(np.int64) and int(ticks[0]) == want


@pytest.mark.parametrize("pair", [[0, 3], [-3, 0]], ids=str)
@pytest.mark.parametrize("func", ["quantile", "nanquantile"])
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
def test_quantile_sweep_is_monotonic_without_jump_at_half(impl, pair, func, kind):
    # the quantile grows with q and has no jump at a half: numpy's anchor
    # switches to the upper tick there, and [0s, 3s] answers 1s at 0.49 and
    # 2s at 0.5 (numpy/numpy#33692) - the exact value cut once answers 1s on
    # both sides
    a = np.array(pair, dtype=np.int64).view(kind)
    group_idx = np.array([0, 0])
    qs = sorted({*np.linspace(0, 1, 101).tolist(), 0.49, 0.5, 0.51})
    got = [int(np.asarray(impl.aggregate(group_idx, a, func=func, q=q)).view(np.int64)[0]) for q in qs]
    want = [_cut_towards_zero(pair[0] + (pair[1] - pair[0]) * Fraction(q)) for q in qs]
    assert got == want
    assert got == sorted(got)
    assert got[qs.index(0.49)] == got[qs.index(0.5)] == _cut_towards_zero(Fraction(sum(pair), 2))


@pytest.mark.parametrize(
    ("func", "q"), [("quantile", 0.29), ("percentile", 29), ("quantile", 0.57), ("percentile", 58)]
)
@pytest.mark.parametrize("kind", ["M8[s]", "m8[s]"])
def test_quantile_is_exact_for_float_q_below_whole_index(impl, func, q, kind):
    # the answer is exact for the float q: 0.29 * 100 is 28.999999999999996,
    # a few ulp below the index 29, and the tick below it is the answer - as
    # pandas answers it, where numpy anchors at the upper tick and answers
    # 29 (#310 asks whether to snap such a position)
    a = np.arange(101).astype(kind)
    got = impl.aggregate(np.zeros(101, dtype=int), a, func=func, q=q)
    fraction = q / 100 if func == "percentile" else q
    position = fraction * 100
    assert position < round(position)
    assert int(np.asarray(got).view(np.int64)[0]) == int(np.floor(position))
    np.testing.assert_array_equal(got, aggregate_ref(np.zeros(101, dtype=int), a, func=func, q=q))
    if kind.startswith("m"):
        pd = pytest.importorskip("pandas")
        assert int(np.asarray(got).view(np.int64)[0]) == pd.Series(a).quantile(fraction).value // 10**9


@pytest.mark.parametrize("nans", [False, True], ids=["plain", "nan forms"])
@pytest.mark.parametrize("scale", [10**3, 2**62], ids=["small ticks", "ticks across int64"])
def test_median_is_quantile_of_half_and_percentile_of_fifty(impl, rng, nans, scale):
    # over random even groups - of small ticks, and of ticks spread over the
    # whole int64 range, whose sums and spans leave it - the median, the
    # quantile at a half and the percentile of fifty are one tick; the nan
    # forms over groups that lose a NaT and stay even
    groups = 60
    group_idx = np.repeat(np.arange(groups), 2 * rng.integers(1, 4, groups))
    ticks = rng.integers(-scale, scale, group_idx.size, dtype=np.int64)
    a = ticks.view("m8[ns]")
    prefix = ""
    if nans:
        # a NaT in every group, and one more value of its group, so the group
        # stays even without it
        group_idx = np.r_[group_idx, np.arange(groups), np.arange(groups)]
        a = np.r_[a, rng.integers(-scale, scale, groups).view("m8[ns]"), np.full(groups, NAT).view("m8[ns]")]
        prefix = "nan"
    median = impl.aggregate(group_idx, a, func=prefix + "median", size=groups)
    quantile = impl.aggregate(group_idx, a, func=prefix + "quantile", q=0.5, size=groups)
    percentile = impl.aggregate(group_idx, a, func=prefix + "percentile", q=50, size=groups)
    np.testing.assert_array_equal(quantile, median)
    np.testing.assert_array_equal(percentile, median)
    if nans:
        assert not np.isnat(median).any()


def test_middle_and_mean_of_durations_answer_like_pandas(impl, rng):
    # pandas answers the median, the quantile at a half and the mean of
    # durations alike, cut towards zero - the yardstick of the rule (over
    # ticks pandas holds exactly: its median of ticks near 2**62 goes through
    # float64)
    pd = pytest.importorskip("pandas")
    groups = ISSUE_33692_PAIRS + [sorted(rng.integers(-(10**9), 10**9, 4).tolist()) for _ in range(20)]
    group_idx = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    a = np.concatenate([np.array(group, dtype=np.int64) for group in groups]).view("m8[ns]")
    for func, kwargs, of_pandas in (
        ("median", {}, lambda series: series.median()),
        ("quantile", {"q": 0.5}, lambda series: series.quantile(0.5)),
        ("mean", {}, lambda series: series.mean()),
    ):
        got = np.asarray(impl.aggregate(group_idx, a, func=func, size=len(groups), **kwargs)).view(np.int64)
        for g, group in enumerate(groups):
            want = of_pandas(pd.Series(np.array(group, dtype=np.int64).view("m8[ns]")))
            assert int(got[g]) == want.value, (func, group)


@pytest.mark.parametrize("interpolate", ["python", "compiled"])
def test_interpolation_of_ticks_is_exact_over_whole_int64_range(rng, interpolate):
    # the tick a fraction of the way between two ticks is the exact value of
    # the python integers and the float of the fraction, cut towards zero -
    # over the corners of int64, both signs and spans beyond int64, the two
    # ticks in either order, fractions of every size down to the smallest
    # float and the two ends, and twenty thousand random pairs; the middle is
    # the one of the median, bit for bit
    kernel = interpolate_ticks if interpolate == "python" else _interpolate_ticks
    lo = NAT
    corners = [lo, lo + 1, -(2**62) - 5, -3, -1, 0, 1, 3, 2**53 + 1, 2**62, INT64_MAX - 1, INT64_MAX]
    gammas = [0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 0.1, 0.9, 0.49, 0.51, 2.0**-60, 1 - 2.0**-53, 5e-324]
    pairs = [(a, b) for a in corners for b in corners]
    drawn = rng.integers(lo, INT64_MAX, (20_000, 2), dtype=np.int64, endpoint=True)
    pairs += [(int(a), int(b)) for a, b in drawn]
    fractions = rng.random(len(pairs))
    for (a, b), drawn_gamma in zip(pairs, fractions):
        for gamma in [*gammas, float(drawn_gamma)]:
            want = _cut_towards_zero(a + (b - a) * Fraction(gamma))
            got = kernel(a, b, gamma) if interpolate == "python" else kernel(np.int64(a), np.int64(b), gamma)
            assert int(got) == want, (a, b, gamma)
        middle = kernel(a, b, 0.5) if interpolate == "python" else kernel(np.int64(a), np.int64(b), 0.5)
        assert int(middle) == int(_tick_pair_average(np.int64(a), np.int64(b)))


@pytest.mark.parametrize("gamma", [-0.1, 1.5, -(2.0**-1074), 1 + 2.0**-52, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("interpolate", ["python", "compiled"])
def test_interpolation_of_ticks_refuses_fraction_outside_unit_interval(interpolate, gamma):
    # the fraction of the way between two ticks is in [0, 1]: one outside, a
    # nan or an infinity, would extrapolate or answer garbage - both twins
    # refuse it in the same words, the compiled one in compiled code too
    kernel = interpolate_ticks if interpolate == "python" else _interpolate_ticks
    with pytest.raises(ValueError, match=re.escape(INTERPOLATION_FRACTION_OUT_OF_RANGE)):
        kernel(0, 10, gamma)


@pytest.mark.parametrize("pair", [(0, 10), (10, 0), (NAT, INT64_MAX), (INT64_MAX, NAT), (-3, -3)], ids=str)
@pytest.mark.parametrize("interpolate", ["python", "compiled"])
def test_interpolation_of_ticks_answers_its_ends(interpolate, pair):
    # a fraction of zero is the first tick, one of one the second - in either
    # order, and for two ticks at the two ends of int64
    kernel = interpolate_ticks if interpolate == "python" else _interpolate_ticks
    lower, upper = pair
    assert int(kernel(lower, upper, 0.0)) == lower
    assert int(kernel(lower, upper, 1.0)) == upper


def test_interpolation_of_ticks_answers_alike_uncompiled():
    # the compiled twin runs on numpy's scalars of fixed width, so it answers
    # the same where numba compiles nothing - no cast of a negative int64 into
    # uint64 that only compiled code would take (numpy refuses it), no sum
    # that wraps.  Run in a process of its own, with the warnings of numpy's
    # scalar arithmetic as errors
    script = """
import warnings
warnings.simplefilter("error")
from fractions import Fraction
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks
assert not hasattr(_interpolate_ticks, "py_func"), "compiled"
lo, hi = -(2**63), 2**63 - 1
values = [lo, lo + 1, -(2**62) - 5, -3, 0, 3, 2**62, hi - 1, hi]
for a in values:
    for b in values:
        for gamma in (0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 2.0**-60, 1 - 2.0**-53, 5e-324):
            want = int(a + (b - a) * Fraction(gamma))
            assert int(_interpolate_ticks(a, b, gamma)) == want, (a, b, gamma)
try:
    _interpolate_ticks(0, 10, float("nan"))
except ValueError:
    pass
else:
    raise AssertionError("a nan passed")
"""
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], check=False, env=env, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr


def test_jitted_tick_quantile_answers_middle_of_median():
    # the kernel of the quantile called from jitted code takes the same tick
    # path, and answers the middle of the median at a half

    @njit_stable
    def jitted_quantile(group_idx, values):
        return npg_numba.quantile(group_idx, values, 0.5)

    a = np.array([0, 3, -3, 0], dtype="m8[s]")
    res = jitted_quantile(np.array([0, 0, 1, 1]), a)
    np.testing.assert_array_equal(res, np.array([1, -1], dtype="m8[s]"))


def test_timedelta_median_of_huge_ticks_is_exact(impl, rng):
    # ticks around 2**62 carry more bits than the 53 of a float64 mantissa:
    # the mean of the two middles of an even group rounds the answer off the
    # tick grid where float64 averages it, as np.median and the numeric
    # kernel of the numba backend do - the exact integer mean of the ticks
    # does not
    group_idx = rng.integers(0, 40, 400).astype(np.int64)
    ticks = rng.integers(2**62, 2**62 + 10**6, 400, dtype=np.int64)
    a = ticks.view("m8[ns]")
    res = impl.aggregate(group_idx, a, func="median", size=40)
    counts = np.bincount(group_idx, minlength=40)
    for g in range(40):
        part = np.sort(ticks[group_idx == g])
        m = counts[g]
        want = (
            int(part[m // 2])
            if m % 2 == 1
            else _cut_towards_zero(Fraction(int(part[m // 2 - 1]) + int(part[m // 2]), 2))
        )
        assert int(np.asarray(res).view(np.int64)[g]) == want
    # and the nan variant answers the same over the NaT it skips
    a[::3] = np.datetime64("NaT", "ns")
    res_nan = impl.aggregate(group_idx, a, func="nanmedian", size=40)
    good = ~np.isnat(a)
    res_nan_ref = impl.aggregate(group_idx[good], a[good], func="nanmedian", size=40)
    np.testing.assert_array_equal(np.asarray(res_nan).view(np.int64), np.asarray(res_nan_ref).view(np.int64))


@pytest.mark.mt
def test_parallel_path_of_median_answers_same(impl, rng):
    # the groups are cut into ranges the threads work on alone - the answer
    # must not depend on where the cut falls.  The data is big enough for the
    # parallel path to run at all.
    size = 300_000
    groups = 500
    group_idx = rng.integers(0, groups, size).astype(np.int64)
    ticks = rng.integers(-(2**62), 2**62, size, dtype=np.int64)
    a = ticks.view("m8[ns]")
    a[::5] = np.datetime64("NaT", "ns")
    parallel = impl.aggregate(group_idx, a, func="median", size=groups)
    parallel_nan = impl.aggregate(group_idx, a, func="nanmedian", size=groups)
    if impl_name(impl) == "numba":
        # the sequential kernel of the numba backend is the yardstick - the
        # plain one averages the NaT tick like any other, so its groups that
        # hold a NaT are compared as the kernel answers them, and the rest
        # as the plain answer of the aggregation (the NaT of the wrapper)
        nat_groups = np.zeros(groups, dtype=bool)
        np.maximum.at(nat_groups, group_idx[a.view(np.int64) == np.iinfo(np.int64).min], True)
        sequential = npg_numba.dispatching._tick_ops["median"](group_idx, ticks, groups)
        sequential_nan = npg_numba.dispatching._tick_ops["nanmedian"](group_idx, ticks, groups)
        np.testing.assert_array_equal(
            np.asarray(parallel).view(np.int64)[~nat_groups], np.asarray(sequential)[~nat_groups]
        )
        # the groups that hold a NaT answer the NaT of the wrapper
        np.testing.assert_array_equal(
            np.asarray(parallel).view(np.int64)[nat_groups], np.full(int(nat_groups.sum()), np.iinfo(np.int64).min)
        )
        np.testing.assert_array_equal(np.asarray(parallel_nan).view(np.int64), sequential_nan)


@pytest.mark.mt
def test_parallel_path_of_quantile_answers_same(impl, rng):
    # the groups are cut into ranges the threads work on alone - the answer
    # must not depend on where the cut falls.  The data is big enough for the
    # parallel path to run at all.
    size = 300_000
    groups = 500
    group_idx = rng.integers(0, groups, size).astype(np.int64)
    ticks = rng.integers(-(2**62), 2**62, size, dtype=np.int64)
    a = ticks.view("m8[ns]")
    a[::5] = np.datetime64("NaT", "ns")
    for func in ("quantile", "nanquantile"):
        res = impl.aggregate(group_idx, a, func=func, q=0.5, size=groups)
        # the nan variant answers the same as the plain one over the values
        # that are left - and the plain one answers NaT for the groups that
        # hold a NaT
        good = ~np.isnat(a)
        ref = impl.aggregate(group_idx[good], a[good], func="quantile", q=0.5, size=groups)
        nat_groups = np.zeros(groups, dtype=bool)
        np.maximum.at(nat_groups, group_idx[~good], True)
        got = np.asarray(res).view(np.int64)
        if func == "quantile":
            assert np.isnat(np.asarray(res).view("m8[ns]")[nat_groups]).all()
            assert np.array_equal(got[~nat_groups], np.asarray(ref).view(np.int64)[~nat_groups])
        else:
            assert np.array_equal(got, np.asarray(ref).view(np.int64))
        # and the quantile at a half is the median, on the parallel path too
        median = impl.aggregate(group_idx, a, func=func.replace("quantile", "median"), size=groups)
        np.testing.assert_array_equal(res, median)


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
