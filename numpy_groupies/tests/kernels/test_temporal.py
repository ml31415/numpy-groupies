"""The bare kernels of the numba backend over temporal values.

The kernels are the low-level entry of the numba backend: they take flat
one-dimensional input and answer in compiled code.  The temporal dtypes
reach them as they are - the comparisons of compiled code order datetime64
and timedelta64 values, and ``val != val`` detects NaT like a nan - so the
selection and the reduction kernels aggregate them directly.  The ones that
cannot (the arithmetic of the moments, the partitions, the truthiness) say
so by name.
"""

import os
import re
import subprocess
import sys
from fractions import Fraction

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.exact import interpolate_ticks
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.temporal import temporal_fill_scalar, tick_fill
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks, _tick_pair_average
from numpy_groupies.temporal import NAT_TICK as NAT
from numpy_groupies.temporal import resolve_temporal_fill_tick
from numpy_groupies.validation import INTERPOLATION_FRACTION_OUT_OF_RANGE

# ---------------------------------------------------------------------------
# the bare numba kernels
#
# The kernels are called here and not through ``aggregate``: the tests are
# about what the kernel answers, not about the dispatch that reaches it.


@pytest.mark.parametrize(
    "func, expected",
    [
        # NaT is the smallest tick, so it wins the minimum of its group -
        # numpy answers NaT for the minimum of a group that holds one - and
        # it poisons the maximum of its group
        ("min", ["NaT", "NaT"]),
        ("max", ["NaT", "NaT"]),
        ("nanmin", ["2011-01-01", "2011-02-01"]),
        ("nanmax", ["2011-01-03", "2011-05-01"]),
        ("first", ["2011-01-03", "2011-02-01"]),
        ("last", ["2011-01-01", "2011-05-01"]),
        ("nanfirst", ["2011-01-03", "2011-02-01"]),
        ("nanlast", ["2011-01-01", "2011-05-01"]),
    ],
)
def test_bare_kernel_aggregates_datetime_values(func, expected):
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(
        ["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT", "2011-05-01"],
        dtype="M8[s]",
    )
    kernel = getattr(npg_numba, func)
    res = kernel(group_idx, a, 2)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array(expected, dtype="M8[s]"))


@pytest.mark.parametrize(
    "func, expected",
    [
        ("argmin", [-1, -1]),
        ("argmax", [-1, -1]),
        ("nanargmin", [2, 3]),
        ("nanargmax", [0, 5]),
    ],
)
def test_bare_kernel_fills_group_holding_nat(func, expected):
    """A NaT leaves the plain forms nothing to name, like a nan (#244); the
    nan forms skip it."""
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(
        ["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT", "2011-05-01"],
        dtype="M8[s]",
    )
    kernel = getattr(npg_numba, func)
    assert list(kernel(group_idx, a, 2)) == expected


@pytest.mark.parametrize("func", ["allnan", "anynan", "len", "nanlen"])
def test_bare_kernel_counts_temporal_values(func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    res = kernel(group_idx, a, 2)
    expected = {
        "allnan": [False, False],
        "anynan": [True, True],
        "len": [3, 2],
        "nanlen": [2, 1],
    }[func]
    assert list(res) == expected


def test_bare_kernel_sums_durations():
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([5, "NaT", 3, 1, 7], dtype="m8[s]")
    # the plain sum carries the NaT (numpy adds it into the sum), the nan
    # variant skips it
    np.testing.assert_array_equal(npg_numba.sum(group_idx, a, 2), np.array(["NaT", 8], dtype="m8[s]"))
    np.testing.assert_array_equal(npg_numba.nansum(group_idx, a, 2), np.array([8, 8], dtype="m8[s]"))


def test_bare_kernel_accumulates_durations_with_nat():
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([5, "NaT", 3, 1, 7], dtype="m8[s]")
    # the NaT poisons the rest of its own group and of no other one
    np.testing.assert_array_equal(
        npg_numba.cumsum(group_idx, a),
        np.array([5, "NaT", "NaT", 1, 8], dtype="m8[s]"),
    )


@pytest.mark.parametrize("func", ["sort", "var", "std", "sum", "median", "nanmedian"])
def test_bare_kernel_refuses_uncomputable_input(func):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    with pytest.raises((TypeError, nb.TypingError), match="takes no datetime64"):
        kernel(group_idx, a, 2)


@pytest.mark.parametrize(
    "func,args,expected",
    [
        # the mean of the ticks, cut towards zero like numpy - the mean of
        # the values themselves would be the business of a sum of durations,
        # which wraps in int64 where the deviations of the ticks stay exact
        ("mean", (2,), "2011-01-02T00:00:00"),
        ("nanmean", (2,), "2011-01-02T00:00:00"),
        ("quantile", (0.5, "linear", 2), "2011-01-02T00:00:00"),
        ("nanquantile", (0.5, "linear", 2), "2011-01-02T00:00:00"),
        ("percentile", (50.0, "linear", 2), "2011-01-02T00:00:00"),
        ("nanpercentile", (50.0, "linear", 2), "2011-01-02T00:00:00"),
    ],
)
def test_bare_kernel_answers_temporal_input_on_ticks(func, args, expected):
    """The kernel of the mean and of the quantile answers the
    temporal input: it hands the ticks to the kernel of the ticks and views
    the answer back into the unit of the input."""
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    res = kernel(group_idx, a, *args)
    assert res.dtype == a.dtype
    # the second group holds no value - it answers the NaT of the unit
    np.testing.assert_array_equal(res, np.array([expected, "NaT"], dtype="M8[s]"))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
def test_bare_kernel_answers_mean_and_median_of_durations_on_ticks(func):
    """The mean and the median of durations are answered on the ticks, the
    half of a tick cut towards zero on both sides of it, like ``np.mean`` and
    ``np.median`` (#282) - the median of dates is refused, by the kernel as
    by ``aggregate()``."""
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1, 4, -4, -1], dtype="m8[s]")
    res = getattr(npg_numba, func)(group_idx, a, 3)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array([2, -2, "NaT"], dtype="m8[s]"))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian", "max", "first", "sum", "cumsum"])
@pytest.mark.parametrize(
    ("fill_value", "error", "words"),
    [
        (2.5, TypeError, "names no duration of timedelta64"),
        ("5", TypeError, "names no duration of timedelta64"),
        (DEFAULT_FILL_VALUE, ValueError, "fill_value must be convertible into timedelta64"),
    ],
    ids=["fraction", "string", "default marker"],
)
def test_bare_kernel_refuses_fill_naming_no_duration(func, fill_value, error, words):
    # a fraction of a tick names no duration: refused in the words of
    # aggregate() (#262) - by the kernels of the ticks, which cut its fraction
    # off silently before, and by the ones that take the durations as they
    # are.  The marker of aggregate()'s default is no fill of a bare kernel,
    # whose default is spelled None: refused as the kernels of numbers refuse
    # it, and not read as the NaT where the sum of durations fills with zero
    group_idx = np.array([0, 0])
    a = np.array([1, 2], dtype="m8[s]")
    kwargs = {} if func == "cumsum" else {"size": 3}
    with pytest.raises(error, match=words):
        getattr(npg_numba, func)(group_idx, a, fill_value=fill_value, **kwargs)


@pytest.mark.parametrize(
    ("fill_value", "a_dtype", "default_is_nat", "tick"),
    [
        (7, "m8[s]", True, 7),
        (7, "m8[s]", False, 7),
        (True, "m8[s]", True, 1),
        (np.int32(7), "M8[s]", False, 7),
        (np.nan, "m8[s]", True, NAT),
        (np.nan, "m8[s]", False, 0),
        (np.float32("nan"), "M8[s]", True, NAT),
        (None, "M8[s]", False, 0),
        (DEFAULT_FILL_VALUE, "M8[s]", True, NAT),
        (DEFAULT_FILL_VALUE, "M8[s]", False, 0),
        (np.timedelta64(5, "s"), "m8[ms]", True, 5000),
        (np.datetime64("1970-01-02", "D"), "M8[s]", True, 86400),
        (np.timedelta64("NaT", "ms"), "m8[s]", False, NAT),
    ],
)
def test_fill_tick_is_read_alike_by_engine_and_kernels(fill_value, a_dtype, default_is_nat, tick):
    # one reading of the fill for every stage of the engine of aggregate()
    # (#266) and for the kernels: a plain integer names its tick whatever the
    # default, the missing answer - unnamed or a nan - is the NaT of the
    # functions that fill with it and the zero of the others, a date or a
    # duration is read in the unit of the values.  The kernels fill with the
    # NaT, and take no marker of aggregate()'s default
    a_dtype = np.dtype(a_dtype)
    assert resolve_temporal_fill_tick(fill_value, a_dtype, default_is_nat) == tick
    if default_is_nat and fill_value is not DEFAULT_FILL_VALUE:
        assert tick_fill(fill_value, a_dtype) == tick
        assert int(np.asarray(temporal_fill_scalar(fill_value, a_dtype)).view(np.int64)) == tick


def test_jitted_kernel_answers_temporal_input():
    """The kernels of the mean and the quantile are called from jitted code
    with temporal values - the ticks are the int64 the kernel works on, and
    the quantile at a half is the middle of the median there too."""

    @njit_stable
    def jitted_mean(group_idx, values):
        return npg_numba.mean(group_idx, values)

    @njit_stable
    def jitted_quantile(group_idx, values):
        return npg_numba.quantile(group_idx, values, 0.5)

    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    res = jitted_mean(group_idx, a)
    np.testing.assert_array_equal(res, np.array(["2011-01-02T00:00:00"], dtype="M8[s]"))
    halves = np.array([0, 3, -3, 0], dtype="m8[s]")
    for jitted in (jitted_mean, jitted_quantile):
        np.testing.assert_array_equal(jitted(np.array([0, 0, 1, 1]), halves), np.array([1, -1], dtype="m8[s]"))


@pytest.mark.parametrize("unit", ["M8[s]", "m8[s]"])
def test_sort_of_numba_makes_no_move_with_nat_in_values(unit):
    # why the bare sort kernel refuses temporal input: the sort of numba
    # itself does not survive a NaT.  Its comparison makes the NaT
    # incomparable - both < and > answer False where a value takes part -
    # and the sort makes no move at all, it hands the input back, while
    # numpy sorts the NaT to the end of the array (numpy/numpy#12629,
    # fixed by numpy/numpy#12658).  Without a NaT the sort of numba is
    # correct, and its partition answers the NaT the way numpy does - so
    # the machinery is there, the comparison of the sort just does not use
    # it.  This test is the watchman of the fix: when numba sorts a
    # temporal array holding a NaT like numpy does, the assertion about the
    # untouched input fails - and the bare sort kernel of this package can
    # take the values then.
    @njit_stable
    def nb_sort(x):
        return np.sort(x)

    @njit_stable
    def nb_argsort(x):
        return np.argsort(x)

    @njit_stable
    def nb_lt(a, b):
        return a < b

    # the NaT of the unit of the values: the constructor of the dtype would
    # build a NaT without a unit, and that is deprecated in numpy
    nat = np.array("NaT", dtype=unit)[()]
    a = np.array([30, 10, 20], dtype=np.int64).view(unit)
    a[1] = nat
    # the comparison of numba: the NaT is incomparable, both ways False
    assert not nb_lt(a[1], a[0])
    assert not nb_lt(a[0], a[1])
    # the sort makes no move - the input comes back
    np.testing.assert_array_equal(nb_sort(a).view(np.int64), a.view(np.int64))
    assert list(nb_argsort(a)) == [0, 1, 2]
    # and numpy sorts the NaT to the end, where the values come first
    np.testing.assert_array_equal(np.sort(a).view(np.int64), np.array([20, 30, np.iinfo(np.int64).min], dtype=np.int64))
    # the refusal of the kernel says what aggregate() does instead - the
    # degeneration of the sort is reported upstream as numba/numba#10981,
    # and when it is fixed, this test is the one that notices
    group_idx = np.array([0, 0, 0])
    kind = "datetime64" if unit.startswith("M8") else "timedelta64"
    with pytest.raises((TypeError, nb.TypingError), match="takes no " + kind):
        npg_numba.sort(group_idx, a, 1)


def test_bare_kernels_and_aggregate_entry_agree():
    # the low-level entry and the high-level one answer the same temporal
    # questions the same way
    group_idx = np.array([0, 0, 0, 1, 1, 2])
    a = np.array(
        ["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT", "2011-05-01"],
        dtype="M8[s]",
    )
    for func in ["min", "max", "nanmin", "nanmax", "first", "last", "nanfirst", "nanlast"]:
        kernel = getattr(npg_numba, func)
        bare = kernel(group_idx, a, 3)
        called = npg_numba.aggregate(group_idx, a, func=func, size=3)
        np.testing.assert_array_equal(bare, called)


# ---------------------------------------------------------------------------
# fill value of another kind


@pytest.mark.parametrize("func", ["sum", "min", "max", "mean", "median", "nunique", "argmin"])
@pytest.mark.parametrize("fill", [np.datetime64("2000-01-01", "s"), np.timedelta64(5, "s")])
def test_bare_kernel_refuses_temporal_fill(func, fill):
    # no number is a date and no number a duration: kernels answered compiler
    # TypingError, which is neither the class of the complaint nor its message
    group_idx = np.array([0, 0, 2])
    a = np.array([1, 2, 3])
    kernel = getattr(npg_numba, func)
    with pytest.raises(TypeError, match="is no number"):
        kernel(group_idx, a, 3, fill)


@pytest.mark.parametrize("func", ["min", "max", "sum", "mean", "median", "argmin", "nunique"])
def test_bare_kernel_refuses_fill_of_other_kind(func):
    # five seconds are no date, date no duration: one read as ticks of other
    group_idx = np.array([0, 0, 2])
    a = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    kernel = getattr(npg_numba, func)
    with pytest.raises(TypeError, match="is a date, the values are durations"):
        kernel(group_idx, a, 3, np.datetime64("2000-01-01", "s"))


@pytest.mark.parametrize("func", ["sum", "mean", "min"])
def test_bare_kernel_reads_unit_of_fill(func):
    # fill of column kind read in unit of column - int() reads value, forgets unit
    group_idx = np.array([0, 0, 2])
    seconds = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    days = np.array([1, 2, 3], dtype=np.int64).view("m8[D]")
    kernel = getattr(npg_numba, func)
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, np.timedelta64(5, "D"))[1], np.timedelta64(432000, "s"))
    np.testing.assert_array_equal(kernel(group_idx, days, 3, np.timedelta64(5, "s"))[1], np.timedelta64(0, "D"))
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, np.timedelta64(5, "s"))[1], np.timedelta64(5, "s"))
    # plain number names tick of that unit, as for aggregate()
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, 7)[1], np.timedelta64(7, "s"))


# ---------------------------------------------------------------------------
# the building blocks of the ticks
#
# The exact middle of two ticks, the exact interpolation between two of them
# and the gate of the tick mean, measured on their own against the python
# integers: the values are beyond what the reference computes exactly, and a
# test of the blocks needs no backend.

INT64_MAX = np.iinfo(np.int64).max


def _cut(value):
    # (``int`` of a fraction cuts it towards zero, the rule of the ticks)
    return int(value)


@pytest.mark.parametrize("interpolate", ["python", "compiled"])
def test_interpolation_of_ticks_is_exact_over_whole_int64_range(rng, interpolate):
    # the tick a fraction of the way between two ticks is the exact value of
    # the python integers and the float of the fraction, cut towards zero -
    # over the corners of int64, both signs and spans beyond int64, the two
    # ticks in either order, fractions of every size down to the smallest
    # float and the two ends, and random pairs; the middle is the one of the
    # median, bit for bit (``_tick_pair_average``, measured here as well)
    kernel = interpolate_ticks if interpolate == "python" else _interpolate_ticks
    corners = [NAT, NAT + 1, -(2**62) - 5, -3, -1, 0, 1, 3, 2**53 + 1, 2**62, INT64_MAX - 1, INT64_MAX]
    gammas = [0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 0.1, 0.9, 0.49, 0.51, 2.0**-60, 1 - 2.0**-53, 5e-324]
    pairs = [(a, b) for a in corners for b in corners]
    pairs += [(int(a), int(b)) for a, b in rng.integers(NAT, INT64_MAX, (2_000, 2), dtype=np.int64, endpoint=True)]
    for (a, b), drawn_gamma in zip(pairs, rng.random(len(pairs))):
        for gamma in [*gammas, float(drawn_gamma)]:
            want = _cut(a + (b - a) * Fraction(gamma))
            assert int(kernel(a, b, gamma)) == want, (a, b, gamma)
        assert int(kernel(a, b, 0.5)) == int(_tick_pair_average(np.int64(a), np.int64(b)))


@pytest.mark.parametrize("gamma", [-0.1, 1.5, -(2.0**-1074), 1 + 2.0**-52, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("interpolate", ["python", "compiled"])
def test_interpolation_of_ticks_refuses_fraction_outside_unit_interval(interpolate, gamma):
    # the fraction of the way between two ticks is in [0, 1]: one outside, a
    # nan or an infinity, would extrapolate or answer garbage - both twins
    # refuse it in the same words, the compiled one in compiled code too
    kernel = interpolate_ticks if interpolate == "python" else _interpolate_ticks
    with pytest.raises(ValueError, match=re.escape(INTERPOLATION_FRACTION_OUT_OF_RANGE)):
        kernel(0, 10, gamma)


def test_exact_arithmetic_of_ticks_answers_alike_uncompiled():
    # the compiled twins run on numpy's scalars of fixed width, so they answer
    # the same where numba compiles nothing - no cast of a negative int64 into
    # uint64 that only compiled code would take (numpy refuses it), no sum
    # that wraps: the interpolation of the quantile, and the words of the
    # exact mean - summed, divided, rounded to a float once and cut towards
    # zero, held against the python integers over the corners of int64, the
    # halves of a float that a second rounding would break and random groups.
    # Run in a process of its own, with the warnings of numpy's scalar
    # arithmetic as errors
    script = """
import random
import warnings
warnings.simplefilter("error")
from fractions import Fraction
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks
from numpy_groupies.npg_numba.ops.averaging import (
    _add_with_carry_c, _cut_mean_of_words_c, _int64_of_magnitude_c, _mean_of_words_c,
)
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
groups = [[a, b, b] for a in values for b in values]
groups += [[2**60 + 128] * 16 + [2**60 + 129], [-(2**60) - 128] * 16 + [-(2**60) - 129], [2**52 + 1] * 3 + [0]]
# and random groups of up to 40 values, over all of int64 and near 2**62 of
# either sign: sums of two words, divided long and rounded
draw = random.Random(0)
for _ in range(200):
    reach = draw.choice([(lo, hi), (2**62 - 2**40, 2**62), (-(2**62), -(2**62) + 2**40)])
    groups.append([draw.randint(*reach) for _ in range(draw.randint(1, 40))])
for group in groups:
    high, low = 0, 0
    for value in group:
        low, carry = _add_with_carry_c(low, value)
        high += carry
    exact = Fraction(sum(group), len(group))
    assert float(_mean_of_words_c(high, low, len(group))) == float(exact), group
    assert int(_int64_of_magnitude_c(*_cut_mean_of_words_c(high, low, len(group)))) == int(exact), group
"""
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], check=False, env=env, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("count", [2, 3])
def test_bare_tick_mean_is_exact_for_every_span(rng, count):
    # the kernel of the tick mean sums the ticks of a group exactly, in two
    # words, for every span of them - the ends of int64 apart as well, where
    # a sum of deviations from the first tick leaves int64 (#295:
    # [-2**62, 2**62 + 5] answered a tick near the NaT).  Measured against the
    # python integers, over the corners of the range and random groups drawn
    # over all of it, in one call
    corners = [NAT + 1, NAT + 2, -(2**62) - 5, -(2**62), -1, 0, 1, 2**62, 2**62 + 5, INT64_MAX - 1, INT64_MAX]
    groups = [[a, b, b][:count] for a in corners for b in corners]
    groups += [[int(v) for v in rng.integers(NAT + 1, INT64_MAX, count, dtype=np.int64)] for _ in range(500)]
    group_idx = np.repeat(np.arange(len(groups)), count)
    ticks = np.array(groups, dtype=np.int64).ravel()
    got = npg_numba.dispatching._tick_ops["mean"](group_idx, ticks, len(groups))
    assert [int(tick) for tick in got] == [_cut(Fraction(sum(group), count)) for group in groups]
