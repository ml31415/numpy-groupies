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
from numpy_groupies.npg_numba.kernel.temporal import (
    fit_temporal_tick,
    plan_temporal_fill,
    temporal_fill_scalar,
    tick_fill,
)
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks, _tick_pair_average
from numpy_groupies.temporal import NAT_TICK as NAT
from numpy_groupies.temporal import resolve_temporal_fill_tick, resolve_temporal_value_tick
from numpy_groupies.tests.helpers import INT64
from numpy_groupies.validation import FILL_NOT_HELD, INTERPOLATION_FRACTION_OUT_OF_RANGE, KERNEL_TEMPORAL_NOT_TAKEN

# ---------------------------------------------------------------------------
# the bare numba kernels, called directly and not through ``aggregate``


@pytest.mark.parametrize(
    "func, desired",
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
def test_bare_kernel_aggregates_datetime_values(func, desired):
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(
        ["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT", "2011-05-01"],
        dtype="M8[s]",
    )
    kernel = getattr(npg_numba, func)
    actual = kernel(group_idx, a, 2)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, np.array(desired, dtype="M8[s]"))


@pytest.mark.parametrize(
    "func, desired",
    [
        ("argmin", [-1, -1]),
        ("argmax", [-1, -1]),
        ("nanargmin", [2, 3]),
        ("nanargmax", [0, 5]),
    ],
)
def test_bare_kernel_fills_group_holding_nat(func, desired):
    """A NaT leaves the plain forms nothing to name, like a nan; the
    nan forms skip it."""
    group_idx = np.array([0, 0, 0, 1, 1, 1])
    a = np.array(
        ["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT", "2011-05-01"],
        dtype="M8[s]",
    )
    kernel = getattr(npg_numba, func)
    assert list(kernel(group_idx, a, 2)) == desired


@pytest.mark.parametrize("func", ["allnan", "anynan", "len", "nanlen"])
def test_bare_kernel_counts_temporal_values(func):
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-02-01", "NaT"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    actual = kernel(group_idx, a, 2)
    desired = {
        "allnan": [False, False],
        "anynan": [True, True],
        "len": [3, 2],
        "nanlen": [2, 1],
    }[func]
    assert list(actual) == desired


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


@pytest.mark.parametrize("func", ["sort", "var", "std", "sum"])
def test_bare_kernel_refuses_uncomputable_input(func):
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    with pytest.raises(
        (TypeError, nb.TypingError), match=re.escape(KERNEL_TEMPORAL_NOT_TAKEN.format(func=func, dtype=a.dtype.name))
    ):
        kernel(group_idx, a, 2)


@pytest.mark.parametrize(
    "func,args,desired",
    [
        # the mean of the ticks, cut towards zero like numpy - the mean of
        # the values themselves would be the business of a sum of durations,
        # which wraps in int64 where the deviations of the ticks stay exact
        ("mean", (2,), "2011-01-02T00:00:00"),
        ("nanmean", (2,), "2011-01-02T00:00:00"),
        ("median", (2,), "2011-01-02T00:00:00"),
        ("nanmedian", (2,), "2011-01-02T00:00:00"),
        ("quantile", (0.5, "linear", 2), "2011-01-02T00:00:00"),
        ("nanquantile", (0.5, "linear", 2), "2011-01-02T00:00:00"),
        ("percentile", (50.0, "linear", 2), "2011-01-02T00:00:00"),
        ("nanpercentile", (50.0, "linear", 2), "2011-01-02T00:00:00"),
    ],
)
def test_bare_kernel_takes_temporal_input_on_ticks(func, args, desired):
    """The kernel of the mean, of the median and of the quantile answers the
    temporal input: it hands the ticks to the kernel of the ticks and views
    the answer back into the unit of the input."""
    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    kernel = getattr(npg_numba, func)
    actual = kernel(group_idx, a, *args)
    assert actual.dtype == a.dtype
    # the second group holds no value - it answers the NaT of the unit
    np.testing.assert_array_equal(actual, np.array([desired, "NaT"], dtype="M8[s]"))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
def test_bare_kernel_returns_mean_and_median_of_durations_on_ticks(func):
    """The mean and the median of durations are answered on the ticks, the
    half of a tick cut towards zero on both sides of it, like ``np.mean`` and
    ``np.median``."""
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1, 4, -4, -1], dtype="m8[s]")
    actual = getattr(npg_numba, func)(group_idx, a, 3)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, np.array([2, -2, "NaT"], dtype="m8[s]"))


# a fraction of a tick and a string name no duration
_FILLS_NAMING_NO_DURATION = [
    pytest.param(2.5, TypeError, FILL_NOT_HELD.format(fill=2.5, fill_word="a float", result="durations"), id="fraction"),
    pytest.param("5", TypeError, FILL_NOT_HELD.format(fill="5", fill_word="a string", result="durations"), id="string"),
]


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian", "max", "first", "sum", "cumsum"])
@pytest.mark.parametrize(("fill_value", "error", "words"), _FILLS_NAMING_NO_DURATION)
def test_bare_kernel_refuses_fill_naming_no_duration(func, fill_value, error, words):
    # a fraction of a tick names no duration: refused in the words of
    # aggregate()
    group_idx = np.array([0, 0])
    a = np.array([1, 2], dtype="m8[s]")
    kwargs = {} if func == "cumsum" else {"size": 3}
    with pytest.raises(error, match=re.escape(words)):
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
    # one reading of the fill for aggregate() and the kernels: an
    # integer names its tick, no fill or a nan is NaT or zero by the function, a
    # date or a duration is read in the unit of the values
    a_dtype = np.dtype(a_dtype)
    assert resolve_temporal_fill_tick(fill_value, a_dtype, default_is_nat) == tick
    assert tick_fill(fill_value, a_dtype, default_is_nat) == tick
    assert int(np.asarray(temporal_fill_scalar(fill_value, a_dtype, default_is_nat)).view(np.int64)) == tick


def test_jitted_kernel_takes_temporal_input():
    """The kernels of the mean, the median and the quantile are called from jitted code
    with temporal values - the ticks are the int64 the kernel works on, and
    the quantile at a half is the middle of the median there too."""

    @njit_stable
    def jitted_mean(group_idx, a):
        return npg_numba.mean(group_idx, a)

    @njit_stable
    def jitted_median(group_idx, a):
        return npg_numba.median(group_idx, a)

    @njit_stable
    def jitted_quantile(group_idx, a):
        return npg_numba.quantile(group_idx, a, 0.5)

    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    halves = np.array([0, 3, -3, 0], dtype="m8[s]")
    for jitted in (jitted_mean, jitted_median, jitted_quantile):
        np.testing.assert_array_equal(jitted(group_idx, a), np.array(["2011-01-02T00:00:00"], dtype="M8[s]"))
        np.testing.assert_array_equal(jitted(np.array([0, 0, 1, 1]), halves), np.array([1, -1], dtype="m8[s]"))


@pytest.mark.parametrize("unit", ["M8[s]", "m8[s]"])
def test_sort_of_numba_makes_no_move_with_nat_in_values(unit):
    # the bare sort kernel refuses temporal input because numba's sort hands an
    # array holding NaT back unsorted (numba/numba#10981); when numba sorts it
    # like numpy, this test fails and the kernel can take the values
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
    with pytest.raises(
        (TypeError, nb.TypingError), match=re.escape(KERNEL_TEMPORAL_NOT_TAKEN.format(func="sort", dtype=a.dtype.name))
    ):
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


_DATE = np.datetime64("2000-01-01", "s")
_DURATION = np.timedelta64(5, "s")
_INTEGERS = np.array([1, 2, 3])
_DURATIONS = np.array([10, 20, 30]).view("m8[s]")

# what each kernel answers of integers and of durations, in the words of the refusal
_RESULT_OF_INTEGERS = [
    ("sum", "integers"),
    ("min", "integers"),
    ("max", "integers"),
    ("mean", "floats"),
    ("median", "floats"),
    ("nunique", "counts"),
    ("argmin", "positions"),
]
_RESULT_OF_DURATIONS = [
    ("sum", "durations"),
    ("min", "durations"),
    ("max", "durations"),
    ("mean", "durations"),
    ("median", "durations"),
    ("nunique", "counts"),
    ("argmin", "positions"),
]

# no number is a date and none a duration (the kernels answered the TypingError of the compiler)
_TEMPORAL_FILLS_OF_INTEGERS = [
    pytest.param(func, _INTEGERS, fill, fill_word, result, id=f"{func} of integers, {fill_word}")
    for func, result in _RESULT_OF_INTEGERS
    for fill, fill_word in [(_DATE, "a date"), (_DURATION, "a duration")]
]
# a date is no duration (it was read as ticks of one)
_DATE_FILLS_OF_DURATIONS = [
    pytest.param(func, _DURATIONS, _DATE, "a date", result, id=f"{func} of durations, a date")
    for func, result in _RESULT_OF_DURATIONS
]
_REFUSED_TEMPORAL_FILLS = [*_TEMPORAL_FILLS_OF_INTEGERS, *_DATE_FILLS_OF_DURATIONS]


@pytest.mark.parametrize(("func", "a", "fill", "fill_word", "result"), _REFUSED_TEMPORAL_FILLS)
def test_bare_kernel_refuses_temporal_fill(func, a, fill, fill_word, result):
    with pytest.raises(TypeError) as refusal:
        getattr(npg_numba, func)(np.array([0, 0, 2]), a, 3, fill)
    assert str(refusal.value) == FILL_NOT_HELD.format(fill=fill, fill_word=fill_word, result=result)


@pytest.mark.parametrize("func", ["sum", "mean", "min"])
def test_bare_kernel_reads_unit_of_fill(func):
    # fill of column kind read in unit of column - int() reads value, forgets unit
    group_idx = np.array([0, 0, 2])
    seconds = np.array([10, 20, 30], dtype=np.int64).view("m8[s]")
    days = np.array([1, 2, 3], dtype=np.int64).view("m8[D]")
    kernel = getattr(npg_numba, func)
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, np.timedelta64(5, "D"))[1], np.timedelta64(432000, "s"))
    np.testing.assert_array_equal(kernel(group_idx, days, 3, np.timedelta64(172800, "s"))[1], np.timedelta64(2, "D"))
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, np.timedelta64(5, "s"))[1], np.timedelta64(5, "s"))
    # plain number names tick of that unit, as for aggregate()
    np.testing.assert_array_equal(kernel(group_idx, seconds, 3, 7)[1], np.timedelta64(7, "s"))


# the units of a fill and of the values, the generic one too
_UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as", "generic"]
# the ticks of a fill: NaT, the ends of int64 and ticks between them
_FILL_TICKS = [NAT, 0, 1, -1, 12, 7 * 86400, 2**62, INT64.max, -INT64.max, 123_456_789_012_345, -987_654_321]
# the pairs of units, either way round, of which one tick of the longer is more than int64 ticks of the shorter in
# lowest terms (a day is 8.64e22 attoseconds), for dates and durations alike
_RATIO_BEYOND_INT64 = {
    "Y": ("ps", "fs", "as"),
    "M": ("fs", "as"),
    "W": ("fs", "as"),
    "D": ("fs", "as"),
    "h": ("as",),
    "m": ("as",),
}
# the units shorter than a month, which a date in years or months is no fixed number of
_SHORTER_THAN_MONTH = ("W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
# the (kind, unit of the fill, unit of the values) compiled code refuses while it plans the kernel: a ratio beyond
# int64, and a date in years or months against a date of a shorter unit
_REFUSED_UNIT_PAIRS = frozenset(
    {
        (kind, *pair)
        for kind in ("M", "m")
        for longer, shorter_units in _RATIO_BEYOND_INT64.items()
        for shorter in shorter_units
        for pair in ((longer, shorter), (shorter, longer))
    }
    | {
        ("M", *pair)
        for calendar in ("Y", "M")
        for shorter in _SHORTER_THAN_MONTH
        for pair in ((calendar, shorter), (shorter, calendar))
    }
)


@njit_stable
def _fit_tick_compiled(fill, plan):
    return fit_temporal_tick(fill, plan)


def _read_outcome(read, *args):
    """The tick ``read`` gives, or the class of its refusal.

    Which ticks of a pair of units are refused at run time (beyond int64, or cut) is no list of its own, and the
    two worlds word the same refusal differently - the class is what they share.
    """
    try:
        return int(read(*args))
    except (TypeError, ValueError, OverflowError) as error:
        return type(error)


@pytest.mark.parametrize("kind", ["M", "m"])
@pytest.mark.parametrize("fill_unit", _UNITS)
def test_compiled_fill_tick_agrees_with_python_for_every_unit(kind, fill_unit):
    # a fill of another unit is read from compiled code as from python, or
    # refused while it is planned - exactly the pairs of _REFUSED_UNIT_PAIRS,
    # not with numpy's raw OverflowError of a common unit it cannot form
    # (a day against picoseconds); the words are pinned in test_validation.py
    fill_type = nb.typeof(np.array(0, np.int64).view(f"{kind}8[{fill_unit}]")[()])
    refused = set()
    for unit in _UNITS:
        out_dtype = np.dtype(f"{kind}8[{unit}]")
        try:
            plan = plan_temporal_fill(fill_type, out_dtype, True)
        except TypeError:
            refused.add(unit)
            continue
        for tick in _FILL_TICKS:
            fill = np.array(tick, np.int64).view(f"{kind}8[{fill_unit}]")[()]
            actual = _read_outcome(_fit_tick_compiled, fill, plan)
            desired = _read_outcome(resolve_temporal_value_tick, fill, out_dtype)
            assert actual == desired, (unit, tick)
    assert refused == {unit for unit in _UNITS if (kind, fill_unit, unit) in _REFUSED_UNIT_PAIRS}


# ---------------------------------------------------------------------------
# the building blocks of the ticks against python integers, beyond what the
# reference computes exactly

# ``int`` of a fraction cuts it towards zero, the rule of the ticks

# the two forms of the interpolation between two ticks: python's and numba's
_INTERPOLATIONS = {"python": interpolate_ticks, "compiled": _interpolate_ticks}


@pytest.mark.parametrize("interpolate", list(_INTERPOLATIONS))
def test_interpolation_of_ticks_is_exact_over_whole_int64_range(rng, interpolate):
    # exact and cut towards zero over the corners of int64, spans beyond it and
    # random pairs; the middle is the one of ``_tick_pair_average``
    kernel = _INTERPOLATIONS[interpolate]
    corners = [NAT, NAT + 1, -(2**62) - 5, -3, -1, 0, 1, 3, 2**53 + 1, 2**62, INT64.max - 1, INT64.max]
    gammas = [0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 0.1, 0.9, 0.49, 0.51, 2.0**-60, 1 - 2.0**-53, 5e-324]
    pairs = [(a, b) for a in corners for b in corners]
    pairs += [(int(a), int(b)) for a, b in rng.integers(NAT, INT64.max, (2_000, 2), dtype=np.int64, endpoint=True)]
    for (a, b), drawn_gamma in zip(pairs, rng.random(len(pairs))):
        for gamma in [*gammas, float(drawn_gamma)]:
            desired = int(a + (b - a) * Fraction(gamma))
            assert int(kernel(a, b, gamma)) == desired, (a, b, gamma)
        assert int(kernel(a, b, 0.5)) == int(_tick_pair_average(np.int64(a), np.int64(b)))


@pytest.mark.parametrize("gamma", [-0.1, 1.5, -(2.0**-1074), 1 + 2.0**-52, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("interpolate", list(_INTERPOLATIONS))
def test_interpolation_of_ticks_refuses_fraction_outside_unit_interval(interpolate, gamma):
    # the fraction of the way between two ticks is in [0, 1]: one outside, a
    # nan or an infinity, would extrapolate or answer garbage - both forms
    # refuse it in the same words, the compiled one in compiled code too
    kernel = _INTERPOLATIONS[interpolate]
    with pytest.raises(ValueError, match=re.escape(INTERPOLATION_FRACTION_OUT_OF_RANGE)):
        kernel(0, 10, gamma)


def test_exact_arithmetic_of_ticks_matches_uncompiled():
    # the compiled building blocks answer alike uncompiled, on numpy's scalars of
    # fixed width; in a process of its own, with numpy's scalar warnings as errors
    script = """
import random
import warnings
warnings.simplefilter("error")
from fractions import Fraction
from numpy_groupies.npg_numba.ops.order import _interpolate_ticks
from numpy_groupies.npg_numba.words import (
    add_with_carry, compose_int64, cut_mean_of_words, round_mean_of_words,
)
assert not hasattr(_interpolate_ticks, "py_func"), "compiled"
lo, hi = -(2**63), 2**63 - 1
values = [lo, lo + 1, -(2**62) - 5, -3, 0, 3, 2**62, hi - 1, hi]
for a in values:
    for b in values:
        for gamma in (0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 2.0**-60, 1 - 2.0**-53, 5e-324):
            desired = int(a + (b - a) * Fraction(gamma))
            assert int(_interpolate_ticks(a, b, gamma)) == desired, (a, b, gamma)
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
        low, carry = add_with_carry(low, value)
        high += carry
    exact = Fraction(sum(group), len(group))
    assert float(round_mean_of_words(high, low, len(group))) == float(exact), group
    assert int(compose_int64(*cut_mean_of_words(high, low, len(group)))) == int(exact), group
"""
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    done = subprocess.run([sys.executable, "-c", script], check=False, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("count", [2, 3])
def test_bare_tick_mean_is_exact_for_every_span(rng, count):
    # the tick mean sums a group exactly in two words, also with the ends of
    # int64 apart, against python integers in one call
    corners = [NAT + 1, NAT + 2, -(2**62) - 5, -(2**62), -1, 0, 1, 2**62, 2**62 + 5, INT64.max - 1, INT64.max]
    groups = [[a, b, b][:count] for a in corners for b in corners]
    groups += [[int(v) for v in rng.integers(NAT + 1, INT64.max, count, dtype=np.int64)] for _ in range(500)]
    group_idx = np.repeat(np.arange(len(groups)), count)
    ticks = np.array(groups, dtype=np.int64).ravel()
    actual = npg_numba.dispatching._tick_ops["mean"](group_idx, ticks, len(groups))
    assert [int(tick) for tick in actual] == [int(Fraction(sum(group), count)) for group in groups]


# the ticks of two groups of two, the answer of the tick kernel: the tick of the NaT is the smallest one, and the
# plain kernel takes its group over with it, the way the plain kernel of the numbers takes the group of a nan over,
# and answers the NaT of the unit; the nan kernel leaves it out and answers the value of the ticks that remain.  An
# even group whose middles sum beyond the window of int64: the exact average of (2**62, 2**62 + 1) is a half above
# 2**62, and of their negatives a half below -2**62 - the half is cut towards zero
_TICK_KERNEL_CALLS = [
    ("mean", [10, NAT, 3, 5], [NAT, 4]),
    ("nanmean", [10, NAT, 3, 5], [10, 4]),
    ("median", [NAT, 10, 3, 5], [NAT, 4]),
    ("nanmedian", [NAT, 10, 3, 5], [10, 4]),
    ("nanmedian", [2**62, 2**62 + 1, -(2**62), -(2**62) - 1], [2**62, -(2**62)]),
]


@pytest.mark.parametrize(("func", "ticks", "desired"), _TICK_KERNEL_CALLS)
def test_bare_tick_kernel_of_two_groups(func, ticks, desired):
    """The tick kernel sees the ticks alone, of the NaT as well."""
    actual = npg_numba.dispatching._tick_ops[func](np.array([0, 0, 1, 1]), np.array(ticks, dtype=np.int64), 2)
    np.testing.assert_array_equal(actual, np.array(desired, dtype=np.int64))
