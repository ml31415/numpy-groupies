"""The bare kernels of the numba backend over temporal values.

The kernels are the low-level entry of the numba backend: they take flat
one-dimensional input and answer in compiled code.  The temporal dtypes
reach them as they are - the comparisons of compiled code order datetime64
and timedelta64 values, and ``val != val`` detects NaT like a nan - so the
selection and the reduction kernels aggregate them directly.  The ones that
cannot (the arithmetic of the moments, the partitions, the truthiness) say
so by name.
"""

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.temporal import temporal_fill_scalar, tick_fill
from numpy_groupies.temporal import resolve_temporal_fill_tick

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


@pytest.mark.parametrize("func", ["median", "nanmedian"])
def test_bare_kernel_answers_median_of_durations_on_ticks(func):
    """The median of durations is answered on the ticks, like the mean - of
    dates it is refused, by the kernel as by ``aggregate()``."""
    group_idx = np.array([0, 0])
    a = np.array([1, 4], dtype="m8[s]")
    res = getattr(npg_numba, func)(group_idx, a, 2)
    assert res.dtype == a.dtype
    # the middle of the ticks 1 and 4 is 2.5 - cut towards zero like
    # np.median, that is 2
    np.testing.assert_array_equal(res, np.array([2, "NaT"], dtype="m8[s]"))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian"])
def test_bare_kernel_cuts_mean_of_durations_towards_zero(func):
    # the kernel of the mean answers the durations on their ticks, and cuts
    # the half of a tick towards zero, positive and negative, like np.mean
    # and np.median of the durations (#282)
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1, 2, -2, -1], dtype="m8[s]")
    res = getattr(npg_numba, func)(group_idx, a, 3)
    assert res.dtype == a.dtype
    np.testing.assert_array_equal(res, np.array([np.mean(a[:2]), np.mean(a[2:]), "NaT"], dtype="m8[s]"))
    np.testing.assert_array_equal(res, np.array([1, -1, "NaT"], dtype="m8[s]"))


@pytest.mark.parametrize("func", ["mean", "nanmean", "median", "nanmedian", "max", "first", "sum", "cumsum"])
@pytest.mark.parametrize("fill_value", [2.5, "5"])
def test_bare_kernel_refuses_fill_naming_no_duration(func, fill_value):
    # a fraction of a tick is no value of the durations: refused in the words
    # of aggregate() (#262) - by the kernels of the ticks, which cut its
    # fraction off silently before, and by the ones that take the durations
    # as they are, which refused it with a ValueError
    group_idx = np.array([0, 0])
    a = np.array([1, 2], dtype="m8[s]")
    with pytest.raises(TypeError, match="names no duration of timedelta64"):
        getattr(npg_numba, func)(group_idx, a, 2, fill_value=fill_value)


@pytest.mark.parametrize(
    "fill_value", [0, 7, True, np.int32(7), np.nan, np.timedelta64(5000, "ms"), np.timedelta64("NaT", "s")]
)
def test_kernel_fills_read_fill_tick_of_aggregate(fill_value):
    # the kernels of the ticks and the ones that take the durations as they
    # are read a fill the one way the engine of aggregate() reads it (#266)
    a_dtype = np.dtype("m8[s]")
    tick = resolve_temporal_fill_tick(fill_value, a_dtype, True)
    assert tick_fill(fill_value, a_dtype) == tick
    assert int(np.asarray(temporal_fill_scalar(fill_value, a_dtype)).view(np.int64)) == tick


@pytest.mark.parametrize("func", ["sum", "max", "mean", "cumsum"])
def test_bare_kernel_refuses_default_marker_like_kernel_of_numbers(func):
    # the default of a bare kernel is spelled None: DEFAULT_FILL_VALUE is
    # refused as the kernels of numbers refuse it, and not read as the NaT
    # where the sum of durations fills with the zero
    group_idx = np.array([0, 0])
    a = np.array([1, 2], dtype="m8[s]")
    kwargs = {} if func == "cumsum" else {"size": 3}
    with pytest.raises(ValueError, match="fill_value must be convertible into timedelta64"):
        getattr(npg_numba, func)(group_idx, a, fill_value=DEFAULT_FILL_VALUE, **kwargs)
    with pytest.raises(ValueError, match="fill_value must be convertible into float64"):
        getattr(npg_numba, func)(group_idx, a.view(np.int64).astype(float), fill_value=DEFAULT_FILL_VALUE, **kwargs)


def test_jitted_kernel_answers_temporal_input():
    """The kernel of the mean is called from jitted code with temporal
    values - the ticks are the int64 the kernel works on."""

    @njit_stable
    def jitted_mean(group_idx, values):
        return npg_numba.mean(group_idx, values)

    group_idx = np.array([0, 0])
    a = np.array(["2011-01-03", "2011-01-01"], dtype="M8[s]")
    res = jitted_mean(group_idx, a)
    np.testing.assert_array_equal(res, np.array(["2011-01-02T00:00:00"], dtype="M8[s]"))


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
