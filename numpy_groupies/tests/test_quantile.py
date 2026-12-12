"""The quantile and the percentile of every group.

The quantile is an order statistic like the median: it names a position
between the values of a group, and the two values it falls between are
interpolated the way numpy interpolates them.  The tests compare against
``np.quantile`` over the values of every group, which the reference module
computes one group at a time.
"""

import numpy as np
import pytest

from numpy_groupies import aggregate_nb, aggregate_np, aggregate_py
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_matches_the_group_loop_values

_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
_METHODS = ("linear", "lower", "higher", "midpoint", "nearest")


def _compare(impl, block, func, **kwargs):
    """The result of the backend against the reference, group by group."""
    assert_matches_the_group_loop_values(impl, block.group_idx, block.a, func, block.size, rtol=1e-12, **kwargs)


@pytest.mark.parametrize("q", _QUANTILES)
@pytest.mark.parametrize("method", _METHODS)
def test_answers_like_numpy(impl, block, q, method):
    """Every group answers with the quantile of its values, interpolated as numpy does."""
    _compare(impl, block, "quantile", q=q, method=method)


@pytest.mark.parametrize("q", _QUANTILES)
def test_percentile_answers_like_numpy(impl, block, q):
    """The percentile is the quantile in percent."""
    _compare(impl, block, "percentile", q=q)


def test_without_q_asked_for_is_median(impl, block):
    """Without a quantile of its own the function answers the median."""
    _compare(impl, block, "quantile")


@pytest.mark.parametrize("func", ["quantile", "percentile"])
def test_nan_poisons_group(impl, block, func):
    """A nan in a group makes the whole group answer with a nan, like the median does."""
    kwargs = {"q": 0.5} if func == "quantile" else {"q": 50.0}
    got = impl.aggregate(block.group_idx, block.a_nans, func=func, size=block.size, **kwargs)
    want = aggregate_ref(block.group_idx, block.a_nans, func=func, size=block.size, **kwargs)
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def test_nan_variant_skips_nans(impl, block):
    """The nan variant leaves the nans out and answers for the values that are left."""
    got = impl.aggregate(block.group_idx, block.a_nans, func="nanquantile", q=0.5, size=block.size)
    want = aggregate_ref(block.group_idx, block.a_nans, func="nanquantile", q=0.5, size=block.size)
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def test_nan_percentile_skips_nans(impl, block):
    """The nan variant leaves the nans out and answers for the values that are left."""
    got = impl.aggregate(block.group_idx, block.a_nans, func="nanpercentile", q=25.0, size=block.size)
    want = aggregate_ref(block.group_idx, block.a_nans, func="nanpercentile", q=25.0, size=block.size)
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def test_q_out_of_range_is_refused(impl, block):
    """A quantile below 0 or above 1 is not a quantile."""
    with pytest.raises(ValueError, match="range"):
        impl.aggregate(block.group_idx, block.a, func="quantile", q=1.5, size=block.size)
    with pytest.raises(ValueError, match="range"):
        impl.aggregate(block.group_idx, block.a, func="percentile", q=-1.0, size=block.size)


def test_unknown_interpolation_method_is_refused(impl, block):
    """A method numpy does not know is not one this package knows either."""
    with pytest.raises(ValueError, match="interpolation"):
        impl.aggregate(block.group_idx, block.a, func="quantile", q=0.5, method="cubic", size=block.size)


def test_complex_group_keeps_complex_dtype(impl, block):
    """The complex groups are ordered lexicographically, like the median orders them.

    numpy's own quantile takes real values only, so the reference computes
    the quantile of a complex group the way numpy orders the complex values
    in its median.
    """
    got = impl.aggregate(block.group_idx, block.a_complex, func="quantile", q=0.5, size=block.size)
    want = aggregate_ref(block.group_idx, block.a_complex, func="quantile", q=0.5, size=block.size)
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def test_integer_values_answer_float(impl):
    """The quantile of integers is a float, as it is in numpy."""
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([1, 2, 3, 4, 5], dtype=np.int8)
    got = np.asarray(impl.aggregate(group_idx, a, func="quantile", q=0.5, size=2))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, [2.0, 4.5])


@pytest.mark.parametrize(
    "values, expected",
    [
        (np.array([100, 102, 104, 110, 100, 104], dtype=np.int8), [102, 110, 102]),
        (np.array([240, 242, 244, 250, 240, 244], dtype=np.uint8), [242, 250, 242]),
        (np.array([False, True, True, True, True, True]), [1, 1, 1]),
    ],
)
def test_midpoint_integral_groups(impl, values, expected):
    """Odd, singleton and even groups must all average without wrapping."""
    group_idx = np.array([0, 0, 0, 1, 2, 2])
    got = impl.aggregate(group_idx, values, func="quantile", q=0.5, method="midpoint")
    np.testing.assert_array_equal(got, expected)


def test_linear_interpolation_across_int8_range(impl):
    """The gap between neighbours can be wider than the input dtype."""
    group_idx = np.array([0, 0])
    values = np.array([-100, 100], dtype=np.int8)
    got = impl.aggregate(group_idx, values, func="percentile", q=25, method="linear")
    np.testing.assert_array_equal(got, [-50.0])


@pytest.mark.parametrize("method", ["linear", "midpoint"])
def test_halfway_across_int64_range(impl, method):
    """Converting the endpoints to float before adding would lose half a unit."""
    limits = np.iinfo(np.int64)
    values = np.array([limits.min, limits.max], dtype=np.int64)
    got = impl.aggregate(np.array([0, 0]), values, func="quantile", q=0.5, method=method)
    np.testing.assert_array_equal(got, [-0.5])


_FLOAT_MAX = np.finfo(np.float64).max


@pytest.mark.parametrize(
    "values, q, method, expected",
    [
        ([_FLOAT_MAX, _FLOAT_MAX], 0.5, "midpoint", _FLOAT_MAX),
        ([_FLOAT_MAX / 2, _FLOAT_MAX], 0.5, "midpoint", 0.75 * _FLOAT_MAX),
        ([-_FLOAT_MAX, _FLOAT_MAX], 0.5, "linear", 0.0),
        ([-_FLOAT_MAX, _FLOAT_MAX], 0.25, "linear", -_FLOAT_MAX / 2),
        ([-_FLOAT_MAX, _FLOAT_MAX], 0.5, "midpoint", 0.0),
    ],
)
def test_interpolation_of_floats_at_end_of_range(impl, values, q, method, expected):
    """Two floats whose sum or difference leaves the range of a float still
    interpolate to the value between them - up to the rounding of the
    weighted sum."""
    got = impl.aggregate(np.array([0, 0]), np.array(values), func="quantile", q=q, method=method)
    np.testing.assert_allclose(got, [expected], rtol=1e-15)


@pytest.mark.parametrize(
    "values, expected",
    [([1.0, np.inf], np.inf), ([-np.inf, 1.0], -np.inf), ([np.inf, np.inf], np.inf), ([-np.inf, np.inf], np.nan)],
)
def test_interpolation_towards_infinity(impl, values, expected):
    """Between a number and an infinity lies the infinity, as the median of the
    two answers it; between the two infinities nothing."""
    for method in ("linear", "midpoint"):
        got = impl.aggregate(np.array([0, 0]), np.array(values), func="quantile", q=0.5, method=method)
        np.testing.assert_array_equal(got, [expected])


def test_float32_at_end_of_range(impl):
    """The ends of float32 interpolate without overflowing as well.  The
    backends interpolate float32 in float32 (numpy) or float64 (numba, pure
    python), which may differ by a float32 rounding."""
    top = np.finfo(np.float32).max
    values = np.array([-top, top, top / 2, top], dtype=np.float32)
    got = impl.aggregate(np.array([0, 0, 1, 1]), values, func="quantile", q=0.25, method="linear")
    np.testing.assert_allclose(got, [-float(top) / 2, 0.625 * float(top)], rtol=1e-6)


@pytest.mark.parametrize(
    "values, q, method",
    [
        ([2**53, 2**53 + 3], 0.3, "linear"),
        ([2**53, 2**53 + 3], 0.7, "linear"),
        ([3, 2**54 + 1], 0.5, "midpoint"),
        ([3, 2**54 + 1], 0.5, "linear"),
        ([-(2**62) - 7, 2**62 + 5], 0.1, "linear"),
    ],
)
def test_wide_integers_round_alike_in_every_backend(values, q, method):
    """Integers beyond the float mantissa are interpolated from their exact
    difference and middle, rounded once - the same float in every backend."""
    group_idx = np.array([0, 0])
    for dtype in (np.int64, np.uint64) if min(values) >= 0 else (np.int64,):
        a = np.array(values, dtype=dtype)
        answers = [
            np.asarray(aggregate(group_idx, a, func="quantile", q=q, method=method), dtype=np.float64)
            for aggregate in (aggregate_np, aggregate_nb, aggregate_py)
        ]
        np.testing.assert_array_equal(answers[1], answers[0])
        np.testing.assert_array_equal(answers[2], answers[0])


@pytest.mark.parametrize("q", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_ticks_further_apart_than_int64_reaches(q):
    """Two durations of a nanosecond unit centuries apart: their difference
    leaves int64, and the quantile between them is the one of the numpy
    backend in the numba one as well."""
    a = np.array([-6 * 10**18, 6 * 10**18, -5, 7], dtype="timedelta64[ns]")
    group_idx = np.array([0, 0, 1, 1])
    for method in ("linear", "midpoint"):
        want = aggregate_np(group_idx, a, func="quantile", q=q, method=method)
        got = aggregate_nb(group_idx, a, func="quantile", q=q, method=method)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("q", [0.25, 0.75])
def test_linear_interpolation_across_int64_range(impl, q):
    """The difference of the ends of int64 leaves int64 - a quarter of the way is still found."""
    limits = np.iinfo(np.int64)
    values = np.array([limits.min, limits.max], dtype=np.int64)
    got = impl.aggregate(np.array([0, 0]), values, func="quantile", q=q, method="linear")
    np.testing.assert_allclose(got, [(q - 0.5) * 2.0**64], rtol=1e-15)


def test_midpoint_of_int16_and_uint64(impl):
    """The middle of a narrow pair and of the widest unsigned one does not wrap."""
    group_idx = np.array([0, 0, 1, 1])
    got = impl.aggregate(group_idx, np.array([30000, 32000, 1, 3], dtype=np.int16), func="quantile", method="midpoint")
    np.testing.assert_array_equal(got, [31000.0, 2.0])
    big = np.iinfo(np.uint64).max
    got = impl.aggregate(
        np.array([0, 0]), np.array([big - 3, big], dtype=np.uint64), func="quantile", method="midpoint"
    )
    np.testing.assert_array_equal(got, [float(big)])
