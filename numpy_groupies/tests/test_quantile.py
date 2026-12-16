"""The quantile and the percentile of every group.

The quantile is an order statistic like the median: it names a position
between the values of a group, and the two values it falls between are
interpolated the way numpy interpolates them.  The tests compare against
``np.quantile`` over the values of every group, which the reference module
computes one group at a time.
"""

import re

import numpy as np
import pytest

from numpy_groupies.functions import QUANTILE_METHODS
from numpy_groupies.tests.helpers import FLOAT_MAX, INT64, assert_matches_the_group_loop_values
from numpy_groupies.validation import PERCENTILE_OUT_OF_RANGE, QUANTILE_METHOD_UNKNOWN, QUANTILE_OUT_OF_RANGE

_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
_METHODS = ("linear", "lower", "higher", "midpoint", "nearest")


@pytest.mark.parametrize("q", _QUANTILES)
@pytest.mark.parametrize("method", _METHODS)
def test_answers_like_numpy(impl, block, q, method):
    """Every group answers with the quantile of its values, interpolated as numpy does."""
    assert_matches_the_group_loop_values(
        impl, block.group_idx, block.a, "quantile", block.size, rtol=1e-12, q=q, method=method
    )


@pytest.mark.parametrize("q", _QUANTILES)
def test_percentile_answers_like_numpy(impl, block, q):
    """The percentile is the quantile in percent."""
    assert_matches_the_group_loop_values(impl, block.group_idx, block.a, "percentile", block.size, rtol=1e-12, q=q)


def test_without_q_asked_for_is_median(impl, block):
    """Without a quantile of its own the function answers the median."""
    assert_matches_the_group_loop_values(impl, block.group_idx, block.a, "quantile", block.size, rtol=1e-12)


@pytest.mark.parametrize(
    ("func", "values", "kwargs"),
    [
        # a nan in a group makes the whole group answer with a nan, like the
        # median does
        ("quantile", "a_nans", {"q": 0.5}),
        ("percentile", "a_nans", {"q": 50.0}),
        # the nan variants leave the nans out and answer for the values that
        # are left
        ("nanquantile", "a_nans", {"q": 0.5}),
        ("nanpercentile", "a_nans", {"q": 25.0}),
        # the complex groups are ordered lexicographically, like the median
        # orders them, and keep their complex dtype
        ("quantile", "a_complex", {"q": 0.5}),
    ],
)
def test_values_of_block_answer_as_reference(impl, block, func, values, kwargs):
    a = getattr(block, values)
    assert_matches_the_group_loop_values(impl, block.group_idx, a, func, block.size, rtol=1e-12, **kwargs)


@pytest.mark.parametrize(
    ("func", "kwargs", "message"),
    [
        ("quantile", {"q": 1.5}, QUANTILE_OUT_OF_RANGE),
        ("percentile", {"q": -1.0}, PERCENTILE_OUT_OF_RANGE),
        (
            "quantile",
            {"q": 0.5, "method": "cubic"},
            QUANTILE_METHOD_UNKNOWN.format(method="cubic", known=sorted(QUANTILE_METHODS)),
        ),
    ],
    ids=["quantile beyond 1", "percentile below 0", "unknown method"],
)
def test_argument_out_of_its_range_is_refused(impl, block, func, kwargs, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        impl.aggregate(block.group_idx, block.a, func=func, size=block.size, **kwargs)


@pytest.mark.parametrize("method", ["linear", "midpoint"])
@pytest.mark.parametrize(
    "a, desired",
    [
        (np.array([1, 2, 3, 4, 5], dtype=np.int8), [2.0, 4.5]),
        (np.array([100, 102, 104, 110, 114], dtype=np.int8), [102.0, 112.0]),
        (np.array([240, 242, 244, 250, 254], dtype=np.uint8), [242.0, 252.0]),
    ],
    ids=["int8", "int8 beyond its sum", "uint8 beyond its sum"],
)
def test_integer_values_answer_float(impl, a, desired, method):
    """The quantile of integers is a float, as it is in numpy - the value
    itself at an exact rank, the middle of the two otherwise, neither of
    them doubled or summed in the dtype of the values."""
    group_idx = np.array([0, 0, 0, 1, 1])
    actual = np.asarray(impl.aggregate(group_idx, a, func="quantile", q=0.5, method=method, size=2))
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, desired)


_FLOAT32_MAX = float(np.finfo(np.float32).max)


@pytest.mark.parametrize(
    "a, q, desired, rtol",
    [
        # the difference of the two in their own dtype wraps, np.quantile -114
        (np.array([-100, 100], dtype=np.int8), 0.25, -50.0, 0),
        (np.array([INT64.min, INT64.max]), 0.25, -(2.0**62), 0),
        (np.array([INT64.min, INT64.max]), 0.75, 2.0**62, 1e-15),
        # beyond the mantissa: the exact difference, rounded once
        (np.array([2**53, 2**53 + 3]), 0.3, 2.0**53, 0),
        # (shrunk from the upper value, which is a float of 2**53 + 4 itself, as in np.quantile)
        (np.array([2**53, 2**53 + 3], dtype=np.uint64), 0.7, 2.0**53 + 4, 0),
        # the difference leaves the range of a float, the weighted sum does not
        (np.array([-FLOAT_MAX, FLOAT_MAX]), 0.25, -FLOAT_MAX / 2, 1e-15),
        (np.array([-_FLOAT32_MAX, _FLOAT32_MAX], dtype=np.float32), 0.25, -_FLOAT32_MAX / 2, 1e-6),
    ],
    ids=["int8", "int64 quarter", "int64 three quarters", "int64 wide", "uint64 wide", "float64", "float32"],
)
def test_interpolation_at_end_of_range(impl, a, q, desired, rtol):
    """A fraction of the way between two values whose sum or difference leaves
    the range of their dtype - every backend answers the same float.  float32
    is interpolated in float32 by numpy and in float64 by the other two."""
    actual = impl.aggregate(np.zeros(len(a), dtype=int), a, func="quantile", q=q, method="linear")
    np.testing.assert_allclose(actual, [desired], rtol=rtol, atol=0)
