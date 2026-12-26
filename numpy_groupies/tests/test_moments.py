"""The skewness and the kurtosis of every group, with the size correction pandas applies,
against the group loop.
"""

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_matches_the_group_loop,
    assert_refuses_alike,
    fail_on_runtime_warning,
)

pytestmark = fail_on_runtime_warning


_MOMENTS = ["skew", "kurt", "nanskew", "nankurt"]


@pytest.mark.parametrize("values", ["a", "a_nans"])
@pytest.mark.parametrize("func", _MOMENTS)
def test_every_group(impl, block, func, values):
    """Every group answers with the moment of the values it holds; the plain
    moments are poisoned by a nan, the nan variants skip it."""
    assert_matches_the_group_loop(impl, block.group_idx, getattr(block, values), func, block.size)


_INT64 = np.iinfo(np.int64)
_UINT64 = np.iinfo(np.uint64)
# the moments of integers and flags are those of their exact deviations from the mean of the group, whatever the
# size of the integers: values float64 does not tell apart, the ends of int64 and of uint64 in one group, timestamps
# in nanoseconds, and flags (a plain and a nan form each: of integers they are one computation)
_INTEGERS_OF_EVERY_SIZE = [
    *(
        (func, [0] * 10 + [1] * 4, 2**62 + np.array([0, 0, 0, 0, 0, 0, 2, 2, 3, 3, 0, 4, 4, 4]), None)
        for func in ("skew", "nankurt")
    ),
    *(
        (
            func,
            [0] * 4 + [1] * 4,
            np.array([_INT64.min, -1, 0, _INT64.max, _INT64.min, _INT64.min, _INT64.max, 5]),
            None,
        )
        for func in ("skew", "nankurt")
    ),
    *(
        (
            func,
            [0] * 4 + [1] * 4,
            np.array([0, 1, _UINT64.max, 2**63, _UINT64.max, 0, _UINT64.max - 7, 2**63 - 1], dtype=np.uint64),
            None,
        )
        for func in ("skew", "nankurt")
    ),
    ("skew", [0] * 5, 1_700_000_000_123_456_789 + np.array([0, 17, 4_000, 1_000_000_000, 123]), None),
    ("kurt", [0] * 5, 1_700_000_000_123_456_789 + np.array([0, 17, 4_000, 1_000_000_000, 123]), None),
    ("skew", [0] * 3 + [1] * 4, np.array([True, False, False, True, True, False, True]), None),
    ("nankurt", [0] * 3 + [1] * 4, np.array([True, False, False, True, True, False, True]), None),
]
# the smallest groups of integers beyond 2**53 have no moment, a group of equal ones the moment 0
_FEW_OR_EQUAL_INTEGERS = [
    *(
        (func, [0, 1, 1, 2, 2, 2, 3, 3, 3, 3], 2**62 + np.array([5, 1, 2, 1, 2, 4, 3, 3, 3, 3]), None)
        for func in ("skew", "kurt")
    ),
    ("nanskew", [0] * 6, np.full(6, _INT64.max), None),
    ("kurt", [0] * 5, np.full(5, _UINT64.max, dtype=np.uint64), None),
]
# (func, group_idx, values, size)
_GROUP_CASES = [
    *((func, [0] * 4 + [1] * 8, np.array([1, 2, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80]), None) for func in _MOMENTS),
    # the deviations are carried in float64, not in the dtype of the values: a
    # 0 against an origin of 100 would be a -156 in int8
    *(
        (func, [0] * 4 + [1] * 4, np.array([100, -100, 0, 50, -128, 127, -1, 0], dtype=np.int8), None)
        for func in _MOMENTS
    ),
    # two values have no skewness, three no kurtosis
    ("skew", [0, 0, 1, 1, 1], np.array([1.0, 2.0, 1.0, 2.0, 5.0]), None),
    ("kurt", [0, 0, 0, 1, 1, 1, 1], np.array([1.0, 2.0, 5.0, 1.0, 2.0, 3.0, 9.0]), None),
    # a group whose values are all the same has no spread - and no moment,
    # also of values whose sum is inexact
    ("skew", [0] * 4 + [1] * 4, np.array([2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 3.0, 4.0]), None),
    ("kurt", [0] * 4 + [1] * 4, np.array([2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 3.0, 4.0]), None),
    ("skew", [0, 0, 0], np.array([0.1, 0.1, 0.1]), None),
    ("kurt", [0] * 6, np.array([1.1] * 6), None),
    # a group without values takes the fill value
    ("skew", [0, 0, 0, 2, 2, 2], np.array([1.0, 2.0, 5.0, 1.0, 2.0, 9.0]), 4),
    # powers beyond the floats, and below them: the nan of the arithmetic, no error and no warning
    ("skew", [0] * 4, np.array([1e120, -1e120, 0.0, 3e120]), None),
    ("kurt", [0] * 4, np.array([1e120, -1e120, 0.0, 3e120]), None),
    ("nanskew", [0] * 4, np.array([1e120, -1e120, 0.0, 3e120]), None),
    ("skew", [0] * 4, np.array([1e-110, -1e-110, 0.0, 3e-110]), None),
    ("kurt", [0] * 4, np.array([1e-100, -1e-100, 0.0, 3e-100]), None),
    *_INTEGERS_OF_EVERY_SIZE,
    *_FEW_OR_EQUAL_INTEGERS,
]


@pytest.mark.parametrize(("func", "group_idx", "a", "size"), _GROUP_CASES)
def test_moments_of_group_match_reference(impl, func, group_idx, a, size):
    assert_matches_the_group_loop(impl, np.array(group_idx), a, func, size)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        pytest.param(np.complex128, [1 + 1j, 2 + 2j, 3 + 4j, 4 + 8j], id="complex128"),
        pytest.param(np.complex64, [1 + 1j, 2 + 2j, 3 + 4j, 4 + 8j], id="complex64"),
        pytest.param(np.complex128, [], id="no value"),
    ],
)
@pytest.mark.parametrize("func", _MOMENTS)
def test_complex_values_are_refused(impl, func, dtype, values):
    """The moments of a complex value are not defined - the backends say so
    as the reference does, by the dtype of the values: of the narrow complex
    as well, which is no python complex, and of no value at all."""
    a = np.array(values, dtype=dtype)
    group_idx = np.zeros(len(a), dtype=int)
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, a, func=func, size=1),
        lambda: aggregate_ref(group_idx, a, func=func, size=1),
    )


# the sample is big enough for the parallel path of the numba backend
@pytest.mark.mt
def test_kurtosis_is_excess_of_normal_distribution(impl, rng):
    """The kurtosis of a normal distribution is zero - the excess over three."""
    # the excess kurtosis of a normal sample is zero up to its own error,
    # which is sqrt(24/n) - a hundred thousand values put the tolerance of
    # the test six standard errors away, so the sample of the seed cannot
    # fail it
    group_idx = np.zeros(100_000, dtype=int)
    a = rng.normal(size=100_000)
    actual = impl.aggregate(group_idx, a, func="kurt")
    assert abs(actual[0]) < 0.1
