"""The skewness and the kurtosis of every group, with the size correction pandas applies,
against the group loop.
"""

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_matches_the_group_loop_values, assert_refuses_alike

# no implementation warns about the nan of a group's arithmetic
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


_MOMENTS = ["skew", "kurt", "nanskew", "nankurt"]


@pytest.mark.parametrize("values", ["a", "a_nans"])
@pytest.mark.parametrize("func", _MOMENTS)
def test_every_group(impl, block, func, values):
    """Every group answers with the moment of the values it holds; the plain
    moments are poisoned by a nan, the nan variants skip it."""
    assert_matches_the_group_loop_values(impl, block.group_idx, getattr(block, values), func, block.size)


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
]


@pytest.mark.parametrize(("func", "group_idx", "a", "size"), _GROUP_CASES)
def test_moments_of_group_match_reference(impl, func, group_idx, a, size):
    assert_matches_the_group_loop_values(impl, np.array(group_idx), a, func, size)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.complex128, [1 + 1j, 2 + 2j, 3 + 4j, 4 + 8j]),
        (np.complex64, [1 + 1j, 2 + 2j, 3 + 4j, 4 + 8j]),
        (np.complex128, []),
    ],
    ids=["complex128", "complex64", "no value"],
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
