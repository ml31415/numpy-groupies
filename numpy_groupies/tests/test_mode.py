"""The rules of the mode: the most frequent value of every group, the smallest on a tie
(as ``scipy.stats.mode``); no nan variant, a missing value is never the mode.
"""

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_requested_dtype, deselect_when, is_purepy, numba_only

GROUP_IDX = np.array([0, 0, 1, 1, 1, 2])
VALUES = np.array([3.0, 1.0, 2.0, 2.0, 1.0, 5.0])

# the most frequent value of every group, and on a tie the smallest of the values that share the highest count,
# like ``scipy.stats.mode`` breaks a tie
_MOST_FREQUENT_VALUE = [
    pytest.param(GROUP_IDX, VALUES, {}, id="most frequent"),
    pytest.param(np.array([0, 0, 0, 0, 1, 1, 1]), np.array([7.0, -5.0, 7.0, -5.0, 4.0, 4.0, 9.0]), {}, id="tie"),
]

# a nan is never the most frequent value of a group: it does not count, and the mode of the values that are left
# is the answer; a group of nothing but nans has no mode, and neither has one the labels never name
_MISSING_VALUES_IN_NO_SELECTION = [
    pytest.param(np.array([0, 0, 0, 0, 1]), np.array([np.nan, 2.0, 2.0, np.nan, 3.0]), {}, id="missing values"),
    pytest.param(np.array([0, 0]), np.array([np.nan, 2.0]), {"size": 3}, id="no mode, default fill"),
    pytest.param(np.array([0, 0]), np.array([np.nan, 2.0]), {"size": 3, "fill_value": -1.0}, id="no mode, fill"),
]

# the result keeps the dtype of the values: an integer result, which holds no nan, is filled with the zero of the
# package; complex values are ordered the way numpy orders them, the real part first; float16, which numba has no
# type of, runs on float32 and is rounded back; dates are counted like any other value, and their NaT is in no
# selection
_DTYPE_OF_THE_VALUES = [
    pytest.param(np.array([0, 0, 1, 1]), np.array([3, 1, 2, 2], dtype=np.int32), {}, id="int32"),
    pytest.param(np.array([0, 0]), np.array([3, 1], dtype=np.int64), {"size": 3}, id="integers filled"),
    pytest.param(np.array([0, 0, 0, 1, 1, 1]), np.array([True, True, False, False, True, False]), {}, id="booleans"),
    pytest.param(np.array([0, 0, 0, 1]), np.array([1 + 9j, 3 + 1j, 1 + 2j, 2 + 2j]), {}, id="complex"),
    pytest.param(np.array([0, 0, 1]), np.array([5.0, 5.0, 4.0], dtype=np.float16), {}, id="float16"),
    pytest.param(
        np.array([0, 0, 0, 1]),
        np.array(["2011-01-01", "NaT", "2011-01-01", "2011-01-05"], dtype="datetime64[s]"),
        {},
        id="dates",
    ),
]

# the calls of the mode the reference answers: labels, values and keywords
_CALLS = [*_MOST_FREQUENT_VALUE, *_MISSING_VALUES_IN_NO_SELECTION, *_DTYPE_OF_THE_VALUES]


@deselect_when(
    lambda impl, a: is_purepy(impl) and a.dtype.kind == "M", reason="the pure python backend refuses temporal values"
)
@pytest.mark.parametrize(("group_idx", "a", "kwargs"), _CALLS)
def test_matches_the_reference(impl, group_idx, a, kwargs):
    """Every backend answers the mode of the group loop, in its dtype."""
    actual = impl.aggregate(group_idx, a, func="mode", **kwargs)
    desired = aggregate_ref(group_idx, a, func="mode", **kwargs)
    np.testing.assert_array_equal(actual, desired)
    assert_requested_dtype(impl, actual, desired.dtype)


@pytest.mark.parametrize(
    "values", [[-0.0, 0.0], [0.0, -0.0], [-0.0, 0.0, 0.0]], ids=["minus-first", "plus-first", "three"]
)
def test_sign_of_zero_is_sign_of_reference(impl, values):
    """A zero answered keeps the sign of the zero the group loop answers (``0.0 == -0.0`` to the comparison of the
    values)."""
    group_idx = np.zeros(len(values), dtype=int)
    a = np.array(values)
    actual = impl.aggregate(group_idx, a, func="mode")
    desired = aggregate_ref(group_idx, a, func="mode")
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(desired))


def test_package_and_implementation_agree(impl):
    """The mode of the package - the one of the best implementation - is the
    mode of every implementation."""
    np.testing.assert_array_equal(npg.mode(GROUP_IDX, VALUES), impl.mode(GROUP_IDX, VALUES))


def test_function_is_the_same_as_call(impl):
    """The function of the implementation - the bare kernel of the numba one -
    and the call of the backend answer the same values."""
    np.testing.assert_array_equal(impl.mode(GROUP_IDX, VALUES), impl.aggregate(GROUP_IDX, VALUES, func="mode"))


@numba_only("out= is an argument of the numba backend")
def test_out_argument_takes_mode_values(impl):
    """The out= of the numba backend takes the values of the mode."""
    out = np.empty(3)
    actual = impl.aggregate(GROUP_IDX, VALUES, func="mode", out=out)
    assert actual is out
    np.testing.assert_array_equal(out, aggregate_ref(GROUP_IDX, VALUES, func="mode"))
