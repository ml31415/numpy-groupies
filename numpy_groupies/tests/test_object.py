"""The object columns: values of no dtype of their own.

An object column holds whatever it is given - the numbers of a mixed column,
the strings of a text column, the nan of a float column wrapped in objects.
The numpy backend orders them the way python orders them, the pure python one
does the same, and the numba one has no dtype for them and says so in its own
words.

The tests below pin the answers of the order statistics and the running
functions, the nan of a group, the fill of a group without values and the
refusal of the backend that cannot compile them.
"""

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import not_numba, numba_only
from numpy_groupies.validation import OBJECT_COLUMN_NOT_FOR_NUMBA

# the labels of the tests below: two groups with values, one without
GROUP_IDX = np.array([0, 0, 1])
SIZE = 3


def _object(values):
    return np.array(values, dtype=object)


def _assert_same(actual, desired):
    """Compare two answers of an object column: the nan of one of them is the
    nan of the other - the values of an object column are compared one by one,
    numpy's own comparison of two arrays knows no nan of an object dtype.
    """
    assert len(actual) == len(desired)
    for one, other in zip(actual, desired):
        if isinstance(one, float) and one != one:
            assert isinstance(other, float) and other != other
        else:
            assert one == other


# (the reference answers no object column of numbers or texts: it fills with
# the dtype of the values, so the answers are written down)
@not_numba
@pytest.mark.parametrize(
    ("func", "values", "desired"),
    [
        # the values are ordered the way python orders them, and the group
        # without values holds the nan an object column holds
        ("min", [3, 1, 2], [1, 2, np.nan]),
        ("max", [3, 1, 2], [3, 2, np.nan]),
        ("min", ["b", "a", "c"], ["a", "c", np.nan]),
        ("max", ["b", "a", "c"], ["b", "c", np.nan]),
        # a nan of a group wins over its other values, like numpy's min and
        # max; it is not compared with a text, which numpy's object loop would
        # raise for
        ("min", [1.0, np.nan, 3.0], [np.nan, 3.0, np.nan]),
        ("min", ["a", np.nan, "c"], [np.nan, "c", np.nan]),
        ("nanmin", [1.0, np.nan, 3.0], [1.0, 3.0, np.nan]),
        ("nanmax", [1.0, np.nan, 3.0], [1.0, 3.0, np.nan]),
        ("argmin", [3, 1, 2], [1, 2, -1]),
        ("argmax", [3, 1, 2], [0, 2, -1]),
        # a group holding a nan has no extreme to point at, the nan variants
        # point at the extreme of the other values
        ("argmin", [1.0, np.nan, 3.0], [-1, 2, -1]),
        ("nanargmin", [1.0, np.nan, 3.0], [0, 2, -1]),
    ],
)
def test_extremes_of_object_column(impl, func, values, desired):
    _assert_same(list(impl.aggregate(GROUP_IDX, _object(values), func=func, size=SIZE)), desired)


# a group that opens with a nan, one with a nan after its first value, and one
# of nothing but nans
_RUNNING_GROUP_IDX = np.array([0, 0, 1, 0, 1, 2, 1, 2])
_RUNNING_NUMBERS = [np.nan, 2.5, 4.0, 3.0, np.nan, np.nan, 1.5, np.nan]


@not_numba
@pytest.mark.parametrize("call", [{}, {"fill_value": -1}], ids=["default", "fill"])
@pytest.mark.parametrize("func", ["nancumsum", "nancumprod", "nancummax", "nancummin", "cummax", "cummin"])
def test_running_functions_of_object_column(impl, func, call):
    """The nan forms leave the nan of an object column out, the plain
    extremes carry it to the end of its group (#273); the rows of the nan
    extremes before the first value of a group hold the fill value."""
    a = _object(_RUNNING_NUMBERS)
    actual = impl.aggregate(_RUNNING_GROUP_IDX, a, func=func, **call)
    _assert_same(list(actual), list(aggregate_ref(_RUNNING_GROUP_IDX, a, func=func, **call)))


@not_numba
@pytest.mark.parametrize(
    ("func", "desired"),
    [
        ("cummax", ["b", "b", "c", np.nan, "d", np.nan]),
        ("cummin", ["b", "a", "c", np.nan, "c", np.nan]),
        ("nancummax", ["b", "b", "c", "b", "d", "e"]),
        ("nancummin", ["b", "a", "c", "a", "c", "a"]),
    ],
)
def test_running_extremes_of_text_column(impl, func, desired):
    # the nan is not compared with a text: numpy's object loop would raise
    # for it
    group_idx = np.array([0, 0, 1, 0, 1, 0])
    a = _object(["b", "a", "c", np.nan, "d", "e"])
    _assert_same(list(impl.aggregate(group_idx, a, func=func)), desired)


@not_numba
@pytest.mark.parametrize("func", ["cumsum", "nancumsum"])
def test_running_sum_of_text_column(impl, func):
    # the texts of a group are added the way python adds them, one after the
    # other, like numpy's cumsum of an object column
    group_idx = np.array([0, 1, 0, 0])
    a = _object(["a", "x", "b", "c"])
    _assert_same(list(impl.aggregate(group_idx, a, func=func)), ["a", "x", "ab", "abc"])


@numba_only
def test_numba_refuses_object_column(impl):
    a = _object([1, 2, 3])
    with pytest.raises(TypeError, match=OBJECT_COLUMN_NOT_FOR_NUMBA):
        impl.aggregate(GROUP_IDX, a, func="min", size=SIZE)


@numba_only
def test_numba_collects_object_column(impl):
    # the collecting function is the one call the numba backend hands to the
    # numpy implementation
    a = _object([1, 2, 3])
    actual = impl.aggregate(GROUP_IDX, a, func="array", size=SIZE)
    np.testing.assert_array_equal(actual[0], np.array([1, 2], dtype=object))


def test_bare_kernel_refuses_object_column():
    a = _object([1, 2, 3])
    with pytest.raises(TypeError, match=OBJECT_COLUMN_NOT_FOR_NUMBA):
        npg_numba.min(GROUP_IDX, a, SIZE)
