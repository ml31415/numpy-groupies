"""The collecting function ``array`` (aliases ``list``, ``split``, ``splice``): a sequence
per group, in an object array or, from pure python, a list of lists.
"""

import re

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_same_result
from numpy_groupies.validation import NEGATIVE_INDICES, SCALAR_INPUT_REFUSED, TOO_LARGE_FOR_SIZE


@pytest.mark.parametrize("func", ["array", list])
@pytest.mark.parametrize("order", ["normal", "reverse"])
def test_values_of_group_keep_order_of_input(impl, func, order):
    """The values of a group are handed out in the order of the input, whatever the backend groups them by."""
    group_idx = np.repeat(np.arange(5), 4)
    a = np.arange(group_idx.size)
    if order == "reverse":
        a = a[::-1]

    actual = impl.aggregate(group_idx, a, func=func)
    np.testing.assert_array_equal(np.array(actual[0]), a[:4])


def test_gives_values_of_every_group(impl):
    group_idx = np.array([3, 1, 3, 0, 1, 3])
    a = np.arange(6.0)
    actual = impl.aggregate(group_idx, a, func="array")
    # the values of a group keep the order they appear in
    np.testing.assert_array_equal(actual[3], [0.0, 2.0, 5.0])
    np.testing.assert_array_equal(actual[1], [1.0, 4.0])
    # a group without values holds an empty sequence
    assert len(actual[2]) == 0


@pytest.mark.parametrize("func", ["array", list, "split", "splice", np.array, np.asarray])
def test_aliases(impl, func):
    group_idx = np.array([0, 1, 1])
    a = np.arange(3.0)
    actual = impl.aggregate(group_idx, a, func=func)
    np.testing.assert_array_equal(actual[1], [1.0, 2.0])


@pytest.mark.parametrize("fill_value", [None, -1, np.nan, []], ids=["none", "int", "nan", "empty"])
def test_fill_value(impl, fill_value):
    # a group without values takes the fill value; an empty sequence leaves
    # the empty sequence of the group alone
    group_idx = np.array([0, 2, 2])
    a = np.arange(3.0)
    actual = impl.aggregate(group_idx, a, func="array", fill_value=fill_value)
    if fill_value is None:
        # the fill value is a value of its own, not a request for a default
        assert actual[1] is None
    else:
        np.testing.assert_equal(actual[1], fill_value)


@pytest.mark.parametrize("dtype", [np.float16, np.longdouble])
def test_keeps_dtype(impl, dtype):
    # the values are handed out as they are - the float16 of the input is not
    # widened to float32 the way the kernels widen it, and the float128 no
    # compiled driver can place is copied around by the numpy implementation
    group_idx = np.array([0, 0, 1])
    a = np.array([1.5, 2.5, 3.5], dtype=dtype)
    actual = impl.aggregate(group_idx, a, func="array")
    np.testing.assert_array_equal(actual[0], [1.5, 2.5])
    assert np.asarray(actual[0]).dtype == dtype


@pytest.mark.parametrize(
    ("values", "dtype", "container"),
    [
        ("a_nans", np.float64, "ndarray"),
        ("a_complex", np.complex128, "ndarray"),
        ("a_nans", np.float16, "ndarray"),
        # (a Series has no ``view`` for the bits of its float16)
        ("a_nans", np.float16, "series"),
    ],
    ids=["nan", "complex", "float16", "float16-series"],
)
def test_keeps_values_of_block(impl, block, values, dtype, container):
    """The values of a group are handed out as they are, nan parts of complex values and all."""
    data = getattr(block, values).astype(dtype)
    if container == "series":
        data = pytest.importorskip("pandas").Series(data)
    actual = impl.aggregate(block.group_idx, data, func="array", size=block.size)
    desired = aggregate_ref(block.group_idx, data, func="array", size=block.size)
    assert_same_result(actual, desired, "array")


@pytest.mark.parametrize(
    ("group_idx", "a", "size", "message"),
    [
        # a scalar stands for one value, which the collecting function cannot take
        ([0, 1, 1], 1.0, None, re.escape(SCALAR_INPUT_REFUSED)),
        ([-1, 0, 0], np.arange(3.0), None, NEGATIVE_INDICES),
        ([0, 1, 1], np.arange(3.0), 1, re.escape(TOO_LARGE_FOR_SIZE.format(size=1))),
    ],
    ids=["scalar", "negative label", "label beyond size"],
)
def test_collecting_refuses(impl, group_idx, a, size, message):
    with pytest.raises(ValueError, match=message):
        impl.aggregate(np.array(group_idx), a, func="array", size=size)
