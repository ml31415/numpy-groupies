"""The collecting function ``array`` (aliases ``list``, ``split``, ``splice``): a sequence
per group, in an object array or, from pure python, a list of lists.
"""

import numpy as np
import pytest

from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_same_result, not_purepy


@pytest.mark.parametrize("func", ["array", list])
@pytest.mark.parametrize("reverse", [False, True], ids=["normal", "reverse"])
def test_values_of_group_keep_order_of_input(impl, func, reverse):
    """The values of a group are handed out in the order of the input, whatever the backend groups them by."""
    group_idx = np.repeat(np.arange(5), 4)
    a = np.arange(group_idx.size)
    if reverse:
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


@pytest.mark.parametrize("fill_value", [DEFAULT_FILL_VALUE, []], ids=["default", "empty"])
def test_fill_value(impl, fill_value):
    # a group without values holds the empty sequence: the default, also as its placeholder
    group_idx = np.array([0, 2, 2])
    a = np.arange(3.0)
    actual = impl.aggregate(group_idx, a, func="array", fill_value=fill_value)
    assert len(actual[1]) == 0


@pytest.mark.parametrize("fill_value", [None, -1, np.nan, [1.0]], ids=["none", "int", "nan", "sequence"])
def test_fill_value_refused(impl, fill_value):
    # the collection takes no fill, None neither
    with pytest.raises(TypeError):
        impl.aggregate(np.array([0, 2, 2]), np.arange(3.0), func="array", fill_value=fill_value)


@not_purepy("pure python hands out the python numbers of the values")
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


@pytest.mark.parametrize("values", ["a_nans", "a_complex"], ids=["nan", "complex"])
def test_keeps_values_of_block(impl, block, values):
    """The values of a group are handed out as they are, nan parts of complex values and all."""
    data = getattr(block, values)
    actual = impl.aggregate(block.group_idx, data, func="array", size=block.size)
    desired = aggregate_ref(block.group_idx, data, func="array", size=block.size)
    assert_same_result(actual, desired, "array")
