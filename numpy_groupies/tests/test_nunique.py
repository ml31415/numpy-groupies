"""The number of distinct values of every group.

The distinct values are the ones that differ from their predecessor in the
ordered group: the values that are equal count once, a zero and a minus zero
among them, an integer and the float of the same number as well.  The nans
are one value among themselves - a nan in either part of a complex value is a
nan - and the plain function counts them, while its nan variant leaves them
out.

The tests compare against the group loop of :mod:`numpy_groupies.reference`, which counts
the distinct values one group at a time.
"""

import re

import numpy as np
import pytest

from numpy_groupies.tests.helpers import assert_matches_the_group_loop_values
from numpy_groupies.validation import FILL_NOT_COUNT


@pytest.mark.parametrize(
    ("func", "values"),
    [
        ("nunique", "a"),
        # the nans of a group count once among themselves, like pandas counts
        # them; the nan variant counts the values that are left
        ("nunique", "a_nans"),
        ("nannunique", "a_nans"),
        # a nan in either part of a complex value is a nan
        ("nunique", "a_complex"),
        ("nannunique", "a_complex"),
    ],
)
def test_distinct_values_of_every_group(impl, block, func, values):
    assert_matches_the_group_loop_values(impl, block.group_idx, getattr(block, values), func, block.size)


_NAN_GROUP_IDX = [0, 0, 0, 1, 2, 2]
_FLOAT_NANS = [np.nan, np.nan, np.nan, 1.0, np.nan, 1.0]
_COMPLEX_NANS = [np.nan + 0j, complex(1, np.nan), np.nan, 1 + 0j, complex(np.nan, 1), 1 + 0j]


@pytest.mark.parametrize(
    ("func", "group_idx", "a", "kwargs"),
    [
        # the values that are equal are one value, whatever their type is
        ("nunique", [0] * 6, [1.0, 1, 1.0, 0.0, -0.0, np.nan], {}),
        ("nunique", [0, 0, 0, 1, 1, 1], [1, 2, 2, True, False, True], {}),
        # a group of nothing but nans keeps the fill value in the nan variant,
        # as the group the labels never name does
        ("nunique", _NAN_GROUP_IDX, _FLOAT_NANS, {"size": 4, "fill_value": 7}),
        ("nannunique", _NAN_GROUP_IDX, _FLOAT_NANS, {"size": 4, "fill_value": 7}),
        ("nunique", _NAN_GROUP_IDX, _COMPLEX_NANS, {"size": 4, "fill_value": 7}),
        ("nannunique", _NAN_GROUP_IDX, _COMPLEX_NANS, {"size": 4, "fill_value": 7}),
        # a group without values takes the fill value
        ("nunique", [0, 0], [1.0, 2.0], {"size": 3}),
    ],
    ids=[
        "equal values",
        "integers and flags",
        "nans",
        "nans of nan variant",
        "complex nans",
        "complex nans of nan variant",
        "absent group",
    ],
)
def test_distinct_values_of_group_answer_as_reference(impl, func, group_idx, a, kwargs):
    assert_matches_the_group_loop_values(impl, np.array(group_idx), np.array(a), func, **kwargs)


def test_result_is_count(impl):
    """The number of the distinct values is a count, and so an integer."""
    group_idx = np.array([0, 0, 1])
    a = np.array([1.0, 1.0, 2.0])
    actual = impl.aggregate(group_idx, a, func="nunique")
    assert np.issubdtype(np.asarray(actual).dtype, np.integer)


def test_unconvertible_fill_value_is_refused(impl):
    """A count cannot hold a nan, and the fill value says so - a number that
    is no whole one (#344)."""
    group_idx = np.array([0, 0])
    a = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match=re.escape(FILL_NOT_COUNT.format(func="nunique", fill=np.nan))):
        impl.aggregate(group_idx, a, func="nunique", size=3, fill_value=np.nan)
