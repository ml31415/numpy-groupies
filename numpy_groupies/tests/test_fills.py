"""The memo of the resolutions of a fill (``fills.memoize_by_fill``): a call is answered with its own fill.

A fill equal to an earlier one of other types (``1``, ``1.0`` and ``True``; ``(1, 2)`` and ``(1.0, 2)``) is no
hit of the memo, and a fill that does not hash is resolved without it.  The checks the memo holds are asked in
``test_validation``.
"""

import numpy as np
import pytest

from numpy_groupies import npg_purepy
from numpy_groupies.fills import memoize_by_fill
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import not_purepy


@memoize_by_fill
def resolve_fill_as_given(func_name, fill_value, /):
    """A resolution that hands the fill back as it is, so that what the memo answers shows."""
    return fill_value


def compose_types(value):
    """The type of a fill, of each item of a sequence."""
    return [type(item) for item in value] if isinstance(value, (tuple, list)) else type(value)


# fills that are equal and of other types, asked one after the other
@pytest.mark.parametrize(
    "fills",
    [
        [1, 1.0, True, np.int64(1)],
        [(1, 2), (1.0, 2), (True, 2), (np.int64(1), 2)],
        # a fill that does not hash: a list, a date of a unit with a count beyond the hash of numpy
        [[1, 2], [1.0, 2]],
        [np.datetime64(2**62, "2s"), np.datetime64(2**62, "2s")],
    ],
    ids=["numbers", "tuples", "lists", "date without a hash"],
)
def test_memoize_by_fill_answers_the_fill_of_the_call(fills):
    for fill_value in fills:
        actual = resolve_fill_as_given("sum", fill_value)
        assert actual == fill_value
        assert compose_types(actual) == compose_types(fill_value)


def test_tuple_fill_of_array_in_pure_python_is_the_fill_of_the_call():
    """An absent group of the collection holds the tuple fill of the call, not an equal one of an earlier call."""
    group_idx, a = [0, 0, 2], [1.0, 2.0, 3.0]
    for fill_value in [(1, 2), (1.0, 2), (True, 2)]:
        actual = npg_purepy.aggregate(group_idx, a, func="array", fill_value=fill_value)[1]
        desired = aggregate_ref(group_idx, a, func="array", fill_value=fill_value)[1]
        assert actual == desired
        assert compose_types(actual) == compose_types(desired)


@not_purepy("the pure python backend knows no datetime64 values")
@pytest.mark.parametrize("func", ["max", "first"])
def test_date_fill_without_a_hash_matches_reference(impl, func):
    """A date fill of a unit with a count whose hash overflows, with the dtype asked for, which a memo keys."""
    group_idx = np.array([0, 0, 2])
    a = np.array([1, 3, 5], dtype="M8[2s]")
    kwargs = {"func": func, "dtype": "M8[2s]", "fill_value": np.datetime64(2**62, "2s")}
    actual = impl.aggregate(group_idx, a, **kwargs)
    desired = aggregate_ref(group_idx, a, **kwargs)
    assert actual.dtype == desired.dtype
    # (by the ticks: numpy prints no date of that tick)
    np.testing.assert_array_equal(actual.view(np.int64), desired.view(np.int64))
