"""The rules of the topk: the k largest (or smallest) values of every group, a matrix with
a row per group; the sweep measures the backends against the group loop.
"""

import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import deselect_when, is_purepy, not_purepy, numba_only
from numpy_groupies.validation import TOPK_K_NEGATIVE, TOPK_K_NOT_WHOLE, TOPK_NEEDS_FLAT_GROUP_IDX


def _rows(ret):
    """The answer as a matrix - the pure python backend hands out a list of
    lists, which is a matrix of its own."""
    if isinstance(ret, list) and ret and isinstance(ret[0], list):
        return np.array([np.asarray(row) for row in ret])
    return np.asarray(ret)


def test_returns_largest_values_of_every_group(impl):
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=2))
    assert actual.shape == (3, 2)
    np.testing.assert_array_equal(actual[0], [9.0, 5.0])
    np.testing.assert_array_equal(actual[1], [7.0, 3.0])
    np.testing.assert_array_equal(actual[2], [4.0, np.nan])


def test_returns_smallest_values_on_request(impl):
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=2, largest=False))
    np.testing.assert_array_equal(actual[0], [5.0, 9.0])
    np.testing.assert_array_equal(actual[1], [1.0, 3.0])
    np.testing.assert_array_equal(actual[2], [4.0, np.nan])


def test_group_with_too_few_values_fills_rest(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array([5.0, 9.0, 4.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=3))
    np.testing.assert_array_equal(actual[0], [9.0, 5.0, np.nan])
    np.testing.assert_array_equal(actual[1], [4.0, np.nan, np.nan])


def test_group_without_values_is_filled(impl):
    group_idx = np.array([0, 0])
    a = np.array([5.0, 9.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=2, size=3))
    np.testing.assert_array_equal(actual[0], [9.0, 5.0])
    np.testing.assert_array_equal(actual[1], [np.nan, np.nan])
    np.testing.assert_array_equal(actual[2], [np.nan, np.nan])


def test_missing_values_are_in_no_selection(impl):
    """A nan is neither the largest nor the smallest value of a group.

    The sort of a group puts the missing values last, so they are in no
    selection - and a group that holds nothing but them has no value to
    name at all.
    """
    group_idx = np.array([0, 0, 0, 1, 1])
    a = np.array([5.0, np.nan, 9.0, np.nan, np.nan])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=3))
    np.testing.assert_array_equal(actual[0], [9.0, 5.0, np.nan])
    np.testing.assert_array_equal(actual[1], [np.nan, np.nan, np.nan])


def test_k_of_zero_returns_no_value(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array([5.0, 9.0, 4.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=0))
    assert actual.shape == (2, 0)


def test_negative_k_is_refused(impl):
    """No group answers a negative number of values, in the same words."""
    group_idx = np.array([0, 0, 1])
    a = np.array([5.0, 9.0, 4.0])
    with pytest.raises(ValueError, match=re.escape(TOPK_K_NEGATIVE.format(k=-1))):
        impl.aggregate(group_idx, a, func="topk", k=-1)
    with pytest.raises(ValueError, match=re.escape(TOPK_K_NEGATIVE.format(k=-1))):
        aggregate_ref(group_idx, a, func="topk", k=-1)


def test_keeps_dtype_of_values(impl):
    group_idx = np.array([0, 0, 1])
    a = np.array([5, 9, 4], dtype=np.int32)
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=1))
    np.testing.assert_array_equal(actual, [[9], [4]])


def test_integer_input_fills_with_zero(impl):
    """An integer output holds no nan, so the places a group has none are
    filled with the zero the package fills an integer result with."""
    group_idx = np.array([0, 0, 1])
    a = np.array([5, 9, 4], dtype=np.int32)
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=3))
    np.testing.assert_array_equal(actual[0], [9, 5, 0])
    np.testing.assert_array_equal(actual[1], [4, 0, 0])


@not_purepy("the pure python backend knows no datetime64 or timedelta64 values")
def test_orders_temporal_values(impl):
    """The temporal values are ordered like any other value, and their NaT is
    in no selection."""
    group_idx = np.array([0, 0, 0, 1])
    a = np.array(["2011-01-03", "NaT", "2011-01-01", "2011-01-05"], dtype="datetime64[s]")
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=2))
    np.testing.assert_array_equal(actual[0], np.array(["2011-01-03", "2011-01-01"], dtype="datetime64[s]"))
    np.testing.assert_array_equal(actual[1], np.array(["2011-01-05", "NaT"], dtype="datetime64[s]"))


@not_purepy("pure python takes no axis")
def test_axis_of_multidimensional_value_is_refused(impl):
    """An axis of a value of more dimensions makes labels of more dimensions, which have
    no place in a matrix of groups: refused in the same words, before anything else.
    """
    a = np.arange(12.0).reshape(6, 2)
    with pytest.raises(ValueError, match=re.escape(TOPK_NEEDS_FLAT_GROUP_IDX)):
        impl.aggregate(np.array([0, 0, 1, 1, 1, 2]), a, func="topk", k=1, axis=0)
    with pytest.raises(ValueError, match=re.escape(TOPK_NEEDS_FLAT_GROUP_IDX)):
        impl.aggregate(np.array([0, 1]), a, func="topk", k=1, axis=-1)


@not_purepy("pure python takes no axis")
def test_axis_of_flat_value_changes_nothing(impl):
    """The labels of the only axis of a value are its plain labels.

    The axis of a one-dimensional value makes the group index neither deeper
    nor wider, so the topk answers the same rows it answers without it - the
    two spellings are the same call, in every backend and with the reference.
    """
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    plain = _rows(impl.aggregate(group_idx, a, func="topk", k=2))
    for axis in (0, -1):
        np.testing.assert_array_equal(_rows(impl.aggregate(group_idx, a, func="topk", k=2, axis=axis)), plain)
    np.testing.assert_array_equal(plain, _rows(aggregate_ref_along_axis(group_idx, a, func="topk", axis=0, k=2)))


def test_more_than_matrix_is_refused_by_reference():
    """The reference refuses labels of more dimensions, their sizes and an axis of a value
    of more dimensions in the words of the package.
    """
    group_idx = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    a = np.array([5.0, 9.0, 1.0, 7.0])
    with pytest.raises(ValueError, match=re.escape(TOPK_NEEDS_FLAT_GROUP_IDX)):
        aggregate_ref(group_idx, a, func="topk", size=(2, 2), k=2)
    with pytest.raises(ValueError, match=re.escape(TOPK_NEEDS_FLAT_GROUP_IDX)):
        aggregate_ref_along_axis(np.array([0, 1, 0]), np.zeros((3, 2)), func="topk", axis=0, k=2)


# the refusals of the topk are a rule of the call, and not of a backend: the
# same bad call says the same words in every one of them - and the reference
# refuses what the package refuses, with the words of the package
_BAD_GROUP_IDX = (
    pytest.param(np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {}, id="2d labels without a size"),
    pytest.param(
        np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {"size": (2, 2)}, id="2d labels with a size sequence"
    ),
    pytest.param(
        np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {"size": [2, 2]}, id="2d labels with a size list"
    ),
    pytest.param(np.array([0, 1, 0]), np.zeros((3, 4)), {"axis": 0}, id="an axis of a 2d value"),
    pytest.param(np.array([0, 1, 0, 0]), np.zeros((3, 4)), {"axis": -1}, id="the last axis of a 2d value"),
)


@deselect_when(
    lambda impl, kwargs: is_purepy(impl) and "axis" in kwargs, reason="the pure python implementation has no axis"
)
@pytest.mark.parametrize(("group_idx", "a", "kwargs"), _BAD_GROUP_IDX)
def test_flat_group_index_rule_is_same_in_every_backend(impl, group_idx, a, kwargs):
    """Labels of more dimensions are refused alike by every backend; pure python refuses the axis first."""
    with pytest.raises(ValueError, match=re.escape(TOPK_NEEDS_FLAT_GROUP_IDX)):
        impl.aggregate(group_idx, a, func="topk", k=1, **kwargs)


@pytest.mark.parametrize(
    "k",
    [1.5, True, "2", np.array([2]), [2]],
    ids=["fraction", "flag", "text", "array", "list"],
)
def test_k_naming_no_count_is_refused_in_same_words(impl, k):
    """``k`` is a whole number, refused alike in every backend."""
    with pytest.raises(TypeError, match=re.escape(TOPK_K_NOT_WHOLE.format(k=k))):
        impl.aggregate(np.array([0, 0, 1]), np.array([5.0, 9.0, 4.0]), func="topk", k=k)
    with pytest.raises(TypeError, match=re.escape(TOPK_K_NOT_WHOLE.format(k=k))):
        aggregate_ref(np.array([0, 0, 1]), np.array([5.0, 9.0, 4.0]), func="topk", k=k)


def test_package_and_implementation_agree(impl):
    """The topk of the package - the one of the best implementation - is the
    topk of every implementation."""
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    np.testing.assert_array_equal(npg.topk(group_idx, a, k=2), impl.topk(group_idx, a, k=2))


def test_function_is_the_same_as_call(impl):
    """The function of the implementation - the bare kernel of the numba one -
    and the call of the backend answer the same rows."""
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    np.testing.assert_array_equal(impl.topk(group_idx, a, k=2), impl.aggregate(group_idx, a, func="topk", k=2))


@not_purepy("the pure python backend knows no datetime64 or timedelta64 values")
def test_temporal_input_returns_its_ticks_as_a_view(impl):
    """The topk takes no dtype - the one of the ticks neither: the
    ticks of the temporal values are the int64 view of the answer."""
    group_idx = np.array([0, 0, 1])
    a = np.array(["2011-01-03", "2011-01-01", "2011-01-05"], dtype="datetime64[s]")
    with pytest.raises(TypeError):
        impl.aggregate(group_idx, a, func="topk", k=1, dtype=np.int64)
    ticks = impl.aggregate(group_idx, a, func="topk", k=1).view(np.int64)
    np.testing.assert_array_equal(ticks, np.array([[1294012800], [1294185600]]))


@numba_only("out= is an argument of the numba backend")
def test_out_argument_takes_matrix_of_caller(impl):
    """The out= of the numba backend takes the matrix of the topk."""
    group_idx = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
    out = np.empty((3, 2))
    actual = impl.aggregate(group_idx, a, func="topk", k=2, out=out)
    assert actual is out
    np.testing.assert_array_equal(out[0], [9.0, 5.0])
    np.testing.assert_array_equal(out[2], [4.0, np.nan])


@numba_only("numba has no float16 and runs it on float32")
def test_float16_runs_on_float32(impl):
    """Numba has no float16, so the values run on float32 and the answer is
    rounded back - like the other operations of the backend."""
    group_idx = np.array([0, 0, 1])
    a = np.array([5.0, 9.0, 4.0], dtype=np.float16)
    actual = impl.aggregate(group_idx, a, func="topk", k=1)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, np.array([[9.0], [4.0]], dtype=np.float16))


@pytest.mark.parametrize(
    ("largest", "k", "desired"),
    [
        (True, 3, [[7.0, 7.0, 7.0], [9.0, 5.0, 5.0]]),
        (False, 2, [[1.0, 7.0], [5.0, 5.0]]),
    ],
    ids=["largest", "smallest"],
)
def test_border_values_come_from_group(impl, largest, k, desired):
    """The k-th value of the group is the border of the selection.

    A group whose values are equal at the border has as many of them as the
    selection needs - the kernel fills the places the better values leave
    with the border itself, and it has to be a value the group holds.  The
    border of the selection of the smallest values is the k-th one of them.
    """
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1])
    a = np.array([7.0, 7.0, 7.0, 1.0, 5.0, 5.0, 9.0])
    actual = _rows(impl.aggregate(group_idx, a, func="topk", k=k, largest=largest))
    for group, row in enumerate(desired):
        np.testing.assert_array_equal(actual[group], row)


def test_group_index_of_more_than_one_dimension_is_refused(impl):
    """The answer of the topk is a matrix with a row per group - a group
    index of more than one dimension names its groups in more than one way,
    and has no place in it.

    The values are two-dimensional as well, so that the complaint is about
    the group index and not about the shape of the values.
    """
    group_idx = np.array([[0, 0], [1, 1]])
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        impl.aggregate(group_idx, a, func="topk", k=1)


@deselect_when(
    lambda impl, dtype: is_purepy(impl) and np.dtype(dtype).kind == "M",
    reason="the pure python backend refuses temporal values",
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.complex128, "M8[ns]"])
def test_long_rows_match_reference(impl, rng, largest, dtype):
    """Rows longer than the few values the insertion orders: the numba
    backend orders them with the sort of its blocks."""
    group_idx = rng.integers(0, 4, 400)
    if np.dtype(dtype).kind == "M":
        a = rng.integers(0, 50, 400).view("M8[ns]")
    else:
        a = rng.integers(0, 50, 400).astype(dtype)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.integers(0, 3, 400)
    if is_purepy(impl):
        group_idx, a = group_idx.tolist(), a.tolist()
    actual = impl.aggregate(group_idx, a, func="topk", k=40, largest=largest)
    desired = aggregate_ref(np.asarray(group_idx), np.asarray(a), func="topk", k=40, largest=largest)
    np.testing.assert_array_equal(np.asarray(actual), desired)
