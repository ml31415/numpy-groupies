"""The rules of the topk: the k largest (or smallest) values of every group, a matrix with
a row per group; the sweep measures the backends against the group loop.
"""

from functools import partial

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
    assert_refuses_alike,
    assert_requested_dtype,
    deselect_when,
    is_purepy,
    not_purepy,
    numba_only,
)


def _rows(ret):
    """The answer as a matrix - the pure python backend hands out a list of
    lists, which is a matrix of its own."""
    if isinstance(ret, list) and ret and isinstance(ret[0], list):
        return np.array([np.asarray(row) for row in ret])
    return np.asarray(ret)


GROUP_IDX = np.array([0, 0, 1, 1, 1, 2])
VALUES = np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0])
# two groups, the second of one value
FEW_GROUP_IDX = np.array([0, 0, 1])
FEW_VALUES = np.array([5.0, 9.0, 4.0])
# groups whose values are equal at the border of the selection
BORDER_GROUP_IDX = np.array([0, 0, 0, 0, 1, 1, 1])
BORDER_VALUES = np.array([7.0, 7.0, 7.0, 1.0, 5.0, 5.0, 9.0])
# labels of two dimensions
LABELS_2D = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])

# the k largest values of every group by default, and the k smallest on request
_LARGEST_AND_SMALLEST = [
    pytest.param(GROUP_IDX, VALUES, {"k": 2}, id="largest"),
    pytest.param(GROUP_IDX, VALUES, {"k": 2, "largest": False}, id="smallest"),
]

# the places a group has no value for are filled, of a group without values all of them; a k of zero selects
# nothing
_GROUPS_SHORT_OF_K = [
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": 3}, id="too few values"),
    pytest.param(FEW_GROUP_IDX[:2], FEW_VALUES[:2], {"k": 2, "size": 3}, id="group without values"),
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": 0}, id="k of zero"),
]

# a nan is neither the largest nor the smallest value of a group: the sort of a group puts the missing values last,
# so they are in no selection, and a group of nothing but them has no value to name at all
_MISSING_VALUES_IN_NO_SELECTION = [
    pytest.param(np.array([0, 0, 0, 1, 1]), np.array([5.0, np.nan, 9.0, np.nan, np.nan]), {"k": 3}, id="missing values"),
]

# the result keeps the dtype of the values: an integer result, which holds no nan, is filled with the zero of the
# package; float16, which numba has no type of, runs on float32 and is rounded back; dates are ordered like any
# other value, and their NaT is in no selection
_DTYPE_OF_THE_VALUES = [
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.int32), {"k": 1}, id="dtype of values"),
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.int32), {"k": 3}, id="integers filled"),
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.float16), {"k": 1}, id="float16"),
    pytest.param(
        np.array([0, 0, 0, 1]),
        np.array(["2011-01-03", "NaT", "2011-01-01", "2011-01-05"], dtype="datetime64[s]"),
        {"k": 2},
        id="dates",
    ),
]

# the k-th value of the group is the border of the selection: a group whose values are equal at the border has as
# many of them as the selection needs, and they are values the group holds; of the smallest values the border is
# the k-th smallest
_BORDER_OF_THE_SELECTION = [
    pytest.param(BORDER_GROUP_IDX, BORDER_VALUES, {"k": 3}, id="border, largest"),
    pytest.param(BORDER_GROUP_IDX, BORDER_VALUES, {"k": 2, "largest": False}, id="border, smallest"),
]

# the calls of the topk the reference answers: labels, values and keywords
_CALLS = [
    *_LARGEST_AND_SMALLEST,
    *_GROUPS_SHORT_OF_K,
    *_MISSING_VALUES_IN_NO_SELECTION,
    *_DTYPE_OF_THE_VALUES,
    *_BORDER_OF_THE_SELECTION,
]


@deselect_when(
    lambda impl, values: is_purepy(impl) and values.dtype.kind == "M",
    reason="the pure python backend refuses temporal values",
)
@pytest.mark.parametrize(("group_idx", "values", "kwargs"), _CALLS)
def test_matches_the_reference(impl, group_idx, values, kwargs):
    """Every backend answers the rows of the group loop, in its dtype."""
    actual = impl.aggregate(group_idx, values, func="topk", **kwargs)
    desired = aggregate_ref(group_idx, values, func="topk", **kwargs)
    np.testing.assert_array_equal(_rows(actual), desired)
    assert_requested_dtype(impl, actual, desired.dtype)


# k is a count, a whole number of no other type: a negative number, a fraction, a flag, a string and a sequence are
# refused
_K_NAMING_NO_COUNT = [
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": -1}, id="negative k"),
    *[
        pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": k}, id=name)
        for name, k in (("fraction", 1.5), ("flag", True), ("text", "2"), ("array", np.array([2])), ("list", [2]))
    ],
]

# labels of more dimensions name their groups in more than one way, and have no place in a matrix with a row per
# group: with a size and without (an axis of a value of more dimensions: test_fill_dtype_rule)
_LABELS_OF_TWO_DIMENSIONS = [
    pytest.param(LABELS_2D, np.arange(4.0), {"k": 1}, id="2d labels without a size"),
    pytest.param(LABELS_2D, np.arange(4.0), {"k": 1, "size": (2, 2)}, id="2d labels, size sequence"),
    pytest.param(LABELS_2D, np.arange(4.0), {"k": 1, "size": [2, 2]}, id="2d labels, size list"),
]

# the refusals of the topk are a rule of the call, and not of a backend: the same bad call says the same words in
# every one of them and in the reference
_REFUSED_CALLS = [*_K_NAMING_NO_COUNT, *_LABELS_OF_TWO_DIMENSIONS]


@pytest.mark.parametrize(("group_idx", "values", "kwargs"), _REFUSED_CALLS)
def test_refuses_what_the_reference_refuses(impl, group_idx, values, kwargs):
    """Every backend refuses what the group loop refuses, in the same words."""
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, values, func="topk", **kwargs),
        lambda: aggregate_ref(group_idx, values, func="topk", **kwargs),
    )


def _matrix(group_idx, values, desired, *, id, **kwargs):
    """The row of the call ``aggregate(group_idx, values, func="topk", **kwargs)`` and its matrix checked by hand: the
    labels, the values and the matrix positional, the rest by keyword."""
    return pytest.param(group_idx, values, kwargs, desired, id=id)


# the matrices checked by hand, the input of each beside its rows: the largest and the smallest values of every
# group; the places a group has no value for are filled, of a group without values all of them, and a k of zero
# selects nothing; a nan is in no selection; an integer result is filled with zero; the border of the selection is a
# value the group holds
_of_six_values_in_three_groups = partial(_matrix, np.array([0, 0, 1, 1, 1, 2]), np.array([5.0, 9.0, 1.0, 7.0, 3.0, 4.0]))
_of_three_values_in_two_groups = partial(_matrix, np.array([0, 0, 1]), np.array([5.0, 9.0, 4.0]))
_of_three_ints_in_two_groups = partial(_matrix, np.array([0, 0, 1]), np.array([5, 9, 4], dtype=np.int32))
_of_ties_at_the_border = partial(_matrix, np.array([0, 0, 0, 0, 1, 1, 1]), np.array([7.0, 7.0, 7.0, 1.0, 5.0, 5.0, 9.0]))
_HAND_CHECKED_MATRICES = [
    _of_six_values_in_three_groups([[9.0, 5.0], [7.0, 3.0], [4.0, np.nan]], k=2, id="largest"),
    _of_six_values_in_three_groups([[5.0, 9.0], [1.0, 3.0], [4.0, np.nan]], k=2, largest=False, id="smallest"),
    _of_three_values_in_two_groups([[9.0, 5.0, np.nan], [4.0, np.nan, np.nan]], k=3, id="too few values"),
    _matrix(
        np.array([0, 0]),
        np.array([5.0, 9.0]),
        [[9.0, 5.0], [np.nan, np.nan], [np.nan, np.nan]],
        k=2,
        size=3,
        id="group without values",
    ),
    _of_three_values_in_two_groups(np.zeros((2, 0)), k=0, id="k of zero"),
    _matrix(
        np.array([0, 0, 0, 1, 1]),
        np.array([5.0, np.nan, 9.0, np.nan, np.nan]),
        [[9.0, 5.0, np.nan], [np.nan, np.nan, np.nan]],
        k=3,
        id="missing values",
    ),
    _of_three_ints_in_two_groups([[9], [4]], k=1, id="dtype of values"),
    _of_three_ints_in_two_groups([[9, 5, 0], [4, 0, 0]], k=3, id="integers filled"),
    _matrix(
        np.array([0, 0, 0, 1]),
        np.array(["2011-01-03", "NaT", "2011-01-01", "2011-01-05"], dtype="datetime64[s]"),
        np.array([["2011-01-03", "2011-01-01"], ["2011-01-05", "NaT"]], dtype="datetime64[s]"),
        k=2,
        id="dates",
    ),
    _of_ties_at_the_border([[7.0, 7.0, 7.0], [9.0, 5.0, 5.0]], k=3, id="border, largest"),
    _of_ties_at_the_border([[1.0, 7.0], [5.0, 5.0]], k=2, largest=False, id="border, smallest"),
]


@deselect_when(
    lambda impl, values: is_purepy(impl) and values.dtype.kind == "M",
    reason="the pure python backend refuses temporal values",
)
@pytest.mark.parametrize(("group_idx", "values", "kwargs", "desired"), _HAND_CHECKED_MATRICES)
def test_hand_checked_matrices(impl, group_idx, values, kwargs, desired):
    """Every backend answers the matrix checked by hand of a small case."""
    actual = _rows(impl.aggregate(group_idx, values, func="topk", **kwargs))
    np.testing.assert_array_equal(actual, desired)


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


@numba_only("numba has no float16 and runs it on float32")
def test_float16_runs_on_float32(impl):
    """Numba has no float16, so the values run on float32 and the answer is
    rounded back - like the other operations of the backend."""
    group_idx = np.array([0, 0, 1])
    a = np.array([5.0, 9.0, 4.0], dtype=np.float16)
    actual = impl.aggregate(group_idx, a, func="topk", k=1)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, np.array([[9.0], [4.0]], dtype=np.float16))


@not_purepy("pure python takes no axis")
def test_axis_of_flat_value_changes_nothing(impl):
    """The labels of the only axis of a value are its plain labels.

    The axis of a one-dimensional value makes the group index neither deeper
    nor wider, so the topk answers the same rows it answers without it - the
    two spellings are the same call, in every backend and with the reference.
    """
    plain = _rows(impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2))
    for axis in (0, -1):
        np.testing.assert_array_equal(_rows(impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2, axis=axis)), plain)
    np.testing.assert_array_equal(plain, _rows(aggregate_ref_along_axis(GROUP_IDX, VALUES, func="topk", axis=0, k=2)))


def test_package_and_implementation_agree(impl):
    """The topk of the package - the one of the best implementation - is the
    topk of every implementation."""
    np.testing.assert_array_equal(npg.topk(GROUP_IDX, VALUES, k=2), impl.topk(GROUP_IDX, VALUES, k=2))


def test_function_is_the_same_as_call(impl):
    """The function of the implementation - the bare kernel of the numba one -
    and the call of the backend answer the same rows."""
    np.testing.assert_array_equal(impl.topk(GROUP_IDX, VALUES, k=2), impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2))


@numba_only("out= is an argument of the numba backend")
def test_out_argument_takes_matrix_of_caller(impl):
    """The out= of the numba backend takes the matrix of the topk."""
    out = np.empty((3, 2))
    actual = impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2, out=out)
    assert actual is out
    np.testing.assert_array_equal(out[0], [9.0, 5.0])
    np.testing.assert_array_equal(out[2], [4.0, np.nan])


def test_group_index_of_more_than_one_dimension_is_refused(impl):
    """The answer of the topk is a matrix with a row per group - a group
    index of more than one dimension names its groups in more than one way,
    and has no place in it.

    The values are two-dimensional as well: the backends complain about
    their shape, the reference about the group index, so the test asks for
    the ValueError alone.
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
