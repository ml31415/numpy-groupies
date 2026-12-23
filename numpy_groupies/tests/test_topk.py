"""The rules of the topk: the k largest (or smallest) values of every group, a matrix with
a row per group; the sweep measures the backends against the group loop.
"""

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

# the calls of the topk the reference answers: labels, values and keywords
_CALLS = [
    pytest.param(GROUP_IDX, VALUES, {"k": 2}, id="largest"),
    pytest.param(GROUP_IDX, VALUES, {"k": 2, "largest": False}, id="smallest"),
    # the places a group has no value for are filled, of a group without values all of them
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": 3}, id="too few values"),
    pytest.param(FEW_GROUP_IDX[:2], FEW_VALUES[:2], {"k": 2, "size": 3}, id="group without values"),
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": 0}, id="k of zero"),
    # a nan is neither the largest nor the smallest value of a group: the sort of a group puts the missing values
    # last, so they are in no selection, and a group of nothing but them has no value to name at all
    pytest.param(
        np.array([0, 0, 0, 1, 1]), np.array([5.0, np.nan, 9.0, np.nan, np.nan]), {"k": 3}, id="missing values"
    ),
    # the dtype of the values, and an integer answer, which holds no nan, filled with the zero of the package
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.int32), {"k": 1}, id="dtype of values"),
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.int32), {"k": 3}, id="integers filled"),
    # float16, which numba has no type of: its values run on float32, and the answer is rounded back
    pytest.param(FEW_GROUP_IDX, FEW_VALUES.astype(np.float16), {"k": 1}, id="float16"),
    # the temporal values are ordered like any other value, and their NaT is in no selection
    pytest.param(
        np.array([0, 0, 0, 1]),
        np.array(["2011-01-03", "NaT", "2011-01-01", "2011-01-05"], dtype="datetime64[s]"),
        {"k": 2},
        id="dates",
    ),
    # the k-th value of the group is the border of the selection: a group whose values are equal at the border
    # has as many of them as the selection needs - the kernel fills the places the better values leave with the
    # border itself, and it has to be a value the group holds; of the smallest values it is the k-th one of them
    *[
        pytest.param(
            np.array([0, 0, 0, 0, 1, 1, 1]), np.array([7.0, 7.0, 7.0, 1.0, 5.0, 5.0, 9.0]), kwargs, id=f"border, {name}"
        )
        for name, kwargs in (("largest", {"k": 3}), ("smallest", {"k": 2, "largest": False}))
    ],
]


@deselect_when(
    lambda impl, a: is_purepy(impl) and a.dtype.kind == "M", reason="the pure python backend refuses temporal values"
)
@pytest.mark.parametrize(("group_idx", "a", "kwargs"), _CALLS)
def test_matches_the_reference(impl, group_idx, a, kwargs):
    """Every backend answers the rows of the group loop, in its dtype."""
    actual = impl.aggregate(group_idx, a, func="topk", **kwargs)
    desired = aggregate_ref(group_idx, a, func="topk", **kwargs)
    np.testing.assert_array_equal(_rows(actual), desired)
    assert_requested_dtype(impl, actual, desired.dtype)


# the refusals of the topk are a rule of the call, and not of a backend: the same bad call says the same words in
# every one of them and in the reference
_REFUSED_CALLS = [
    pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": -1}, id="negative k"),
    # k is a whole number
    *[
        pytest.param(FEW_GROUP_IDX, FEW_VALUES, {"k": k}, id=name)
        for name, k in (("fraction", 1.5), ("flag", True), ("text", "2"), ("array", np.array([2])), ("list", [2]))
    ],
    # labels of more dimensions name their groups in more than one way, and have no place in a matrix with a row
    # per group: with a size and without
    pytest.param(np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {"k": 1}, id="2d labels without a size"),
    pytest.param(
        np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {"k": 1, "size": (2, 2)}, id="2d labels, size sequence"
    ),
    pytest.param(
        np.array([[0, 1, 0, 1], [0, 0, 1, 1]]), np.arange(4.0), {"k": 1, "size": [2, 2]}, id="2d labels, size list"
    ),
]
# an axis of a value of more dimensions makes labels of more dimensions: refused before anything else
_REFUSED_CALLS_ALONG_AXIS = [
    pytest.param(np.array([0, 1, 0]), np.zeros((3, 4)), {"k": 1, "axis": 0}, id="an axis of a 2d value"),
    pytest.param(np.array([0, 1, 0, 0]), np.zeros((3, 4)), {"k": 1, "axis": -1}, id="the last axis of a 2d value"),
]


@pytest.mark.parametrize(("group_idx", "a", "kwargs"), _REFUSED_CALLS)
def test_refuses_what_the_reference_refuses(impl, group_idx, a, kwargs):
    """Every backend refuses what the group loop refuses, in the same words."""
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, a, func="topk", **kwargs),
        lambda: aggregate_ref(group_idx, a, func="topk", **kwargs),
    )


@not_purepy("the pure python backend has no axis")
@pytest.mark.parametrize(("group_idx", "a", "kwargs"), _REFUSED_CALLS_ALONG_AXIS)
def test_along_an_axis_refuses_what_the_reference_refuses(impl, group_idx, a, kwargs):
    """The same refusals along an axis, against the loop of the slices."""
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, a, func="topk", **kwargs),
        lambda: aggregate_ref_along_axis(group_idx, a, func="topk", **kwargs),
    )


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
    np.testing.assert_array_equal(
        impl.topk(GROUP_IDX, VALUES, k=2), impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2)
    )


@numba_only("out= is an argument of the numba backend")
def test_out_argument_takes_matrix_of_caller(impl):
    """The out= of the numba backend takes the matrix of the topk."""
    out = np.empty((3, 2))
    actual = impl.aggregate(GROUP_IDX, VALUES, func="topk", k=2, out=out)
    assert actual is out
    np.testing.assert_array_equal(out, aggregate_ref(GROUP_IDX, VALUES, func="topk", k=2))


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
