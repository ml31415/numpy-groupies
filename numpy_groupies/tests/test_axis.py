"""Aggregating along an axis, and multi-dimensional labels.

``group_idx`` may label the entries of one axis of ``a`` instead of its first
dimension, and it may hold several rows of labels, which then address a group
by coordinate.  Both are checked against the group loop of the reference,
which is applied to the slices of the axis - over every axis, memory order
and number of dimensions.
"""

import itertools

import numpy as np
import pytest

from numpy_groupies.reference import (
    aggregate_ref,
    aggregate_ref_along_axis,
)
from numpy_groupies.tests.helpers import (
    assert_same_result,
    func_list,
    is_numba,
    random_group_idx,
    random_values,
)
from numpy_groupies.validation import GROUP_IDX_TOO_MANY_DIMS


@pytest.mark.parametrize(
    "func",
    [np.argmin, "argmin", np.argmax, "argmax", np.nanargmin, "nanargmin", np.nanargmax, "nanargmax"],
    ids=[
        "argmin-callable",
        "argmin-name",
        "argmax-callable",
        "argmax-name",
        "nanargmin-callable",
        "nanargmin-name",
        "nanargmax-callable",
        "nanargmax-name",
    ],
)
@pytest.mark.parametrize("axis", [0, 1, 2, -1])
@pytest.mark.parametrize("order", ["C", "F"])
def test_arg_alias_axis_coordinates(impl, rng, func, axis, order):
    """NumPy aliases report positions along the requested axis, including gaps.

    Both spellings of every alias are asked, since the bug behind this test was
    one code path resolving the name of a ``func`` and the path next to it not
    doing it: the position has to come out along the axis that was asked for,
    whether the caller wrote ``"argmin"`` or ``np.argmin``.
    """
    a = np.array(rng.normal(size=(3, 4, 5)), order=order)
    name = func if isinstance(func, str) else func.__name__
    if name in ("nanargmin", "nanargmax"):
        a[0, 0, 0] = np.nan
    normalized_axis = axis % a.ndim
    labels = 1 - np.arange(a.shape[axis]) % 2
    output_shape = list(a.shape)
    output_shape[axis] = 3
    expected = np.full(output_shape, -1)
    for index in np.ndindex(*output_shape):
        positions = np.flatnonzero(labels == index[normalized_axis])
        if positions.size:
            values = [a[index[:normalized_axis] + (int(p),) + index[normalized_axis + 1 :]] for p in positions]
            expected[index] = positions[getattr(np, name)(values)]

    actual = impl.aggregate(labels, a, func=func, axis=axis, order=order, size=3)
    np.testing.assert_array_equal(actual, expected)


# The axis of the aggregation is what the case is about, not the function: the
# labels of a one-dimensional array (by its axis counted from either end) and of
# the last axis of a two-dimensional one are asked for every function, those of
# the first axis for a representative set.  The expected answer comes from the
# group loop of the reference, applied to the slices of the axis - not from a
# hand-written list.
# The topk answers a row per group: flat labels leave the answer a matrix, so
# it is among the cases of one-dimensional values; along an axis of more
# dimensions both package and reference refuse it, so it is among the cases
# of none of them.
_AXIS_FUNCS_NO_TOPK = tuple(fn for fn in func_list if fn != "topk")

_AXIS_CASES = (
    [pytest.param((12,), 0, func, id=f"{func}-(12,)-ax0") for func in func_list]
    + [pytest.param((12,), -1, func, id=f"{func}-(12,)-ax-1") for func in func_list]
    + [pytest.param((12, 5), 1, func, id=f"{func}-(12,5)-ax1") for func in _AXIS_FUNCS_NO_TOPK]
    + [pytest.param((12, 5), 0, func, id=f"{func}-(12,5)-ax0") for func in _AXIS_FUNCS_NO_TOPK]
)


@pytest.mark.parametrize(("size", "axis", "func"), _AXIS_CASES)
def test_along_axis(impl, rng, request, func, size, axis):
    """The labels of the axis address the groups of every slice beside it.

    The expected answer comes from the group loop of the reference, applied to
    the slices of the axis - so the answer of a slice is the one the group
    loop gives for the labels of the axis, for every function of the package.
    Group 2 has no item, and its fill is a position in the values: what marks
    an absent group on its way through the backend has to come out as the fill
    of the call (#241).
    """
    group_idx = np.arange(size[axis]) % 4
    group_idx[group_idx == 2] = 3
    a = random_values(rng, size)

    # add some NaNs to test out nan-skipping
    if "nan" in func and "nanarg" not in func:
        a[[1, 4, 5], ...] = np.nan
    elif "nanarg" in func and a.ndim > 1:
        a[[1, 4, 5], 1] = np.nan
    if func == "nannunique" and is_numba(impl) and a.ndim > 1 and axis == 1:
        # the rows of nans above are groups of nothing but nans along this axis
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="numba counts a group of nothing but nans as 0, not the fill value")
        )

    fill_value = 5
    if func in ("any", "all", "nanany", "nanall"):
        a = a > 0.5
    if func in ("any", "all", "nanany", "nanall", "anynan", "allnan"):
        # (anynan and allnan keep their values with the nans, and answer a bool)
        fill_value = True

    actual = impl.aggregate(group_idx, a, axis=axis, func=func, fill_value=fill_value)
    # the topk adds the column of its values to the row of every group, the
    # rest answers one value per group, in the shape of the slices beside it
    assert actual.ndim == a.ndim + (1 if func == "topk" else 0)

    expected = aggregate_ref_along_axis(group_idx, a, func=func, axis=axis, fill_value=fill_value)
    assert_same_result(actual, expected, func)


def test_not_last_axis_reduction(impl):
    group_idx = np.array([1, 2, 2, 0, 1])
    a = np.array([[1.0, 2.0], [4.0, 4.0], [5.0, 2.0], [np.nan, 3.0], [8.0, 7.0]])
    func = "nanmax"
    fill_value = np.nan
    axis = 0
    actual = impl.aggregate(group_idx, a, axis=axis, func=func, fill_value=fill_value)
    expected = np.array([[np.nan, 3.0], [8.0, 7.0], [5.0, 4.0]])
    np.testing.assert_allclose(expected, actual)


@pytest.mark.parametrize("axis", (0, 1))
def test_along_axis_multidim(impl, axis):
    # https://github.com/ml31415/numpy-groupies/issues/74
    a = np.arange(15, dtype=float).reshape(3, 5)
    labels = np.array([1, 1, 0, 2, 2]) if axis == 1 else np.array([2, 0, 2])
    ref = impl.aggregate(labels, a, axis=axis, func="sum")

    # a single row/column of labels broadcasts over the remaining axes,
    # so it must give identical results to the equivalent 1d group_idx
    group_idx = labels.reshape(1, -1) if axis == 1 else labels.reshape(-1, 1)
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, axis=axis, func="sum"), ref)

    # labels may also vary along the non-aggregated axes
    if axis == 1:
        group_idx = np.array([[0, 1, 1, 2, 2], [2, 2, 1, 1, 0], [1, 1, 0, 0, 2]])
        expected = np.stack([np.bincount(row, weights=vals, minlength=3) for row, vals in zip(group_idx, a)])
    else:
        group_idx = np.array([[0, 1, 2, 2, 1], [1, 1, 0, 2, 1], [2, 0, 2, 0, 0]])
        expected = np.zeros((3, 5))
        for jj in range(a.shape[1]):
            for lbl in range(3):
                mask = group_idx[:, jj] == lbl
                if mask.any():
                    expected[lbl, jj] = a[mask, jj].sum()
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, axis=axis, func="sum", size=3), expected)


@pytest.mark.parametrize(
    "func", ["cumsum", np.cumsum, "nancumsum", np.nancumsum, "sort", np.sort, "cumprod", "cummin", "cummax"]
)
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("order", ["C", "F"])
def test_one_to_one_axis_shape(impl, func, axis, order):
    rows = np.array([[3.0, 1.0, 5.0, 2.0], [20.0, 40.0, 10.0, 30.0]])
    data = rows if axis == -1 else rows.T
    labels = np.array([0, 1, 0, 1])
    name = func if isinstance(func, str) else func.__name__
    expected = np.empty_like(rows)
    for row in range(2):
        for group in range(2):
            positions = np.flatnonzero(labels == group)
            values = rows[row, positions]
            if name in ("cummin", "cummax"):
                operation = np.minimum if name == "cummin" else np.maximum
                values = operation.accumulate(values)
            else:
                values = getattr(np, name)(values)
            expected[row, positions] = values
    if axis == 0:
        expected = expected.T

    actual = impl.aggregate(labels, data, func=func, axis=axis, order=order)

    np.testing.assert_allclose(actual, expected)
    assert actual.shape == data.shape


@pytest.mark.parametrize("shape", [(2, 4), (2, 3, 4)])
@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("func", ["sum", "mean", "argmax"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_axis_output_order_preserves_groups(impl, shape, broadcast, func, order):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    labels = np.array([0, 1, 0, 1])
    if broadcast:
        labels = np.broadcast_to(labels, shape).copy()
        labels = (labels + np.arange(np.prod(shape[:-1])).reshape(shape[:-1] + (1,))) % 2
    expected = np.empty(shape[:-1] + (2,))
    for loc in np.ndindex(shape[:-1]):
        row_labels = labels[loc] if broadcast else labels
        for group in range(2):
            positions = np.flatnonzero(row_labels == group)
            values = data[loc][positions]
            if func == "argmax":
                value = positions[np.argmax(values)]
            else:
                value = getattr(np, func)(values)
            expected[loc + (group,)] = value

    actual = impl.aggregate(labels, data, func=func, axis=-1, order=order)

    np.testing.assert_allclose(actual, expected)
    if func != "argmax":
        assert actual.flags.f_contiguous if order == "F" else actual.flags.c_contiguous


@pytest.mark.parametrize(["ndim", "order"], list(itertools.product([1, 2, 3], ["C", "F"])))
def test_ndim_indexing(impl, rng, ndim, order, outsize=10):
    nindices = int(outsize**ndim)
    outshape = tuple([outsize] * ndim)
    group_idx = random_group_idx(rng, (ndim, nindices), outsize)
    a = random_values(rng, group_idx.shape[1])
    res = impl.aggregate(group_idx, a, size=outshape, order=order)
    if ndim > 1 and order == "F":
        # 1d arrays always return False here
        assert np.isfortran(res)
    else:
        assert not np.isfortran(res)
    assert res.shape == outshape


@pytest.mark.parametrize("size", [None, (10, 2)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_ndim_group_idx(impl, size, order):
    """A scalar value under labels of several rows counts the cells of the answer.

    Without a size every row of the labels asks for a dimension of its own,
    whose length is the highest label of that row plus one - the two rows here
    reach ten and two, which the maximum over all of them (ten) would not
    give.  The same answer has to come back from the size spelled out by the
    caller, and a scalar value is the one value of every item, so the cell of
    a group carries that value as often as the group has items.
    """
    group_idx = np.vstack((np.repeat(np.arange(10), 10), np.repeat([0, 1], 50)))

    counted = impl.aggregate(group_idx, 1, size=size, order=order)
    assert counted.shape == (10, 2)

    # the coordinate a column of the labels names is the cell it fills
    want = np.zeros((10, 2), dtype=int)
    for col in range(group_idx.shape[1]):
        want[group_idx[0, col], group_idx[1, col]] += 1
    np.testing.assert_array_equal(counted, want)

    summed = impl.aggregate(group_idx, 2.5, func="sum", size=size, order=order, fill_value=0.0)
    np.testing.assert_allclose(summed, want * 2.5)


def test_more_than_a_row_per_dimension_is_refused_in_one_sentence(impl):
    """A label of three dimensions is refused in one sentence by every backend.

    A row of labels per dimension of the answer is as deep as a label ever
    goes, so a dimension beyond that names no group - a rule of the call and
    not of one implementation.  Every backend states it in the sentence of
    :mod:`numpy_groupies.validation` and no words of its own.  Asked of the
    module behind the ``impl`` proxy: a refusal an implementation might mistake
    for a gap of its own - a ``NotImplementedError``, which the proxy answers
    with a skip - is a wrong answer here, and not a missing feature.
    """
    group_idx = np.zeros((2, 2, 3), dtype=int)
    aggregate = impl._module.aggregate

    for kwargs in ({}, {"size": (2, 2, 2)}):
        with pytest.raises(ValueError) as excinfo:
            aggregate(group_idx, np.ones(3), func="sum", **kwargs)
        assert str(excinfo.value) == GROUP_IDX_TOO_MANY_DIMS


def test_the_reference_refuses_more_than_a_row_per_dimension_in_the_same_sentence():
    """The loop the backends are measured against states the rule just the same."""
    with pytest.raises(ValueError) as excinfo:
        aggregate_ref(np.zeros((2, 2, 3), dtype=int), np.ones(3), func="sum", size=(2, 2, 2))
    assert str(excinfo.value) == GROUP_IDX_TOO_MANY_DIMS


def test_holes_in_multidim_size(impl):
    # multidimensional labels with the last column cut off, leaving group
    # (2, 3) without any item (issue #32)
    group_idx = np.array(list(itertools.product(range(3), range(4)))).T
    group_idx, a = group_idx[:, :-1], np.arange(11, dtype=float)

    for func, expected in (("sum", 0.0), ("prod", 1.0), ("mean", np.nan), ("argmax", -1)):
        res = impl.aggregate(group_idx, a, func=func, size=(3, 4))
        assert res[2, 3] == expected or expected != expected

    res = impl.aggregate(group_idx, a, func="array", size=(3, 4))
    assert len(res[2, 3]) == 0


@pytest.mark.parametrize("func", ["sort", "cumsum", "cumprod"])
def test_one_out_per_in_cannot_fill(impl, func):
    # sort and the cumulative functions emit one value per item, so they have
    # nothing to fill a hole with - but they need to say so clearly
    group_idx = np.array(list(itertools.product(range(3), range(4)))).T[:, :-1]
    with pytest.raises(ValueError, match="cannot fill"):
        impl.aggregate(group_idx, np.arange(11, dtype=float), func=func, size=(3, 4))


def test_argreduction_nD_array_1D_idx(impl):
    # https://github.com/ml31415/numpy-groupies/issues/41
    group_idx = np.array([0, 0, 2, 2, 2, 1, 1, 2, 2, 1, 1, 0], dtype=int)
    a = np.array([[1] * 12, [1] * 12])
    actual = impl.aggregate(group_idx, a, axis=-1, func="argmax")
    expected = np.array([[0, 5, 2], [0, 5, 2]])
    np.testing.assert_equal(actual, expected)


def test_argreduction_negative_fill_value(impl):
    group_idx = np.array([0, 0, 2, 2, 2, 1, 1, 2, 2, 1, 1, 0], dtype=int)
    a = np.array([[1] * 12, [np.nan] * 12])
    actual = impl.aggregate(group_idx, a, axis=-1, fill_value=-1, func="argmax")
    expected = np.array([[0, 5, 2], [-1, -1, -1]])
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize(["ndim", "order"], list(itertools.product([2, 3], ["C", "F"])))
def test_matches_group_loop(impl, block, ndim, order):
    """labels of several rows address a group by coordinate, and the group loop
    reaches the same values by flattening the coordinates.

    Which layout the result comes back in is the business of
    ``test_ndim_indexing``; only the values are asked for here.
    """
    rows = [block.group_idx] + [block.group_idx % n for n in (2, 3)][: ndim - 1]
    size = (block.size, 2, 3)[:ndim]
    group_idx = np.vstack(rows)

    got = impl.aggregate(group_idx, block.a, func="sum", size=size, order=order, fill_value=0)
    want = aggregate_ref(group_idx, block.a, func="sum", size=size, fill_value=0)
    assert got.shape == size
    np.testing.assert_allclose(got, want, rtol=10**-10)


@pytest.mark.parametrize("group_idx", [[[0, 1, 2], [0, 1, 1]], [0, 1, 2]], ids=["labels per row", "labels of axis"])
def test_axis_refuses_label_beyond_size(impl, group_idx):
    """A label beyond the size is refused along an axis as it is without one -
    it is no group of the next row."""
    a = np.arange(6.0).reshape(2, 3)
    with pytest.raises(ValueError, match="too large for size 2"):
        impl.aggregate(np.array(group_idx), a, func="sum", axis=1, size=2)


@pytest.mark.parametrize("func", ["argmax", "argmin", "nanargmax", "nanargmin"])
@pytest.mark.parametrize("fill_value", [-1, 0, 2, 5, 5.0, True])
@pytest.mark.parametrize(
    ("shape", "axis"),
    [((2, 3), 1), ((2, 3), -1), ((3,), 0), ((3,), -1)],
    ids=["2d-ax1", "2d-ax-1", "1d-ax0", "1d-ax-1"],
)
@pytest.mark.parametrize("dtype", ["float64", "datetime64[D]"])
def test_axis_position_is_not_taken_for_fill_value(impl, request, func, fill_value, shape, axis, dtype):
    """A fill value that is a position in the raveled values fills the absent
    groups and no other: the position found there is the one along the axis -
    a float or a bool equal to a position as well, of temporal values as of
    numbers.  One-dimensional values answer the fill value as they do without
    an axis (#241)."""
    if (
        dtype.startswith("datetime")
        and is_numba(impl)
        and func.startswith("nan")
        and len(shape) > 1
        and not isinstance(fill_value, float)
    ):
        # the temporal values reach the swap of the NaT rows unraveled, beside
        # the labels of the axis
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="numba: the NaT swap of temporal values along an axis fails")
        )
    if dtype.startswith("datetime") and not is_numba(impl) and len(shape) == 1 and isinstance(fill_value, bool):
        # the answer takes the dtype of the fill, as it widens to a float one
        request.applymarker(pytest.mark.xfail(strict=True, reason="#240: numpy answers the positions as bools"))
    a = np.arange(6)[: np.prod(shape)].reshape(shape)
    if "min" in func:
        a = -a
    a = a.astype(dtype)
    got = impl.aggregate(np.array([0, 0, 1]), a, func=func, axis=axis, size=3, fill_value=fill_value)
    np.testing.assert_array_equal(got, np.broadcast_to([1, 2, fill_value], shape[:-1] + (3,)))
