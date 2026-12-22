"""Labels of one axis of ``a`` and labels of several rows (a group by coordinate), against
the group loop applied to the slices, over every axis, memory order and dimension.
"""

import itertools
import re

import numpy as np
import pytest

from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.reference import (
    aggregate_ref,
    aggregate_ref_along_axis,
)
from numpy_groupies.tests.helpers import (
    assert_refuses_alike,
    assert_same_result,
    func_list,
    not_purepy,
    random_group_idx,
    random_values,
)
from numpy_groupies.validation import GROUP_IDX_TOO_MANY_DIMS, TOO_LARGE_FOR_SIZE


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
    """numpy aliases report positions along the requested axis, gaps included, in both spellings."""
    a = np.array(rng.normal(size=(3, 4, 5)), order=order)
    name = func if isinstance(func, str) else func.__name__
    if name in ("nanargmin", "nanargmax"):
        a[0, 0, 0] = np.nan
    normalized_axis = axis % a.ndim
    labels = 1 - np.arange(a.shape[axis]) % 2
    output_shape = list(a.shape)
    output_shape[axis] = 3
    desired = np.full(output_shape, -1)
    for index in np.ndindex(*output_shape):
        positions = np.flatnonzero(labels == index[normalized_axis])
        if positions.size:
            values = [a[index[:normalized_axis] + (int(p),) + index[normalized_axis + 1 :]] for p in positions]
            desired[index] = positions[getattr(np, name)(values)]

    actual = impl.aggregate(labels, a, func=func, axis=axis, order=order, size=3)
    np.testing.assert_array_equal(actual, desired)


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
    + [pytest.param((0, 12), 1, func, id=f"{func}-(0,12)-ax1") for func in _AXIS_FUNCS_NO_TOPK]
    + [pytest.param((12, 0), 0, func, id=f"{func}-(12,0)-ax0") for func in _AXIS_FUNCS_NO_TOPK]
)


@pytest.mark.parametrize(("size", "axis", "func"), _AXIS_CASES)
def test_along_axis(impl, rng, func, size, axis):
    """The labels of the axis address the groups of every slice, as the group loop of the
    slices answers; group 2 has no item and its fill is a position.  An empty dimension beside
    the axis answers an empty array.
    """
    group_idx = np.arange(size[axis]) % 4
    group_idx[group_idx == 2] = 3
    a = random_values(rng, size)

    # add some NaNs to test out nan-skipping (an empty input has no cell for them)
    if "nan" in func and "nanarg" not in func and a.size:
        a[[1, 4, 5], ...] = np.nan
    elif "nanarg" in func and a.ndim > 1 and a.size:
        a[[1, 4, 5], 1] = np.nan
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

    desired = aggregate_ref_along_axis(group_idx, a, func=func, axis=axis, fill_value=fill_value)
    assert_same_result(actual, desired, func)


def test_not_last_axis_reduction(impl):
    group_idx = np.array([1, 2, 2, 0, 1])
    a = np.array([[1.0, 2.0], [4.0, 4.0], [5.0, 2.0], [np.nan, 3.0], [8.0, 7.0]])
    func = "nanmax"
    fill_value = np.nan
    axis = 0
    actual = impl.aggregate(group_idx, a, axis=axis, func=func, fill_value=fill_value)
    desired = np.array([[np.nan, 3.0], [8.0, 7.0], [5.0, 4.0]])
    np.testing.assert_allclose(actual, desired)


@pytest.mark.parametrize("axis", (0, 1))
def test_along_axis_multidim(impl, axis):
    a = np.arange(15, dtype=float).reshape(3, 5)
    labels = np.array([1, 1, 0, 2, 2]) if axis == 1 else np.array([2, 0, 2])
    desired = impl.aggregate(labels, a, axis=axis, func="sum")

    # a single row/column of labels broadcasts over the remaining axes,
    # so it must give identical results to the equivalent 1d group_idx
    group_idx = labels.reshape(1, -1) if axis == 1 else labels.reshape(-1, 1)
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, axis=axis, func="sum"), desired)

    # labels may also vary along the non-aggregated axes
    if axis == 1:
        group_idx = np.array([[0, 1, 1, 2, 2], [2, 2, 1, 1, 0], [1, 1, 0, 0, 2]])
        desired = np.stack([np.bincount(row, weights=vals, minlength=3) for row, vals in zip(group_idx, a)])
    else:
        group_idx = np.array([[0, 1, 2, 2, 1], [1, 1, 0, 2, 1], [2, 0, 2, 0, 0]])
        desired = np.zeros((3, 5))
        for jj in range(a.shape[1]):
            for lbl in range(3):
                mask = group_idx[:, jj] == lbl
                if mask.any():
                    desired[lbl, jj] = a[mask, jj].sum()
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, axis=axis, func="sum", size=3), desired)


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
    desired = np.empty_like(rows)
    for row in range(2):
        for group in range(2):
            positions = np.flatnonzero(labels == group)
            values = rows[row, positions]
            if name in ("cummin", "cummax"):
                operation = np.minimum if name == "cummin" else np.maximum
                values = operation.accumulate(values)
            else:
                values = getattr(np, name)(values)
            desired[row, positions] = values
    if axis == 0:
        desired = desired.T

    actual = impl.aggregate(labels, data, func=func, axis=axis, order=order)

    np.testing.assert_allclose(actual, desired)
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
    desired = np.empty(shape[:-1] + (2,))
    for loc in np.ndindex(shape[:-1]):
        row_labels = labels[loc] if broadcast else labels
        for group in range(2):
            positions = np.flatnonzero(row_labels == group)
            values = data[loc][positions]
            if func == "argmax":
                value = positions[np.argmax(values)]
            else:
                value = getattr(np, func)(values)
            desired[loc + (group,)] = value

    actual = impl.aggregate(labels, data, func=func, axis=-1, order=order)

    np.testing.assert_allclose(actual, desired)
    if func != "argmax":
        assert actual.flags.f_contiguous if order == "F" else actual.flags.c_contiguous


@pytest.mark.parametrize(["ndim", "order"], list(itertools.product([1, 2, 3], ["C", "F"])))
def test_ndim_indexing(impl, rng, ndim, order, outsize=10):
    nindices = int(outsize**ndim)
    outshape = tuple([outsize] * ndim)
    group_idx = random_group_idx(rng, (ndim, nindices), outsize)
    a = random_values(rng, group_idx.shape[1])
    actual = impl.aggregate(group_idx, a, size=outshape, order=order)
    if ndim > 1 and order == "F":
        # 1d arrays always return False here
        assert np.isfortran(actual)
    else:
        assert not np.isfortran(actual)
    assert actual.shape == outshape


@pytest.mark.parametrize("size", [None, (10, 2)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_ndim_group_idx(impl, size, order):
    """A scalar value under labels of several rows counts the cells; without a size every
    row asks for a dimension of its highest label plus one.
    """
    group_idx = np.vstack((np.repeat(np.arange(10), 10), np.repeat([0, 1], 50)))

    counted = impl.aggregate(group_idx, 1, size=size, order=order)
    assert counted.shape == (10, 2)

    # the coordinate a column of the labels names is the cell it fills
    desired = np.zeros((10, 2), dtype=int)
    for col in range(group_idx.shape[1]):
        desired[group_idx[0, col], group_idx[1, col]] += 1
    np.testing.assert_array_equal(counted, desired)

    summed = impl.aggregate(group_idx, 2.5, func="sum", size=size, order=order, fill_value=0.0)
    np.testing.assert_allclose(summed, desired * 2.5)


def test_more_than_a_row_per_dimension_is_refused_in_one_sentence(impl):
    """Labels of three dimensions are refused in the sentence of ``validation`` by every
    backend, asked of the module behind the proxy, so a ``NotImplementedError`` is no skip.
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
    # (2, 3) without any item
    group_idx = np.array(list(itertools.product(range(3), range(4)))).T
    group_idx, a = group_idx[:, :-1], np.arange(11, dtype=float)

    for func, desired in (("sum", 0.0), ("prod", 1.0), ("mean", np.nan), ("argmax", -1)):
        actual = impl.aggregate(group_idx, a, func=func, size=(3, 4))
        assert actual[2, 3] == desired or desired != desired

    actual = impl.aggregate(group_idx, a, func="array", size=(3, 4))
    assert actual.shape == (3, 4)
    assert len(actual[2, 3]) == 0


# every cell of the size (3, 4) once, by labels of two dimensions
_CELLS_3_BY_4 = np.array(list(itertools.product(range(3), range(4)))).T


@not_purepy("pure python takes no labels of two dimensions")
@pytest.mark.parametrize(
    ("group_idx", "size"),
    [
        (_CELLS_3_BY_4[:, :-1], (3, 4)),
        (np.hstack([_CELLS_3_BY_4, [[0], [0]]]), (3, 4)),
        (np.hstack([_CELLS_3_BY_4, [[0], [0]]]), None),
    ],
    ids=["fewer values than cells", "more values than cells", "more values than the cells the labels ask for"],
)
@pytest.mark.parametrize("func", ["sort", "cumsum", "cumprod"])
def test_one_out_per_in_needs_as_many_cells_as_values(impl, func, group_idx, size):
    """Sort and the cumulative functions give one value per item, laid out in the shape of the size: a size of
    more or fewer cells than values is refused, as the reference refuses it."""
    a = np.arange(group_idx.shape[1], dtype=float)
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, a, func=func, size=size),
        lambda: aggregate_ref(group_idx, a, func=func, size=size),
    )


def test_argreduction_nD_array_1D_idx(impl):
    group_idx = np.array([0, 0, 2, 2, 2, 1, 1, 2, 2, 1, 1, 0], dtype=int)
    a = np.array([[1] * 12, [1] * 12])
    actual = impl.aggregate(group_idx, a, axis=-1, func="argmax")
    desired = np.array([[0, 5, 2], [0, 5, 2]])
    np.testing.assert_equal(actual, desired)


def test_argreduction_negative_fill_value(impl):
    group_idx = np.array([0, 0, 2, 2, 2, 1, 1, 2, 2, 1, 1, 0], dtype=int)
    a = np.array([[1] * 12, [np.nan] * 12])
    actual = impl.aggregate(group_idx, a, axis=-1, fill_value=-1, func="argmax")
    desired = np.array([[0, 5, 2], [-1, -1, -1]])
    np.testing.assert_equal(actual, desired)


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

    actual = impl.aggregate(group_idx, block.a, func="sum", size=size, order=order, fill_value=0)
    desired = aggregate_ref(group_idx, block.a, func="sum", size=size, fill_value=0)
    assert actual.shape == size
    np.testing.assert_allclose(actual, desired, rtol=10**-10)


@pytest.mark.parametrize("group_idx", [[[0, 1, 2], [0, 1, 1]], [0, 1, 2]], ids=["labels per row", "labels of axis"])
def test_axis_refuses_label_beyond_size(impl, group_idx):
    """A label beyond the size is refused along an axis as it is without one -
    it is no group of the next row."""
    a = np.arange(6.0).reshape(2, 3)
    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=2))):
        impl.aggregate(np.array(group_idx), a, func="sum", axis=1, size=2)


# labels beyond their size, and cells beyond the memory or beyond what intp numbers, that numpy's
# ravel_multi_index and the offsets of the labels along the last axis would refuse in their words or wrap
_BEYOND_SIZE_OR_MEMORY = [
    ("labels of two dimensions beyond dimension 0", np.array([[0, 5], [0, 1]]), np.ones(2), {"size": (3, 2)}),
    ("labels of two dimensions beyond dimension 1", np.array([[0, 1], [0, 5]]), np.ones(2), {"size": (3, 2)}),
    (
        "labels of two dimensions of uint64 beyond int64 and dimension 0",
        np.array([[0, 2**63], [0, 1]], dtype=np.uint64),
        np.ones(2),
        {"size": (3, 2)},
    ),
    (
        "labels of two dimensions beyond dimension 0 beside a skipped row",
        np.array([[0, 5, -1], [0, 1, 1]]),
        np.ones(3),
        {"size": (3, 2), "skip_negative_idx": True},
    ),
    (
        "a size of two dimensions beyond the memory",
        np.array([[0, 1], [0, 1]]),
        np.ones(2),
        {"size": (2**20, 2**20)},
    ),
    (
        "labels of two dimensions beyond a size beyond the memory",
        np.array([[0, 1], [0, 2**41]]),
        np.ones(2),
        {"size": (2**40, 2**40)},
    ),
    (
        "a size of two dimensions beyond intp of a result per row",
        np.array([[0, 1], [0, 1]]),
        np.ones(2),
        {"func": "cumsum", "size": (2**40, 2**40)},
    ),
    (
        "a label along axis 0 beyond intp of a result per row",
        np.array([0, 2**62, 1]),
        np.ones((3, 2)),
        {"func": "cumsum", "axis": 0},
    ),
    (
        "a uint64 label along axis 1 beyond intp of a result per row",
        np.array([0, 2**63, 1], dtype=np.uint64),
        np.ones((2, 3)),
        {"func": "cumsum", "axis": 1},
    ),
    # (the offset of the fourth row wrapped its label 2**62 onto the label 3 of the first)
    (
        "labels along axis 1 whose offsets wrap into another row",
        np.array([3, 2**62]),
        np.arange(1.0, 9.0).reshape(4, 2),
        {"func": "cumsum", "axis": 1},
    ),
    (
        "a label along an axis beyond a size beyond the memory",
        np.array([0, 2**62 + 5, 1]),
        np.ones((3, 2)),
        {"axis": 0, "size": 2**62},
    ),
]


@not_purepy("pure python takes no axis and no labels of two dimensions")
@pytest.mark.parametrize(
    ("group_idx", "a", "kwargs"),
    [case[1:] for case in _BEYOND_SIZE_OR_MEMORY],
    ids=[case[0] for case in _BEYOND_SIZE_OR_MEMORY],
)
def test_labels_beyond_the_size_or_the_memory_are_refused_as_the_reference_refuses(impl, group_idx, a, kwargs):
    """A label beyond its dimension of the size is refused as one beyond the size, also where the size is
    beyond the memory; cells beyond the memory, and the cells of a result per row beyond what intp numbers,
    are refused by the rule of the memory."""
    kwargs = {"func": "sum"} | kwargs
    reference = aggregate_ref_along_axis if "axis" in kwargs else aggregate_ref
    assert_refuses_alike(lambda: impl.aggregate(group_idx, a, **kwargs), lambda: reference(group_idx, a, **kwargs))


@pytest.mark.parametrize("func", ["argmax", "argmin", "nanargmax", "nanargmin"])
@pytest.mark.parametrize("fill_value", [DEFAULT_FILL_VALUE, -1, 0, 2, 5, True])
@pytest.mark.parametrize(
    ("shape", "axis"),
    [((2, 3), 1), ((2, 3), -1), ((3,), 0), ((3,), -1)],
    ids=["2d-ax1", "2d-ax-1", "1d-ax0", "1d-ax-1"],
)
@pytest.mark.parametrize("dtype", ["float64", "datetime64[D]"])
@pytest.mark.parametrize("out_dtype", [None, np.int32])
def test_axis_position_is_not_taken_for_fill_value(impl, func, fill_value, shape, axis, dtype, out_dtype):
    """A fill value that is a position in the raveled values fills the absent
    groups and no other: the position found there is the one along the axis -
    a bool equal to a position as well, of temporal values as of numbers.
    One-dimensional values answer the fill value as they do without an axis,
    and the default is the position of none - in the dtype
    asked for as well."""
    a = np.arange(6)[: np.prod(shape)].reshape(shape)
    if "min" in func:
        a = -a
    a = a.astype(dtype)
    actual = impl.aggregate(
        np.array([0, 0, 1]), a, func=func, axis=axis, size=3, fill_value=fill_value, dtype=out_dtype
    )
    fill = -1 if fill_value is DEFAULT_FILL_VALUE else fill_value
    desired = np.broadcast_to(np.array([1, 2, fill], dtype=out_dtype or np.intp), shape[:-1] + (3,))
    # (a bool fill is the integer it is, and turns no position into a bool)
    np.testing.assert_array_equal(actual, desired, strict=True)
