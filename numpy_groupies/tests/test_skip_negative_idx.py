"""``skip_negative_idx``: a negative label refused, or its row skipped.

A skipped row is in no group, as if it had never been there - the yardstick
is the group loop of the reference, which leaves the row out of its groups
the same way.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba, uaggregate
from numpy_groupies.functions import has_one_result_per_item, has_position_result
from numpy_groupies.gathering import bind_uaggregate
from numpy_groupies.npg_numba import gather
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
    assert_same_result,
    deselect_when,
    func_list,
    is_numba,
    is_numpy_dtype_for_purepy,
    is_purepy,
    is_temporal_function_refused,
    not_purepy,
)
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE

# the fill of the rows a function that answers per row skips
_ROW_FILL = -7.0


def _fill_of(func):
    """The fill of the rows a function that answers per row skips, as the keywords of a call; the sort takes
    none."""
    return {"fill_value": _ROW_FILL} if has_one_result_per_item(func) and func != "sort" else {}


def _sum_of_group(values):
    return sum(values)


def _call(impl, group_idx, a, func, **kwargs):
    if is_purepy(impl) and isinstance(a, np.ndarray):
        return impl.aggregate(np.asarray(group_idx).tolist(), a.tolist(), func, **kwargs)
    return impl.aggregate(group_idx, a, func, **kwargs)


@pytest.mark.parametrize("size", [7, None], ids=["size", "no size"])
@pytest.mark.parametrize("func", func_list)
def test_skipped_rows_are_in_no_group(impl, rng, func, size):
    """With no size, the largest label that is not negative sets it - not
    the one of a skipped row larger in magnitude."""
    group_idx = rng.integers(-3, 5, 80)
    # one label skipped and one not, whatever the draw
    group_idx[0], group_idx[-1] = -9, 4
    a = rng.random(80)
    a[rng.random(80) < 0.1] = np.nan
    # the default fill of a skipped row, and the caller's
    for kwargs in ({}, _fill_of(func)) if has_one_result_per_item(func) else ({},):
        actual = _call(impl, group_idx, a, func, size=size, skip_negative_idx=True, **kwargs)
        desired = aggregate_ref(group_idx, a, func=func, size=size, skip_negative_idx=True, **kwargs)
        assert_same_result(actual, desired, func, atol=1e-12)


@not_purepy("the pure python backend knows no datetime64 or timedelta64 values")
@deselect_when(
    lambda func, unit: is_temporal_function_refused(func, unit),
    reason="numpy refuses some functions of temporal values",
)
@pytest.mark.parametrize(
    "func",
    ["max", "nanmax", "argmax", "argmin", "nanargmax", "nanargmin", "first", "mean", "sort", "len", "cumsum", "median"]
    + ["cummax", "cummin", "nancummax", "nancummin"],
)
@pytest.mark.parametrize("unit", ["datetime64[D]", "timedelta64[s]"])
def test_skipped_rows_of_temporal_values(impl, func, unit):
    """A skipped row of a temporal answer per row takes the default fill of
    the function - a NaT for the running extremes, no duration for the running
    sum; the sort, which takes no fill, keeps its value."""
    group_idx = np.array([0, -1, 1, 0, -2, 2, 1])
    # (the mean and the median of the group 0 leave a half of a tick, cut
    # towards zero by numpy and the package alike)
    a = np.array([3, 5, np.iinfo(np.int64).min, 2, 7, 4, 9]).view(unit)
    actual = impl.aggregate(group_idx, a, func, skip_negative_idx=True)
    desired = aggregate_ref(group_idx, a, func=func, skip_negative_idx=True)
    assert np.asarray(actual).dtype == desired.dtype
    np.testing.assert_array_equal(actual, desired)


@deselect_when(
    lambda impl, func, a: a.dtype.kind in "mM" and (is_purepy(impl) or is_temporal_function_refused(func, a.dtype)),
    reason="the pure python backend knows no temporal values, and numpy refuses some functions of them",
)
@pytest.mark.parametrize(
    "func",
    ["sum", "max", "argmax", "first", "median", "mean", "var", "std", "sort", "array", "topk", "len"]
    + ["nanmax", "nanmean", "nanargmax"]
    + ["cumsum", "nancumsum", "cumprod", "nancumprod", "cummax", "nancummax", "cummin", "nancummin"],
)
@pytest.mark.parametrize(
    "a",
    [
        np.array([1.5, 2.5]),
        np.array([2**62, 5]),
        np.array([1.5 + 2j, complex(np.nan, 1)]),
        np.array([3, 1], dtype="timedelta64[s]"),
        np.array(["2021-01-03", "NaT"], dtype="datetime64[D]"),
    ],
    ids=["floats", "integers", "complex", "durations", "dates"],
)
@pytest.mark.parametrize("labels", [[-1, -2], [-3, -5]], ids=["largest -1", "largest below -1"])
def test_every_label_negative(impl, func, a, labels):
    """No group without a size, and with one the fill of every group as the
    reference fills a group of no row, in the dtype the values say.  An
    answer per row fills every row: with the caller's fill, and with the
    default one of the function (the sort, which takes no fill, keeps them)."""
    is_temporal = a.dtype.kind in "mM"
    group_idx = np.array(labels)
    if has_one_result_per_item(func):
        row_fill = a[0] if is_temporal else _ROW_FILL
        # (the sort takes no fill)
        calls = ({},) if func == "sort" else ({"fill_value": row_fill}, {})
        for kwargs in calls:
            actual = _call(impl, group_idx, a, func, skip_negative_idx=True, **kwargs)
            desired = aggregate_ref(group_idx, a, func=func, skip_negative_idx=True, **kwargs)
            assert_same_result(actual, desired, func)
        return
    assert len(_call(impl, group_idx, a, func, skip_negative_idx=True)) == 0
    actual = _call(impl, group_idx, a, func, size=3, skip_negative_idx=True)
    assert_same_result(actual, aggregate_ref(group_idx, a, func=func, size=3, skip_negative_idx=True), func)


@deselect_when(
    lambda impl, case: case.get("axis", False) and is_purepy(impl), reason="the pure python backend takes no axis"
)
@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1], "kwargs": {}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, -1, 1], "kwargs": {"skip_negative_idx": False}, "error": NEGATIVE_INDICES},
        {"group_idx": [-1, 0, 1], "kwargs": {}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, 1, -1], "kwargs": {}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, 5], "kwargs": {"size": 2}, "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=2))},
        {
            "group_idx": [0, 5, -1],
            "kwargs": {"size": 3, "skip_negative_idx": True},
            "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=3)),
        },
        # a negative label ahead of one beyond the size is refused as negative, also by the scans of first and argmax
        {"group_idx": [0, -1, 5, 1], "func": "first", "kwargs": {"size": 3}, "error": NEGATIVE_INDICES},
        {
            "group_idx": [0, -1, 5, 1],
            "a": ["b", "a", "c", "d"],
            "func": "argmax",
            "kwargs": {"size": 3},
            "error": NEGATIVE_INDICES,
        },
        # the maximum of strings and its position have drivers of their own in the numba backend
        {"group_idx": [0, -1, 1], "a": ["b", "a", "c"], "func": "max", "kwargs": {}, "error": NEGATIVE_INDICES},
        {
            "group_idx": [0, 5, -1],
            "a": ["b", "a", "c"],
            "func": "max",
            "kwargs": {"size": 3, "skip_negative_idx": True},
            "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=3)),
        },
        {"group_idx": [0, -1, 1], "a": ["b", "a", "c"], "func": "argmax", "kwargs": {}, "error": NEGATIVE_INDICES},
        {
            "group_idx": [0, 5, -1],
            "a": ["b", "a", "c"],
            "func": "argmax",
            "kwargs": {"size": 3, "skip_negative_idx": True},
            "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=3)),
        },
        # the collecting function and a callable of the caller group the values on paths of their own
        {"group_idx": [-1, 0, 0], "func": "array", "kwargs": {}, "error": NEGATIVE_INDICES},
        {
            "group_idx": [0, 1, 1],
            "func": "array",
            "kwargs": {"size": 1},
            "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=1)),
        },
        {"group_idx": [0, -1, 0, 1], "func": _sum_of_group, "kwargs": {}, "error": NEGATIVE_INDICES},
        {
            "group_idx": [0, 1, 0, 1],
            "func": _sum_of_group,
            "kwargs": {"size": 1},
            "error": re.escape(TOO_LARGE_FOR_SIZE.format(size=1)),
        },
        {"group_idx": [[0, 1], [-1, 0]], "kwargs": {"axis": 1}, "error": NEGATIVE_INDICES, "axis": True},
        # uaggregate refuses what aggregate refuses
        {"group_idx": [0, -1, 1], "kwargs": {}, "error": NEGATIVE_INDICES, "call": "uaggregate"},
    ],
    ids=[
        "by default",
        "asked to",
        "first row",
        "last row",
        "beyond the size",
        "size too small",
        "first, a label beyond the size after it",
        "argmax of strings, a label beyond the size after it",
        "max of strings",
        "max of strings, size too small",
        "argmax of strings",
        "argmax of strings, size too small",
        "array",
        "array, size too small",
        "callable",
        "callable, size too small",
        "label of a cell along an axis",
        "uaggregate",
    ],
)
def test_refused(impl, case):
    """A negative label is refused unless skipped - along an axis it would be
    a group of the row before; a label beyond the size is refused, and a skip
    leaves that refusal as it is."""
    group_idx = np.array(case["group_idx"])
    a = case.get("a", np.arange(float(group_idx.size)).reshape(group_idx.shape))
    # uaggregate is the package's own, bound to the backend it picks - its refusal is the same for every one
    call = uaggregate if case.get("call") == "uaggregate" else impl.aggregate
    with pytest.raises(ValueError, match=case["error"]):
        call(group_idx, a, func=case.get("func", "sum"), **case["kwargs"])


@deselect_when(
    lambda impl, case: (
        (case.get("out", False) and not is_numba(impl))
        or is_numpy_dtype_for_purepy(impl, case.get("dtype"))
        or (is_purepy(impl) and np.asarray(case["a"]).dtype.kind in "mM")
    ),
    reason="only the numba backend writes into an array of the caller; pure python takes python number types alone "
    "and no dates",
)
@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1, 0], "a": 1, "func": "sum", "desired": [2, 1]},
        {
            "group_idx": np.array([0, 2, 1, 2], np.uint32),
            "a": [1.0, 2.0, 3.0, 4.0],
            "func": "sum",
            "skip": (False, True),
            "desired": [1.0, 3.0, 6.0],
        },
        {"group_idx": [0, -1, 1, 0], "a": np.array(["b", "zz", "a", "a"]), "func": "max", "desired": ["b", "a"]},
        {
            "group_idx": [0, -1, 1, 0],
            "a": np.array(["b", "zz", "a", "a"]),
            "func": "sort",
            "desired": ["a", "zz", "a", "b"],
        },
        {
            "group_idx": [0, -1, 1, 0, -2],
            "a": [1.0, 10.0, 2.0, 3.0, 20.0],
            "func": lambda v: np.sum(v) * 2,
            "desired": [8.0, 4.0],
        },
        # a position is an integer: in the narrower integer dtype asked for, a float dtype is refused
        {"group_idx": [0, -1, 0], "a": [1.0, 9.0, 3.0], "func": "argmax", "dtype": np.int32, "desired": [2]},
        # float64 rounds 2**62 + 513 to 2**62 + 1024: a mean of the rounded values says 512
        {"group_idx": [0, 0, -1], "a": [2**62 + 513, -(2**62), 5], "func": "mean", "desired": [256.5]},
        {"group_idx": [0, -1, 1], "a": [1.0, 2.0, 3.0], "func": "sum", "out": True, "desired": [1.0, 3.0]},
        # uaggregate gives a skipped row the fill of the call, by default the one aggregate gives a group of no row
        {
            "group_idx": [0, -1, 1, 0],
            "a": [1.0, 2.0, 3.0, 4.0],
            "func": "mean",
            "call": "uaggregate",
            "desired": [2.5, np.nan, 3.0, 2.5],
        },
        {"group_idx": [0, -1, 1, 0], "a": [1, 2, 3, 4], "func": "sum", "call": "uaggregate", "desired": [5, 0, 3, 5]},
        {
            "group_idx": [0, -1, 1, 0],
            "a": [1, 2, 3, 4],
            "func": "sum",
            "fill_value": -5,
            "call": "uaggregate",
            "desired": [5, -5, 3, 5],
        },
        {
            "group_idx": [0, -1, 1, 0],
            "a": np.array(["b", "zz", "a", "a"]),
            "func": "max",
            "call": "uaggregate",
            "desired": ["b", "", "a", "b"],
        },
        {
            "group_idx": [0, -1, 1, 0],
            "a": np.array([3, 9, 5, 4], dtype="M8[D]"),
            "func": "max",
            "call": "uaggregate",
            "desired": np.array([4, "NaT", 5, 4], dtype="M8[D]"),
        },
        {
            "group_idx": [0, -1, 1, 0],
            "a": [1.0, 2.0, 3.0, 4.0],
            "func": "mean",
            "out": True,
            "call": "uaggregate",
            "desired": [2.5, np.nan, 3.0, 2.5],
        },
        # a function of a value per item answers the result of aggregate, its skipped row filled by aggregate
        {
            "group_idx": [0, -1, 1, 0],
            "a": [1, 2, 3, 4],
            "func": "cumsum",
            "call": "uaggregate",
            "desired": [1, 0, 3, 5],
        },
    ],
    ids=[
        "scalar",
        "unsigned labels",
        "strings",
        "sort of strings",
        "callable",
        "position as int32",
        "exact mean",
        "out",
        "uaggregate of a mean",
        "uaggregate of a sum of integers",
        "uaggregate with a fill",
        "uaggregate of strings",
        "uaggregate of dates",
        "uaggregate into out",
        "uaggregate of a value per item",
    ],
)
def test_forms_of_input(impl, case):
    """A scalar, unsigned labels, strings, a callable, a narrow position dtype, the exact
    integer mean, an ``out=``, the ``uaggregate`` of the backend - the labels a list unless said otherwise.
    """
    a = case["a"] if np.isscalar(case["a"]) else np.asarray(case["a"])
    kwargs = {name: case[name] for name in ("dtype", "fill_value") if name in case}
    if case.get("out"):
        kwargs["out"] = np.empty(len(case["desired"]))
    for skip_negative_idx in case.get("skip", (True,)):
        if case.get("call") == "uaggregate":
            actual = _call_uaggregate(impl, case["group_idx"], a, case["func"], **kwargs)
        else:
            actual = _call(impl, case["group_idx"], a, case["func"], skip_negative_idx=skip_negative_idx, **kwargs)
        # item by item, a nan equal to a nan, and of the kind of the desired values: a sum of integers answers
        # integers
        np.testing.assert_equal(list(actual), list(case["desired"]))
        assert np.asarray(actual).dtype.kind == np.asarray(case["desired"]).dtype.kind
        if case.get("out"):
            assert actual is kwargs["out"]


def _call_uaggregate(impl, group_idx, a, func, **kwargs):
    """The ``uaggregate`` of the backend, bound as the package binds its own, with the rows of negative labels
    skipped."""
    uaggregate_of_impl = bind_uaggregate(impl.aggregate, impl.unpack, gather.gather_into if is_numba(impl) else None)
    if is_purepy(impl):
        group_idx, a = list(group_idx), a.tolist()
    return uaggregate_of_impl(group_idx, a, func=func, skip_negative_idx=True, **kwargs)


@not_purepy("the pure python backend takes no axis and no labels of more dimensions")
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    ("func", "fill_value", "dtype"),
    # (the cumsum answers per row, and fills the skipped rows)
    [("sum", 3, None), ("max", 3, None), ("cumsum", _ROW_FILL, None), ("argmax", 3, None), ("argmax", True, None)]
    # positions in an unsigned dtype, which holds no mark -1 of an absent group
    + [("argmax", 3, np.uint8), ("nanargmin", 2**64 - 1, np.uint64)],
)
@pytest.mark.parametrize(("shape", "axis"), [((5, 6), 0), ((5, 6), 1), ((6,), 0), ((6,), -1)])
def test_skipped_labels_along_axis(impl, rng, func, fill_value, dtype, shape, axis, order):
    """Rows skipped along an axis, in either memory order; the fill of the absent group 3
    is a position, of an int, a bool and up to the largest uint64.
    """
    a = rng.random(shape)
    group_idx = rng.integers(-2, 3, a.shape[axis])
    group_idx[0], group_idx[-1] = -1, 2
    kwargs = {"axis": axis, "size": 4, "skip_negative_idx": True, "fill_value": fill_value, "dtype": dtype}
    actual = impl.aggregate(group_idx, a, func, order=order, **kwargs)
    desired = aggregate_ref_along_axis(group_idx, a, func=func, **kwargs)
    np.testing.assert_allclose(actual, desired)
    assert dtype is None or actual.dtype == desired.dtype == dtype


_FIVE = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
# integers whose sums leave the window float64 holds exactly, and whose means
# it holds: every sum of them is a float64, so the reference rounds none
_BEYOND_EXACT = np.array([2**62, 2**60, -(2**61), 2**58, 3 * 2**60])
_BEYOND_EXACT_MEANS = [[2.0**62, 13 * 2.0**57], [2.0**60, np.nan]]
_BEYOND_EXACT_ROWS = np.array([[2**62, 5, 2**60, 2**62], [-(2**61), 7, 2**58, 2**61]])


@not_purepy("the pure python backend takes no axis and no labels of more dimensions")
@pytest.mark.parametrize(
    "group_idx, a, func, kwargs, desired",
    [
        ([[0, 1, -1, 1, 0], [0, 0, 1, -1, 1]], _FIVE, "sum", {}, [[1.0, 16.0], [2.0, 0.0]]),
        ([[0, 1, -1, 1, 0], [0, 0, 1, -1, 1]], _FIVE, "sum", {"size": (3, 2)}, [[1.0, 16.0], [2.0, 0.0], [0.0, 0.0]]),
        ([[0, 1, -1, 1, 0], [0, 0, 1, -1, 1]], _FIVE, "argmax", {"size": (2, 2)}, [[0, 4], [1, -1]]),
        ([[7, 0], [-1, 1]], _FIVE[:2], "sum", {}, [[0.0, 2.0]]),
        ([[7, 0], [-1, 1]], _FIVE[:2], "sum", {"size": (3, 2)}, [[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
        ([[0, -1], [-1, 1]], _FIVE[:2], "sum", {}, np.empty((0, 0))),
        ([[0, -1, 1, 0], [1, 1, -1, 0]], np.arange(8.0).reshape(2, 4), "sum", {"axis": 1}, [[3.0, 2.0], [7.0, 9.0]]),
        ([-1, -2], np.arange(6.0).reshape(2, 3), "sum", {"axis": 0}, np.empty((0, 3))),
        ([-3, -5], np.arange(6.0).reshape(2, 3), "sum", {"axis": 0, "order": "F"}, np.empty((0, 3))),
        # the exact mean of integers whose sums leave the +/-2**53 window
        ([[0, 1, -1, 0, 0], [0, 0, 1, 1, 1]], _BEYOND_EXACT, "mean", {"size": (2, 2)}, _BEYOND_EXACT_MEANS),
        ([0, -1, 1, 0], _BEYOND_EXACT_ROWS, "mean", {"axis": 1}, [[2.0**62, 2.0**60], [0.0, 2.0**58]]),
    ],
    ids=[
        "per dimension",
        "per dimension with a size",
        "position per dimension",
        "skipped label sets no size",
        "skipped label checked against no size",
        "no value in a group",
        "label of every cell along an axis",
        "every label along an axis negative",
        "every label along an axis below -1 in fortran order",
        "exact mean per dimension",
        "exact mean along an axis",
    ],
)
def test_labels_of_more_dimensions(impl, group_idx, a, func, kwargs, desired):
    """A value whose label of any dimension is negative is in no group: its
    labels of the other dimensions set no size and are checked against none."""
    actual = impl.aggregate(np.array(group_idx), a, func, skip_negative_idx=True, **kwargs)
    np.testing.assert_array_equal(actual, desired)
    assert actual.shape == np.shape(desired)
    if "size" in kwargs and not has_position_result(func):
        # the reference takes labels of more dimensions with a size - it
        # answers the positions flat, the package per dimension
        np.testing.assert_array_equal(
            desired, aggregate_ref(np.array(group_idx), a, func=func, skip_negative_idx=True, **kwargs)
        )
    if "axis" in kwargs and np.ndim(group_idx) == 1:
        # (the reference knows no order of the memory)
        desired_along_axis = aggregate_ref_along_axis(
            np.array(group_idx), a, func=func, axis=kwargs["axis"], skip_negative_idx=True
        )
        np.testing.assert_array_equal(desired, desired_along_axis)


@not_purepy("the pure python backend knows no datetime64 or timedelta64 values")
@pytest.mark.parametrize("dtype", [None, np.uint8])
def test_temporal_fill_of_position(impl, dtype):
    """The fill of an absent group of a position is the caller's, and a fill
    no position can be is refused - whether rows are skipped or not.  An
    unsigned dtype holds no mark -1 of an absent group."""
    a = np.array(["2021-01-03", "2021-01-05", "2021-01-02"], dtype="datetime64[D]")
    actual = impl.aggregate(
        np.array([0, -1, 2]), a, "argmax", size=4, fill_value=7, skip_negative_idx=True, dtype=dtype
    )
    np.testing.assert_array_equal(actual, [0, 7, 2, 7])
    assert dtype is None or actual.dtype == dtype
    for group_idx in (np.array([0, 1, 2]), np.array([0, -1, 2])):
        with pytest.raises((TypeError, ValueError)):
            impl.aggregate(group_idx, a, "argmax", size=4, fill_value=a[0], skip_negative_idx=True)


@pytest.mark.parametrize(
    "labels, a, func, size, desired",
    [
        ([-1, -1], [2**62, 5], "mean", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "var", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "std", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "skew", 2, [np.nan, np.nan]),
        ([-1, 0, 0], [np.iinfo(np.int64).min, 5, 7], "var", None, [1.0]),
    ],
    ids=["mean of no row", "var of no row", "std of no row", "skew of no row", "var beside a skipped extreme"],
)
def test_integer_gates_see_rows_in_groups_alone(labels, a, func, size, desired):
    """The exactness gates of the mean, the variance and the standard
    deviation of integers start at a value in a group: no row in a group gives
    them nothing to refuse (asked many times, as a state left uninitialised
    would refuse at random), and a skipped extreme widens no span.  The
    skewness of no row is the fill as well."""
    for _ in range(50):
        actual = npg_numba.aggregate(np.array(labels), np.array(a), func, size=size, skip_negative_idx=True)
        np.testing.assert_allclose(actual, desired)


def _call_kernels(group_idx, a, dates):
    return (
        npg_numba.sum(group_idx, a, skip_negative_idx=True),
        npg_numba.argmax(group_idx, a, skip_negative_idx=True),
        npg_numba.cumsum(group_idx, a, fill_value=-7.0, skip_negative_idx=True),
        npg_numba.quantile(group_idx, a, 0.5, method="linear", skip_negative_idx=True),
        npg_numba.sort(group_idx, a, skip_negative_idx=True),
        npg_numba.max(group_idx, dates, skip_negative_idx=True),
        npg_numba.sum(group_idx[group_idx >= 0], a[group_idx >= 0]),
        npg_numba.nancummax(group_idx, a, skip_negative_idx=True),
        npg_numba.cummin(group_idx, dates, skip_negative_idx=True),
        npg_numba.cumprod(group_idx, a + 1, skip_negative_idx=True),
        npg_numba.nancumprod(group_idx, (a + 1).astype(np.int64), skip_negative_idx=True),
    )


def _call_kernel_refusing(group_idx, a, skip_negative_idx):
    return npg_numba.sum(group_idx, a, skip_negative_idx=skip_negative_idx)


# the kernels called by their name, and from a jitted caller, which skips the rows in the same compiled loop
@pytest.mark.parametrize(
    ("call_kernels", "call_kernel_refusing"),
    [
        pytest.param(_call_kernels, _call_kernel_refusing, id="by name"),
        pytest.param(nb.njit(_call_kernels), nb.njit(_call_kernel_refusing), id="jitted"),
    ],
)
def test_kernel_skips_negative_label(call_kernels, call_kernel_refusing):
    """A kernel refuses a negative label by default, and skips its row where asked - the rows left out are the
    ones of a negative label alone; no python on the way of a jitted caller."""
    group_idx = np.array([0, -1, 2, 0])
    a = np.array([1.0, 10.0, 2.0, 3.0])
    dates = np.array(["2021-01-03", "2021-01-09", "2021-01-02", "2021-01-05"], "datetime64[D]")
    (total, position, running, median, ordered, latest, kept, running_max, earliest, product, integer_product) = (
        call_kernels(group_idx, a, dates)
    )
    np.testing.assert_array_equal(total, [4.0, 0.0, 2.0])
    np.testing.assert_array_equal(total, kept)
    np.testing.assert_array_equal(position, [3, -1, 2])
    np.testing.assert_array_equal(running, [1, -7, 2, 4])
    np.testing.assert_array_equal(median[[0, 2]], [2.0, 2.0])
    # (the sort takes no fill: the skipped row keeps its value)
    np.testing.assert_array_equal(ordered, [1.0, 10.0, 2.0, 3.0])
    np.testing.assert_array_equal(latest[[0, 2]], np.array(["2021-01-05", "2021-01-02"], "datetime64[D]"))
    # the running extremes fill a skipped row as max and min fill a group of no row
    np.testing.assert_array_equal(running_max, [1.0, np.nan, 2.0, 3.0])
    np.testing.assert_array_equal(
        earliest, np.array(["2021-01-03", "NaT", "2021-01-02", "2021-01-03"], "datetime64[D]")
    )
    # the running products fill a skipped row with 1, as aggregate() does
    np.testing.assert_array_equal(product, [2.0, 1.0, 3.0, 8.0])
    np.testing.assert_array_equal(integer_product, [2, 1, 3, 8])
    assert len(call_kernel_refusing(np.array([-3, -5]), a[:2], True)) == 0
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        call_kernel_refusing(group_idx, a, False)


# the values of the parallel path: floats with skipped rows among them, integers
# of which whole chunks are skipped
_FLOATS, _SKIPPED_CHUNK = "floats", "integers with a skipped chunk"


@pytest.mark.mt
@pytest.mark.parametrize(
    "func",
    ["sum", "mean", "var", "std", "skew", "first", "last", "argmax", "median", "sort", "cumsum", "nunique", "topk"]
    + ["nansum", "nanmean", "nankurt", "nanfirst", "nanargmax", "nanlen"],
)
@pytest.mark.parametrize("values", [_FLOATS, _SKIPPED_CHUNK])
def test_skipped_rows_on_parallel_path(rng, func, values):
    """The chunks of the threads skip the rows the reference leaves out -
    whole chunks of them as well, whose states hold no value and widen no
    integer gate."""
    n = 400_000
    if values == _FLOATS:
        group_idx = rng.integers(-3, 50, n)
        a = rng.random(n)
        a[rng.random(n) < 0.05] = np.nan
    else:
        group_idx = rng.integers(0, 50, n)
        group_idx[: 3 * n // 4] = -1
        a = rng.integers(-1000, 1000, n)
        a[: 3 * n // 4] = np.iinfo(np.int64).min
    actual = npg_numba.aggregate(group_idx, a, func, skip_negative_idx=True)
    desired = aggregate_ref(group_idx, a, func=func, skip_negative_idx=True)
    if has_position_result(func):
        # the positions bit for bit
        np.testing.assert_array_equal(actual, desired)
    else:
        np.testing.assert_allclose(actual, desired)
