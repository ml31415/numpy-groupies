"""``skip_negative_idx``: a negative label refused, or its row skipped.

A skipped row is in no group, as if it had never been there - the yardstick
is the group loop of the reference, which leaves the row out of its groups
the same way.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy, uaggregate
from numpy_groupies.functions import answers_one_per_item, answers_position
from numpy_groupies.gathering import UAGGREGATE_SKIPS_NO_ROW
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.temporal import TEMPORAL_DATETIME_REJECTED, TEMPORAL_TIMEDELTA_REJECTED
from numpy_groupies.tests.helpers import assert_same_result, func_list, is_function_available, is_numba, is_purepy
from numpy_groupies.validation import NEGATIVE_INDICES

# the fill of the rows a function that answers per row skips
_ROW_FILL = -7.0


def _skip_unless(impl, func=None, axis=False):
    """Skip what the backend does not do: the function, or an axis and labels of more dimensions."""
    if isinstance(func, str) and not is_function_available(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    if axis and is_purepy(impl):
        pytest.skip("the pure python backend takes no axis and no labels of more dimensions")


def _fill_of(func):
    """The fill of the rows a function that answers per row skips, as the keywords of a call."""
    return {"fill_value": _ROW_FILL} if answers_one_per_item(func) else {}


def _is_refused_temporal(func, dtype):
    """What numpy refuses of temporal values - known, so that no other
    TypeError passes for a refusal."""
    refused = TEMPORAL_DATETIME_REJECTED if dtype.kind == "M" else TEMPORAL_TIMEDELTA_REJECTED
    return func.removeprefix("nan") in refused


def _temporal_row_fill(func, dtype):
    """The default fill of a skipped row of a temporal answer per row: a NaT
    for the sort, no duration for the running sum."""
    return np.array("NaT" if func == "sort" else 0, dtype)


def _call(impl, group_idx, a, func, **kwargs):
    if is_purepy(impl) and isinstance(a, np.ndarray):
        return impl.aggregate(np.asarray(group_idx).tolist(), a.tolist(), func, **kwargs)
    return impl.aggregate(group_idx, a, func, **kwargs)


# ---------------------------------------------------------------------------
# every function, against the reference about the rows that are left


@pytest.mark.parametrize("size", [7, None], ids=["size", "no size"])
@pytest.mark.parametrize("func", func_list)
def test_skipped_rows_are_in_no_group(impl, rng, func, size):
    """With no size, the largest label that is not negative sets it - not
    the one of a skipped row larger in magnitude."""
    _skip_unless(impl, func)
    group_idx = rng.integers(-3, 5, 80)
    # one label skipped and one not, whatever the draw
    group_idx[0], group_idx[-1] = -9, 4
    a = rng.random(80)
    a[rng.random(80) < 0.1] = np.nan
    # the default fill of a skipped row, and the caller's
    for kwargs in ({}, _fill_of(func)) if answers_one_per_item(func) else ({},):
        got = _call(impl, group_idx, a, func, size=size, skip_negative_idx=True, **kwargs)
        want = aggregate_ref(group_idx, a, func=func, size=size, skip_negative_idx=True, **kwargs)
        assert_same_result(got, want, func, atol=1e-12)


@pytest.mark.parametrize(
    "func",
    ["max", "nanmax", "argmax", "argmin", "nanargmax", "nanargmin", "first", "mean", "sort", "len", "cumsum", "median"],
)
@pytest.mark.parametrize("unit", ["datetime64[D]", "timedelta64[s]"])
@pytest.mark.parametrize("dtype", [None, np.dtype(np.int64)], ids=["temporal", "ticks"])
def test_skipped_rows_of_temporal_values(impl, skip_purepy, func, unit, dtype):
    """A skipped row of a temporal answer per row takes the default fill of
    the function - a NaT for the sort, no duration for the running sum - and
    the tick of it where the ticks are asked for: the one of the NaT, and not
    a zero (#254).  (The reference knows no mean of dates.)"""
    group_idx = np.array([0, -1, 1, 0, -2, 2, 1])
    # (the mean and the median of the group 0 leave a half of a tick, cut
    # towards zero by numpy and the package alike - #282)
    a = np.array([3, 5, np.iinfo(np.int64).min, 2, 7, 4, 9]).view(unit)
    if _is_refused_temporal(func, a.dtype):
        pytest.skip(f"{func} refuses {unit} values as numpy does")
    if func == "mean" and a.dtype.kind == "M":
        pytest.skip("the reference knows no mean of dates")
    if dtype is not None and not answers_one_per_item(func):
        pytest.skip("the reference writes no single date or duration into ticks")
    if dtype is not None and func == "sort":
        # the sort takes no dtype (#269): its ticks are the view of its answer
        with pytest.raises(TypeError):
            impl.aggregate(group_idx, a, func, skip_negative_idx=True, dtype=dtype)
        with pytest.raises(TypeError):
            aggregate_ref(group_idx, a, func=func, skip_negative_idx=True, dtype=dtype)
        return
    got = impl.aggregate(group_idx, a, func, skip_negative_idx=True, dtype=dtype)
    want = aggregate_ref(group_idx, a, func=func, skip_negative_idx=True, dtype=dtype)
    assert np.asarray(got).dtype == want.dtype
    np.testing.assert_array_equal(got, want)


# (no sort: it takes no dtype (#269))
@pytest.mark.parametrize("func", ["cumsum", "nancumsum", "cummax", "cummin", "nancummax", "nancummin"])
# (no bool: a value of the input is no flag, and #249 refuses that dtype for it)
@pytest.mark.parametrize("dtype", ["int64", "uint64", "int32", "float64", "another unit"])
def test_skipped_rows_of_temporal_values_in_a_dtype(impl, skip_purepy, func, dtype):
    """A temporal answer per row asked for in a dtype is the temporal answer
    as numpy casts it there - the skipped rows as well: the fill of them is
    read as a value of the input, the default one and the caller's, a number
    as a tick of the unit of the input (#254).  The numba backend answers what
    the numpy one answers, where that has the function, and the ticks are the
    ones of the reference, where it reads the fill the same way."""
    _skip_unless(impl, func)
    group_idx = np.array([0, -1, 1, 0, -2, 2, 1])
    for unit in ("datetime64[s]", "timedelta64[s]"):
        a = np.array([3, 5, np.iinfo(np.int64).min, 1, 7, 4, 9]).view(unit)
        if _is_refused_temporal(func, a.dtype):
            continue
        out_dtype = np.dtype(unit.replace("[s]", "[ms]") if dtype == "another unit" else dtype)
        # a date or a duration, in the unit of the values and in a finer one
        in_unit, in_ms = np.array(7).astype(unit)[()], np.array(7000).astype(unit.replace("[s]", "[ms]"))[()]
        fills = [{}, {"fill_value": 7}, {"fill_value": -3}, {"fill_value": in_unit}, {"fill_value": in_ms}]
        for fill in fills:
            if out_dtype.kind == "u" and fill.get("fill_value") == -3:
                # a negative tick is out of the range of an unsigned answer (#249)
                continue
            kwargs = {"skip_negative_idx": True, **fill}
            temporal = np.asarray(impl.aggregate(group_idx, a, func, **kwargs))
            got = np.asarray(impl.aggregate(group_idx, a, func, dtype=out_dtype, **kwargs))
            assert got.dtype == out_dtype
            np.testing.assert_array_equal(got, temporal.astype(out_dtype), err_msg=f"{unit} {fill}")
            if is_numba(impl) and is_function_available(npg_numpy, func):
                want = np.asarray(npg_numpy.aggregate(group_idx, a, func, dtype=out_dtype, **kwargs))
                np.testing.assert_array_equal(got, want, err_msg=f"numpy: {unit} {fill}")
            # the reference reads a fill in the dtype of the answer (#263), so
            # the ticks alone, and a fill in the unit of the values; it seeds the
            # running extremes of the nan forms with a date or a duration alone (#264)
            in_reference = out_dtype == np.int64 and fill.get("fill_value") is not in_ms
            if in_reference and (func not in ("nancummax", "nancummin") or fill.get("fill_value") is in_unit):
                want = aggregate_ref(group_idx, a, func=func, dtype=out_dtype, **kwargs)
                np.testing.assert_array_equal(got, want, err_msg=f"reference: {unit} {fill}")


# ---------------------------------------------------------------------------
# no row in a group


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
    answer per row fills every row: with the caller's fill, or for temporal
    values the default one of the function."""
    _skip_unless(impl, func)
    is_temporal = a.dtype.kind in "mM"
    if is_temporal and is_purepy(impl):
        pytest.skip("the pure python backend knows no temporal values")
    if is_temporal and _is_refused_temporal(func, a.dtype):
        pytest.skip(f"{func} refuses {a.dtype} values as numpy does")
    group_idx = np.array(labels)
    if answers_one_per_item(func):
        row_fill = a[0] if is_temporal else _ROW_FILL
        got = _call(impl, group_idx, a, func, fill_value=row_fill, skip_negative_idx=True)
        np.testing.assert_array_equal(got, np.full(2, row_fill).astype(np.asarray(got).dtype))
        if not is_temporal:
            want = aggregate_ref(group_idx, a, func=func, fill_value=row_fill, skip_negative_idx=True)
            assert_same_result(got, want, func)
        else:
            got = impl.aggregate(group_idx, a, func, skip_negative_idx=True)
            np.testing.assert_array_equal(got, np.full(2, _temporal_row_fill(func, a.dtype)))
        return
    assert len(_call(impl, group_idx, a, func, skip_negative_idx=True)) == 0
    got = _call(impl, group_idx, a, func, size=3, skip_negative_idx=True)
    if not is_temporal:
        assert_same_result(got, aggregate_ref(group_idx, a, func=func, size=3, skip_negative_idx=True), func)
        return
    # the reference fills a temporal group with a number: the yardstick is the
    # backend, whose one row in group 2 says the fill of the groups 0 and 1
    want = impl.aggregate(np.array([2]), a[:1], func, size=3)
    if func == "array":
        # (the groups of the collecting function compare as groups)
        assert_same_result(list(got)[:2], list(want)[:2], func)
    else:
        np.testing.assert_array_equal(np.asarray(got)[:2], np.asarray(want)[:2])


# ---------------------------------------------------------------------------
# what is refused


@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1], "kwargs": {}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, -1, 1], "kwargs": {"skip_negative_idx": False}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, 5, -1], "kwargs": {"size": 3, "skip_negative_idx": True}, "error": "too large"},
        {"group_idx": [[0, 1], [-1, 0]], "kwargs": {"axis": 1}, "error": NEGATIVE_INDICES, "axis": True},
        {
            "group_idx": [0, -1, 1],
            "kwargs": {"skip_negative_idx": True},
            "error": re.escape(UAGGREGATE_SKIPS_NO_ROW),
            "call": "uaggregate",
        },
    ],
    ids=["by default", "asked to", "size too small", "label of a cell along an axis", "uaggregate"],
)
def test_refused(impl, case):
    """A negative label is refused unless skipped - along an axis it would be
    a group of the row before; a skip leaves the refusal of a label beyond the
    size as it is; uaggregate answers every item by its group, which a
    skipped one has none of."""
    _skip_unless(impl, axis=case.get("axis", False))
    group_idx = np.array(case["group_idx"])
    a = np.arange(float(group_idx.size)).reshape(group_idx.shape)
    # uaggregate is the package's own, bound to the backend it picks - its refusal is the same for every one
    call = uaggregate if case.get("call") == "uaggregate" else impl.aggregate
    with pytest.raises(ValueError, match=case["error"]):
        call(group_idx, a, func="sum", **case["kwargs"])


# ---------------------------------------------------------------------------
# the forms of the input and of the answer


@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1, 0], "a": 1, "func": "sum", "want": [2, 1]},
        {
            "group_idx": np.array([0, 2, 1, 2], np.uint32),
            "a": [1.0, 2.0, 3.0, 4.0],
            "func": "sum",
            "skip": (False, True),
            "want": [1, 3, 6],
        },
        {"group_idx": [0, -1, 1, 0], "a": np.array(["b", "zz", "a", "a"]), "func": "max", "want": ["b", "a"]},
        {"group_idx": [0, -1, 1, 0], "a": np.array(["b", "zz", "a", "a"]), "func": "sort", "want": ["a", "", "a", "b"]},
        {
            "group_idx": [0, -1, 1, 0, -2],
            "a": [1.0, 10.0, 2.0, 3.0, 20.0],
            "func": lambda v: np.sum(v) * 2,
            "want": [8, 4],
        },
        # a position is an integer: in the narrower integer dtype asked for, a float dtype is refused (#249)
        {"group_idx": [0, -1, 0], "a": [1.0, 9.0, 3.0], "func": "argmax", "dtype": np.int32, "want": [2]},
        # float64 rounds 2**62 + 513 to 2**62 + 1024: a mean of the rounded values says 512
        {"group_idx": [0, 0, -1], "a": [2**62 + 513, -(2**62), 5], "func": "mean", "want": [256.5]},
        {"group_idx": [0, -1, 1], "a": [1.0, 2.0, 3.0], "func": "sum", "out": True, "want": [1.0, 3.0]},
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
    ],
)
def test_forms_of_input(impl, case):
    """A single value, unsigned labels (nothing to skip, skipping or not),
    strings, a callable, a position in a narrow integer dtype, the exact mean of
    integers float64 cannot hold, an array of the caller - the labels given as
    a list where not said otherwise."""
    a = case["a"] if np.isscalar(case["a"]) else np.asarray(case["a"])
    kwargs = {"dtype": case["dtype"]} if "dtype" in case else {}
    if case.get("out"):
        if not is_numba(impl):
            pytest.skip("only the numba backend writes into an array of the caller")
        kwargs["out"] = np.empty(len(case["want"]))
    for skip_negative_idx in case.get("skip", (True,)):
        got = _call(impl, case["group_idx"], a, case["func"], skip_negative_idx=skip_negative_idx, **kwargs)
        assert list(got) == case["want"]
        if case.get("out"):
            assert got is kwargs["out"]


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    ("func", "fill_value"),
    # (the cumsum answers per row, and fills the skipped rows)
    [("sum", 3), ("max", 3), ("cumsum", _ROW_FILL), ("argmax", 3), ("argmax", True)],
)
@pytest.mark.parametrize(("shape", "axis"), [((5, 6), 0), ((5, 6), 1), ((6,), 0), ((6,), -1)])
def test_skipped_labels_along_axis(impl, rng, func, fill_value, shape, axis, order):
    """The rows skipped along an axis, in either order of the memory.  Group 3
    has no row, and its fill is a position in the values - of the positions an
    int and a bool equal to one (#241)."""
    _skip_unless(impl, func, axis=True)
    a = rng.random(shape)
    group_idx = rng.integers(-2, 3, a.shape[axis])
    group_idx[0], group_idx[-1] = -1, 2
    got = impl.aggregate(
        group_idx, a, func, axis=axis, size=4, order=order, skip_negative_idx=True, fill_value=fill_value
    )
    want = aggregate_ref_along_axis(
        group_idx, a, func=func, axis=axis, size=4, skip_negative_idx=True, fill_value=fill_value
    )
    np.testing.assert_allclose(got, want)


# the values of the positions in an unsigned dtype: numbers, and dates that
# the temporal operation answers
_POSITIONED = {
    "floats": np.array([3.0, 1.0, 2.0, 5.0, 4.0, np.nan]),
    "dates": np.array(["2020-01-04", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-05", "NaT"], "datetime64[D]"),
}


@pytest.mark.parametrize("func", ["argmax", "argmin", "nanargmax", "nanargmin"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
@pytest.mark.parametrize("fill", ["7", "largest"])
@pytest.mark.parametrize("skipped", [True, False], ids=["skipped", "none skipped"])
@pytest.mark.parametrize("values", list(_POSITIONED))
@pytest.mark.parametrize("axis", [None, 1], ids=["flat", "axis"])
def test_positions_in_an_unsigned_dtype(impl, func, dtype, fill, skipped, values, axis):
    """The positions of an arg reduction in an unsigned dtype, where groups 1
    and 2 hold no row: no unsigned dtype holds the mark of an absent group
    the operation is asked with where rows are skipped or the positions are
    unraveled along an axis, and the numpy backend used to refuse the call
    with an OverflowError (#313).  The fill is written after the positions
    are found, so that the largest of the dtype is held as well, beyond the
    int64 in uint64."""
    group_idx = np.array([0, 0, 3, -1 if skipped else 3, 3, 0])
    a = _POSITIONED[values]
    fill_value = 7 if fill == "7" else int(np.iinfo(dtype).max)
    kwargs = {"func": func, "fill_value": fill_value, "dtype": dtype, "size": 4, "skip_negative_idx": skipped}
    if values == "dates" and is_purepy(impl):
        pytest.skip("the pure python backend takes no dates")
    if is_numba(impl) and fill_value > np.iinfo(np.int64).max:
        pytest.skip("numba refuses a fill beyond int64 after one of the same call within it (#317)")
    if axis is None:
        got = _call(impl, group_idx, a, **kwargs)
        want = aggregate_ref(group_idx, a, **kwargs)
    else:
        _skip_unless(impl, axis=True)
        if is_numba(impl):
            pytest.skip("numba writes the mark of an absent group into the unsigned answer along an axis (#315)")
        a = np.stack([a, a[::-1]])
        got = impl.aggregate(group_idx, a, axis=axis, **kwargs)
        want = aggregate_ref_along_axis(group_idx, a, axis=axis, **kwargs)
    np.testing.assert_array_equal(got, want)
    if not is_purepy(impl):
        assert got.dtype == want.dtype == dtype


_FIVE = np.array([1.0, 2.0, 4.0, 8.0, 16.0])


@pytest.mark.parametrize(
    "group_idx, a, func, kwargs, want",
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
    ],
)
def test_labels_of_more_dimensions(impl, group_idx, a, func, kwargs, want):
    """A value whose label of any dimension is negative is in no group: its
    labels of the other dimensions set no size and are checked against none."""
    _skip_unless(impl, axis=True)
    got = impl.aggregate(np.array(group_idx), a, func, skip_negative_idx=True, **kwargs)
    np.testing.assert_array_equal(got, want)
    assert got.shape == np.shape(want)
    if "size" in kwargs and not answers_position(func):
        # the reference takes labels of more dimensions with a size - it
        # answers the positions flat, the package per dimension
        np.testing.assert_array_equal(
            want, aggregate_ref(np.array(group_idx), a, func=func, skip_negative_idx=True, **kwargs)
        )
    if "axis" in kwargs and np.ndim(group_idx) == 1:
        # (the reference knows no order of the memory)
        want_ref = aggregate_ref_along_axis(
            np.array(group_idx), a, func=func, axis=kwargs["axis"], skip_negative_idx=True
        )
        np.testing.assert_array_equal(want, want_ref)


def test_temporal_fill_of_position(impl, skip_purepy):
    """The fill of an absent group of a position is the caller's, and a fill
    no position can be is refused - whether rows are skipped or not."""
    a = np.array(["2021-01-03", "2021-01-05", "2021-01-02"], dtype="datetime64[D]")
    got = impl.aggregate(np.array([0, -1, 2]), a, "argmax", size=4, fill_value=7, skip_negative_idx=True)
    np.testing.assert_array_equal(got, [0, 7, 2, 7])
    for group_idx in (np.array([0, 1, 2]), np.array([0, -1, 2])):
        with pytest.raises((TypeError, ValueError)):
            impl.aggregate(group_idx, a, "argmax", size=4, fill_value=a[0], skip_negative_idx=True)


# ---------------------------------------------------------------------------
# the numba backend: its integer gates, its kernels called by their name, its threads


@pytest.mark.parametrize(
    "labels, a, func, size, want",
    [
        ([-1, -1], [2**62, 5], "mean", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "var", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "std", 2, [np.nan, np.nan]),
        ([-1, -1], [2**62, 5], "skew", 2, [np.nan, np.nan]),
        ([-1, 0, 0], [np.iinfo(np.int64).min, 5, 7], "var", None, [1.0]),
    ],
    ids=["mean of no row", "var of no row", "std of no row", "skew of no row", "var beside a skipped extreme"],
)
def test_integer_gates_see_rows_in_groups_alone(labels, a, func, size, want):
    """The exactness gates of the integer averages start at a value in a
    group: no row in a group gives them nothing to refuse (asked many times,
    as a state left uninitialised would refuse at random), and a skipped
    extreme widens no span."""
    for _ in range(50):
        got = npg_numba.aggregate(np.array(labels), np.array(a), func, size=size, skip_negative_idx=True)
        np.testing.assert_allclose(got, want)


def test_kernel_called_by_name():
    """A kernel called by its name refuses a negative label by default, and
    skips its row where asked."""
    group_idx = np.array([0, -1, 2, 0])
    a = np.array([1.0, 10.0, 2.0, 3.0])
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        npg_numba.sum(group_idx, a)
    np.testing.assert_array_equal(npg_numba.sum(group_idx, a, skip_negative_idx=True), [4.0, 0.0, 2.0])
    np.testing.assert_array_equal(npg_numba.argmax(group_idx, a, skip_negative_idx=True), [3, -1, 2])
    np.testing.assert_array_equal(
        npg_numba.cumsum(group_idx, a, fill_value=-7.0, skip_negative_idx=True), [1, -7, 2, 4]
    )
    np.testing.assert_array_equal(npg_numba.quantile(group_idx, a, 0.5, skip_negative_idx=True)[[0, 2]], [2.0, 2.0])
    dates = np.array(["2021-01-03", "2021-01-09", "2021-01-02", "2021-01-05"], "datetime64[D]")
    got = npg_numba.max(group_idx, dates, skip_negative_idx=True)
    np.testing.assert_array_equal(got[[0, 2]], np.array(["2021-01-05", "2021-01-02"], "datetime64[D]"))
    assert len(npg_numba.sum(np.array([-3, -5]), a[:2], skip_negative_idx=True)) == 0


@nb.njit
def _jitted_kernels(group_idx, a, dates):
    return (
        npg_numba.sum(group_idx, a, skip_negative_idx=True),
        npg_numba.quantile(group_idx, a, 0.5, method="linear", skip_negative_idx=True),
        npg_numba.sort(group_idx, a, fill_value=-7.0, skip_negative_idx=True),
        npg_numba.max(group_idx, dates, skip_negative_idx=True),
        npg_numba.sum(group_idx[group_idx >= 0], a[group_idx >= 0]),
    )


@nb.njit
def _jitted_kernel_refusing(group_idx, a, skip_negative_idx):
    return npg_numba.sum(group_idx, a, skip_negative_idx=skip_negative_idx)


def test_jitted_kernel_skips_negative_label():
    """A jitted caller of a kernel skips the rows of a negative label in the
    same compiled loop - no python on the way."""
    group_idx = np.array([0, -1, 2, 0])
    a = np.array([1.0, 10.0, 2.0, 3.0])
    dates = np.array(["2021-01-03", "2021-01-09", "2021-01-02", "2021-01-05"], "datetime64[D]")
    total, median, ordered, latest, kept = _jitted_kernels(group_idx, a, dates)
    np.testing.assert_array_equal(total, [4.0, 0.0, 2.0])
    np.testing.assert_array_equal(total, kept)
    np.testing.assert_array_equal(median[[0, 2]], [2.0, 2.0])
    np.testing.assert_array_equal(ordered, [1.0, -7.0, 2.0, 3.0])
    np.testing.assert_array_equal(latest[[0, 2]], np.array(["2021-01-05", "2021-01-02"], "datetime64[D]"))
    assert len(_jitted_kernel_refusing(np.array([-3, -5]), a[:2], True)) == 0
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        _jitted_kernel_refusing(group_idx, a, False)


@pytest.mark.mt
@pytest.mark.parametrize(
    "func",
    ["sum", "mean", "var", "std", "first", "last", "argmax", "median", "sort", "cumsum", "nunique", "topk"]
    + ["nansum", "nanmean", "nanfirst", "nanargmax", "nanlen"],
)
@pytest.mark.parametrize("values", ["floats", "integers with a skipped chunk"])
def test_skipped_rows_on_parallel_path(rng, func, values):
    """The chunks of the threads skip the rows the reference leaves out -
    whole chunks of them as well, whose states hold no value and widen no
    integer gate."""
    n = 400_000
    if values == "floats":
        group_idx = rng.integers(-3, 50, n)
        a = rng.random(n)
        a[rng.random(n) < 0.05] = np.nan
    else:
        group_idx = rng.integers(0, 50, n)
        group_idx[: 3 * n // 4] = -1
        a = rng.integers(-1000, 1000, n)
        a[: 3 * n // 4] = np.iinfo(np.int64).min
    got = npg_numba.aggregate(group_idx, a, func, skip_negative_idx=True)
    want = aggregate_ref(group_idx, a, func=func, skip_negative_idx=True)
    if answers_position(func):
        # the positions bit for bit
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want)
