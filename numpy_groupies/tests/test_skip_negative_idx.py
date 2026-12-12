"""``skip_negative_idx``: a negative label refused, or its row skipped.

A skipped row is in no group, as if it had never been there - the yardstick
is the group loop of the reference asked about the rows that are left, with
the positions of the arg reductions counted in the input and the rows of an
answer per row filled.
"""

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.functions import answers_one_per_item, answers_position
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_same_result, func_list, impl_name, is_numba, is_purepy, is_supported
from numpy_groupies.validation import NEGATIVE_INDICES

# the fill of the rows a function that answers per row skips
_ROW_FILL = -7.0


def _skip_unless(impl, func=None, axis=False):
    """Skip what the backend does not do: the function, or an axis and labels of more dimensions."""
    if func is not None and isinstance(func, str) and not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    if axis and is_purepy(impl):
        pytest.skip("the pure python backend takes no axis and no labels of more dimensions")


def _fill_of(func):
    """The fill of the rows a function that answers per row skips, as the keywords of a call."""
    return {"fill_value": _ROW_FILL} if answers_one_per_item(func) else {}


def _call(impl, group_idx, a, func, **kwargs):
    if is_purepy(impl) and isinstance(a, np.ndarray):
        return impl.aggregate(np.asarray(group_idx).tolist(), a.tolist(), func, **kwargs)
    return impl.aggregate(group_idx, a, func, **kwargs)


def _given_back(want, keep, func, row_fill):
    """The answer about the rows that are in a group, given the rows of the
    input back: a position counted in the input, the fill for a skipped row of
    an answer per row."""
    if answers_position(func):
        want = np.asarray(want)
        found = want >= 0
        want[found] = np.flatnonzero(keep)[want[found]]
    elif answers_one_per_item(func):
        full = np.full(len(keep), row_fill, dtype=np.asarray(want).dtype)
        full[keep] = want
        want = full
    return want


# ---------------------------------------------------------------------------
# every function, against the reference about the rows that are left


@pytest.mark.parametrize("size", [7, None], ids=["size", "no size"])
@pytest.mark.parametrize("func", func_list)
def test_skipped_rows_are_in_no_group(impl, rng, func, size):
    """With no size, the largest label that is not negative sets it."""
    _skip_unless(impl, func)
    group_idx = rng.integers(-3, 5, 80)
    # one label skipped and one not, whatever the draw
    group_idx[0], group_idx[-1] = -1, 4
    a = rng.random(80)
    a[rng.random(80) < 0.1] = np.nan
    keep = group_idx >= 0
    got = _call(impl, group_idx, a, func, size=size, skip_negative_idx=True, **_fill_of(func))
    want = aggregate_ref(group_idx[keep], a[keep], func=func, size=size, **_fill_of(func))
    assert_same_result(got, _given_back(want, keep, func, _ROW_FILL), func, atol=1e-12)


@pytest.mark.parametrize(
    "func", ["max", "nanmax", "argmax", "nanargmin", "first", "mean", "sort", "len", "cumsum", "median"]
)
@pytest.mark.parametrize("unit", ["datetime64[D]", "timedelta64[s]"])
def test_skipped_rows_of_temporal_values(impl, skip_purepy, func, unit):
    """A skipped row of a temporal answer per row takes the default fill of
    the function - a NaT for the sort, no duration for the running sum."""
    group_idx = np.array([0, -1, 1, 0, -2, 2, 1])
    a = np.array([3, 5, np.iinfo(np.int64).min, 2, 7, 4, 9]).view(unit)
    keep = group_idx >= 0
    try:
        want = npg_numpy.aggregate(group_idx[keep], a[keep], func)
    except TypeError:
        pytest.skip(f"{func} refuses {unit} values as numpy does")
    got = impl.aggregate(group_idx, a, func, skip_negative_idx=True)
    row_fill = np.array("NaT" if func == "sort" else 0, a.dtype) if answers_one_per_item(func) else None
    np.testing.assert_array_equal(got, _given_back(want, keep, func, row_fill))


# ---------------------------------------------------------------------------
# no row in a group


@pytest.mark.parametrize(
    "func", ["sum", "max", "argmax", "first", "median", "mean", "var", "sort", "cumsum", "array", "topk", "len"]
)
@pytest.mark.parametrize(
    "a",
    [
        np.array([1.5, 2.5]),
        np.array([2**62, 5]),
        np.array([3, 1], dtype="timedelta64[s]"),
        np.array(["2021-01-03", "NaT"], dtype="datetime64[D]"),
    ],
    ids=["floats", "integers", "durations", "dates"],
)
@pytest.mark.parametrize("labels", [[-1, -2], [-3, -5]], ids=["largest -1", "largest below -1"])
def test_every_label_negative(impl, func, a, labels):
    """No group without a size, the fill of every absent group with one - of
    the dtype the values say - and the fill of every row of an answer per row
    (a value of the kind of temporal values, which no number is)."""
    _skip_unless(impl, func)
    if a.dtype.kind in "mM" and impl_name(impl) == "purepy":
        pytest.skip("the pure python backend knows no temporal values")
    row_fill = a[0] if a.dtype.kind in "mM" else _ROW_FILL
    kwargs = {"fill_value": row_fill} if answers_one_per_item(func) else {}
    try:
        want = impl.aggregate(np.array([0, 0]), a, func, size=3, **kwargs)
    except TypeError:
        pytest.skip(f"{func} refuses {a.dtype} values")
    group_idx = np.array(labels)
    got = _call(impl, group_idx, a, func, skip_negative_idx=True, **kwargs)
    if answers_one_per_item(func):
        np.testing.assert_array_equal(got, np.full(2, row_fill).astype(np.asarray(got).dtype))
        return
    assert len(got) == 0
    got = _call(impl, group_idx, a, func, size=3, skip_negative_idx=True, **kwargs)
    if a.dtype.kind in "mM" and func != "array":
        # (no tolerance for a date - the groups of the collecting function compare as groups)
        np.testing.assert_array_equal(np.asarray(got)[1:], np.asarray(want)[1:])
    else:
        assert_same_result(list(got)[1:], list(want)[1:], func)


# ---------------------------------------------------------------------------
# what is refused


@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1], "kwargs": {}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, -1, 1], "kwargs": {"skip_negative_idx": False}, "error": NEGATIVE_INDICES},
        {"group_idx": [0, 5, -1], "kwargs": {"size": 3, "skip_negative_idx": True}, "error": "too large"},
        {"group_idx": [[0, 1], [-1, 0]], "kwargs": {"axis": 1}, "error": NEGATIVE_INDICES, "axis": True},
        {"group_idx": [0, -1, 1], "kwargs": {"skip_negative_idx": True}, "error": "uaggregate", "call": "uaggregate"},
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
    a = np.arange(float(group_idx.size)).reshape(group_idx.shape) if group_idx.ndim > 1 else np.arange(3.0)
    call = getattr(impl, case.get("call", "aggregate"))
    with pytest.raises(ValueError, match=case["error"]):
        call(group_idx, a, func="sum", **case["kwargs"])


# ---------------------------------------------------------------------------
# the forms of the input and of the answer


@pytest.mark.parametrize(
    "case",
    [
        {"group_idx": [0, -1, 1, 0], "a": 1, "func": "sum", "want": [2, 1]},
        {"group_idx": np.array([0, 2, 1, 2], np.uint32), "a": [1.0, 2.0, 3.0, 4.0], "func": "sum", "want": [1, 3, 6]},
        {"group_idx": [0, -1, 1, 0], "a": np.array(["b", "zz", "a", "a"]), "func": "max", "want": ["b", "a"]},
        {"group_idx": [0, -1, 1, 0], "a": np.array(["b", "zz", "a", "a"]), "func": "sort", "want": ["a", "", "a", "b"]},
        {
            "group_idx": [0, -1, 1, 0, -2],
            "a": [1.0, 10.0, 2.0, 3.0, 20.0],
            "func": lambda v: np.sum(v) * 2,
            "want": [8, 4],
        },
        {"group_idx": [0, -1, 0], "a": [1.0, 9.0, 3.0], "func": "argmax", "dtype": float, "want": [2.0]},
        {"group_idx": [0, 0, -1], "a": [2**62, 2**62 + 2, 5], "func": "mean", "want": [float(2**62 + 1)]},
        {"group_idx": [0, -1, 1], "a": [1.0, 2.0, 3.0], "func": "sum", "out": True, "want": [1.0, 3.0]},
    ],
    ids=[
        "scalar",
        "unsigned labels",
        "strings",
        "sort of strings",
        "callable",
        "position as float",
        "exact mean",
        "out",
    ],
)
def test_forms_of_input(impl, case):
    """A single value, unsigned labels (nothing to skip), strings, a callable,
    a position in a float dtype, the exact mean of integers beyond float64 of
    labels given as a list, an array of the caller."""
    if "dtype" in case and is_purepy(impl):
        pytest.skip("the pure python backend takes no dtype")
    a = case["a"] if np.isscalar(case["a"]) else np.asarray(case["a"])
    kwargs = {"dtype": case["dtype"]} if "dtype" in case else {}
    if case.get("out"):
        if not is_numba(impl):
            pytest.skip("only the numba backend writes into an array of the caller")
        kwargs["out"] = np.empty(len(case["want"]))
    got = _call(impl, case["group_idx"], a, case["func"], skip_negative_idx=True, **kwargs)
    assert list(got) == case["want"]
    if case.get("out"):
        assert got is kwargs["out"]


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("func", ["sum", "argmax", "cumsum", "max"])
@pytest.mark.parametrize("axis", [0, 1])
def test_skipped_labels_along_axis(impl, rng, func, axis, order):
    _skip_unless(impl, func, axis=True)
    a = rng.random((5, 6))
    group_idx = rng.integers(-2, 3, a.shape[axis])
    group_idx[0], group_idx[-1] = -1, 2
    keep = group_idx >= 0
    kwargs = dict(axis=axis, size=3, order=order, **_fill_of(func))
    got = impl.aggregate(group_idx, a, func, skip_negative_idx=True, **kwargs)
    want = npg_numpy.aggregate(group_idx[keep], np.compress(keep, a, axis=axis), func, **kwargs)
    if answers_position(func):
        want = np.where(want >= 0, np.flatnonzero(keep)[np.maximum(want, 0)], want)
    elif answers_one_per_item(func):
        full = np.full(a.shape, _ROW_FILL)
        index = [slice(None)] * a.ndim
        index[axis] = keep
        full[tuple(index)] = want
        want = full
    np.testing.assert_allclose(got, want)


def test_labels_of_more_dimensions(impl):
    """A value whose label of any dimension is negative is in no group: its
    labels set no size and are checked against none - along an axis, the
    cells of a negative label of every cell, and no group of every label negative."""
    _skip_unless(impl, axis=True)
    group_idx = np.array([[0, 1, -1, 1, 0], [0, 0, 1, -1, 1]])
    a = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, "sum", skip_negative_idx=True), [[1.0, 16.0], [2.0, 0.0]]
    )
    got = impl.aggregate(group_idx, a, "argmax", size=(2, 2), skip_negative_idx=True)
    np.testing.assert_array_equal(got, [[0, 4], [1, -1]])
    got = impl.aggregate(np.array([[7, 0], [-1, 1]]), a[:2], "sum", size=(3, 2), skip_negative_idx=True)
    np.testing.assert_array_equal(got, [[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    assert impl.aggregate(np.array([[0, -1], [-1, 1]]), a[:2], "sum", skip_negative_idx=True).size == 0
    cells = np.array([[0, -1, 1, 0], [1, 1, -1, 0]])
    got = impl.aggregate(cells, np.arange(8.0).reshape(2, 4), "sum", axis=1, skip_negative_idx=True)
    np.testing.assert_array_equal(got, [[3.0, 2.0], [7.0, 9.0]])
    for order in ("C", "F"):
        got = impl.aggregate(
            np.array([-1, -2]), np.arange(6.0).reshape(2, 3), "sum", axis=0, order=order, skip_negative_idx=True
        )
        assert got.shape == (0, 3)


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
        ([-1, -1], [2**62, 5], "skew", 2, [np.nan, np.nan]),
        ([-1, 0, 0], [np.iinfo(np.int64).min, 5, 7], "var", None, [1.0]),
    ],
    ids=["mean of no row", "var of no row", "skew of no row", "var beside a skipped extreme"],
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
    ["sum", "mean", "var", "first", "last", "argmax", "median", "sort", "cumsum", "nunique", "topk"]
    + ["nansum", "nanmean", "nanfirst", "nanargmax", "nanlen"],
)
@pytest.mark.parametrize("values", ["floats", "integers with a skipped chunk"])
def test_skipped_rows_on_parallel_path(rng, func, values):
    """The chunks of the threads skip the rows the sequential loop skips -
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
    want = npg_numpy.aggregate(group_idx, a, func, skip_negative_idx=True)
    if answers_position(func):
        # the positions bit for bit
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want)
