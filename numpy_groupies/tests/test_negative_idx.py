"""``negative_idx``: a negative label refused, or its row skipped.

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
from numpy_groupies.tests.helpers import assert_same_result, func_list, is_purepy, is_supported
from numpy_groupies.validation import NEGATIVE_INDICES

# the fill of the rows a function that answers per row skips
_ROW_FILL = -7.0


def _labels_and_values(rng, n=80):
    """Labels with negative ones among them, and values with nans."""
    group_idx = rng.integers(-3, 5, n)
    # one label skipped and one not, whatever the draw
    group_idx[0] = -1
    group_idx[-1] = 2
    a = rng.random(n)
    a[rng.random(n) < 0.1] = np.nan
    return group_idx, a


def _without_skipped_rows(func, group_idx, a, size, fill_value):
    """The answer of the reference about the rows that are in a group, given
    the rows of the input back."""
    keep = group_idx >= 0
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    want = aggregate_ref(group_idx[keep], a[keep], func=func, size=size, **kwargs)
    if answers_position(func):
        want = np.asarray(want)
        found = want >= 0
        want[found] = np.flatnonzero(keep)[want[found]]
    elif answers_one_per_item(func):
        full = np.full(len(group_idx), fill_value, dtype=np.asarray(want).dtype)
        full[keep] = want
        want = full
    return want


def _call(impl, group_idx, a, func, **kwargs):
    if is_purepy(impl):
        return impl.aggregate(group_idx.tolist(), a.tolist(), func, **kwargs)
    return impl.aggregate(group_idx, a, func, **kwargs)


@pytest.mark.parametrize("func", func_list)
def test_skipped_rows_are_in_no_group(impl, rng, func):
    if not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    group_idx, a = _labels_and_values(rng)
    fill_value = _ROW_FILL if answers_one_per_item(func) else None
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    got = _call(impl, group_idx, a, func, size=7, negative_idx="skip", **kwargs)
    want = _without_skipped_rows(func, group_idx, a, 7, fill_value)
    assert_same_result(got, want, func, atol=1e-12)


@pytest.mark.parametrize("func", ["sum", "max", "argmin", "first", "median", "cumsum", "sort", "array"])
def test_size_counts_labels_that_are_not_negative(impl, func):
    if not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    group_idx = np.array([1, -1, 0, -4, 1])
    a = np.array([1.0, 10.0, 2.0, 20.0, 3.0])
    fill_value = _ROW_FILL if answers_one_per_item(func) else None
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    got = _call(impl, group_idx, a, func, negative_idx="skip", **kwargs)
    want = _without_skipped_rows(func, group_idx, a, None, fill_value)
    assert_same_result(got, want, func)


def test_negative_label_is_refused_by_default(impl):
    group_idx = np.array([0, -1, 1])
    a = np.array([1.0, 2.0, 3.0])
    for kwargs in ({}, {"negative_idx": "raise"}):
        with pytest.raises(ValueError, match=NEGATIVE_INDICES):
            _call(impl, group_idx, a, "sum", **kwargs)


def test_negative_idx_is_raise_or_skip(impl):
    with pytest.raises(ValueError, match="negative_idx must be one of"):
        _call(impl, np.array([0, 1]), np.array([1.0, 2.0]), "sum", negative_idx="drop")


@pytest.mark.parametrize("func", ["sum", "max", "argmax", "first", "median", "sort", "cumsum", "array", "topk"])
@pytest.mark.parametrize("labels", [[-1, -2], [-3, -5]], ids=["largest -1", "largest below -1"])
def test_every_label_negative_leaves_every_group_absent(impl, func, labels):
    if not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    group_idx = np.array(labels)
    a = np.array([1.0, 2.0])
    fill_value = _ROW_FILL if answers_one_per_item(func) else None
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    got = _call(impl, group_idx, a, func, negative_idx="skip", **kwargs)
    if answers_one_per_item(func):
        assert list(got) == [_ROW_FILL, _ROW_FILL]
        return
    assert len(got) == 0
    got = _call(impl, group_idx, a, func, size=3, negative_idx="skip", **kwargs)
    # every group absent: the fill of each, as the reference fills an absent one
    want = aggregate_ref(np.array([0]), np.array([1.0]), func=func, size=3, **kwargs)
    assert len(got) == 3
    assert_same_result(list(got)[1:], list(want)[1:], func)


def test_size_too_small_is_refused_with_skip(impl):
    """A skipped negative label leaves the refusal of a label beyond the size as it is."""
    with pytest.raises(ValueError, match="too large"):
        _call(impl, np.array([0, 5, -1]), np.array([1.0, 2.0, 3.0]), "sum", size=3, negative_idx="skip")


def test_unsigned_labels_have_nothing_to_skip(impl):
    group_idx = np.array([0, 2, 1, 2], dtype=np.uint32)
    a = np.array([1.0, 2.0, 3.0, 4.0])
    for negative_idx in ("raise", "skip"):
        assert list(_call(impl, group_idx, a, "sum", negative_idx=negative_idx)) == [1.0, 3.0, 6.0]


def test_row_of_labels_per_dimension_is_skipped_where_any_is_negative(impl):
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no labels of more dimensions")
    group_idx = np.array([[0, 1, -1, 1, 0], [0, 0, 1, -1, 1]])
    a = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    got = impl.aggregate(group_idx, a, "sum", negative_idx="skip")
    np.testing.assert_array_equal(got, [[1.0, 16.0], [2.0, 0.0]])
    got = impl.aggregate(group_idx, a, "argmax", size=(2, 2), negative_idx="skip")
    np.testing.assert_array_equal(got, [[0, 4], [1, -1]])


@pytest.mark.parametrize("func", ["sum", "argmax", "cumsum", "max"])
@pytest.mark.parametrize("axis", [0, 1])
def test_skipped_labels_along_axis(impl, rng, func, axis):
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no axis")
    if not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    a = rng.random((5, 6))
    group_idx = rng.integers(-2, 3, a.shape[axis])
    # one label skipped and one not, whatever the draw
    group_idx[0] = -1
    group_idx[-1] = 2
    keep = group_idx >= 0
    fill_value = _ROW_FILL if answers_one_per_item(func) else None
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    got = impl.aggregate(group_idx, a, func, axis=axis, size=3, negative_idx="skip", **kwargs)
    want = npg_numpy.aggregate(group_idx[keep], np.compress(keep, a, axis=axis), func, axis=axis, size=3, **kwargs)
    if answers_position(func):
        want = np.where(want >= 0, np.flatnonzero(keep)[np.maximum(want, 0)], want)
    elif answers_one_per_item(func):
        full = np.full(a.shape, fill_value)
        index = [slice(None)] * a.ndim
        index[axis] = keep
        full[tuple(index)] = want
        want = full
    np.testing.assert_allclose(got, want)


def test_labels_of_every_cell_along_axis(impl):
    """A label per cell, broadcast to the values: the cells of a negative one are skipped."""
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no axis")
    a = np.arange(8.0).reshape(2, 4)
    group_idx = np.array([[0, -1, 1, 0], [1, 1, -1, 0]])
    got = impl.aggregate(group_idx, a, "sum", axis=1, negative_idx="skip")
    np.testing.assert_array_equal(got, [[3.0, 2.0], [7.0, 9.0]])


def test_temporal_position_keeps_fill_of_caller(impl, skip_purepy):
    """The fill of an absent group of a position is the caller's, also where rows were skipped."""
    group_idx = np.array([0, -1, 2])
    a = np.array(["2021-01-03", "2021-01-05", "2021-01-02"], "datetime64[D]")
    got = impl.aggregate(group_idx, a, "argmax", size=4, fill_value=7, negative_idx="skip")
    np.testing.assert_array_equal(got, [0, 7, 2, 7])


def test_temporal_per_row_answer_fills_with_default_of_function(impl, skip_purepy):
    """A skipped row of a running sum of durations takes the default fill of the cumsum, zero."""
    group_idx = np.array([0, -1, 0])
    a = np.array([1, 2, 3], "timedelta64[s]")
    got = impl.aggregate(group_idx, a, "cumsum", negative_idx="skip")
    np.testing.assert_array_equal(got, np.array([1, 0, 4], "timedelta64[s]"))


@pytest.mark.parametrize(
    "func", ["max", "argmax", "nanargmax", "mean", "nanmean", "sort", "first", "array", "topk", "len"]
)
def test_every_temporal_label_negative(impl, skip_purepy, func):
    """No row in a group: no group without a size, the fill of every group with one."""
    if not is_supported(impl, func):
        pytest.skip(f"{func} is not implemented by this backend")
    a = np.array(["2021-01-03", "NaT"], "datetime64[D]")
    got = impl.aggregate(np.array([-1, -2]), a, func, negative_idx="skip")
    assert len(got) == (2 if answers_one_per_item(func) else 0)
    want = impl.aggregate(np.array([0, 0]), a, func, size=3)
    got = impl.aggregate(np.array([-1, -2]), a, func, size=3, negative_idx="skip")
    if not answers_one_per_item(func):
        assert_same_result(list(got)[1:], list(want)[1:], func)


def test_temporal_running_sum_of_no_row_in_group(impl, skip_purepy):
    a = np.array([1, 2], "timedelta64[s]")
    got = impl.aggregate(np.array([-1, -2]), a, "cumsum", negative_idx="skip")
    np.testing.assert_array_equal(got, np.array([0, 0], "timedelta64[s]"))


@pytest.mark.parametrize("fill_value", [np.datetime64("2021-01-01", "D")])
def test_temporal_position_refuses_fill_with_skip(impl, skip_purepy, fill_value):
    """A fill no position can be is refused whether rows are skipped or not."""
    a = np.array(["2021-01-03", "2021-01-05", "2021-01-02"], "datetime64[D]")
    for group_idx in (np.array([0, 1, 2]), np.array([0, -1, 2])):
        with pytest.raises((TypeError, ValueError)):
            impl.aggregate(group_idx, a, "argmax", size=4, fill_value=fill_value, negative_idx="skip")


@pytest.mark.parametrize("func", ["max", "nanmax", "argmax", "nanargmin", "first", "mean", "sort", "len"])
def test_skipped_rows_of_temporal_values(impl, skip_purepy, func):
    group_idx = np.array([0, -1, 1, 0, -2, 2, 1])
    a = np.array(
        ["2021-01-03", "2021-01-05", "NaT", "2021-01-02", "2021-01-07", "2021-01-04", "2021-01-09"], "datetime64[D]"
    )
    keep = group_idx >= 0
    got = impl.aggregate(group_idx, a, func, negative_idx="skip")
    want = npg_numpy.aggregate(group_idx[keep], a[keep], func)
    if answers_position(func):
        want = np.where(want >= 0, np.flatnonzero(keep)[np.maximum(want, 0)], want)
    elif answers_one_per_item(func):
        full = np.full(len(a), np.datetime64("NaT", "D"), a.dtype)
        full[keep] = want
        want = full
    np.testing.assert_array_equal(got, want)


def test_skipped_rows_of_callable(impl):
    group_idx = np.array([0, -1, 1, 0, -2])
    a = np.array([1.0, 10.0, 2.0, 3.0, 20.0])
    got = _call(impl, group_idx, a, lambda values: np.sum(values) * 2, negative_idx="skip")
    np.testing.assert_allclose(got, [8.0, 4.0])


def test_skipped_row_of_two_dimensional_labels_sets_no_size(impl):
    """A value of a negative label in one dimension is in no group: its label
    of the other dimension neither sets the size nor is checked against one."""
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no labels of more dimensions")
    group_idx = np.array([[7, 0], [-1, 1]])
    a = np.array([1.0, 2.0])
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, "sum", negative_idx="skip"), [[0.0, 2.0]])
    got = impl.aggregate(group_idx, a, "sum", size=(3, 2), negative_idx="skip")
    np.testing.assert_array_equal(got, [[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    assert impl.aggregate(np.array([[0, -1], [-1, 1]]), a, "sum", negative_idx="skip").size == 0


@pytest.mark.parametrize("order", ["C", "F"])
def test_every_label_along_axis_negative(impl, order):
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no axis")
    a = np.arange(6.0).reshape(2, 3)
    got = impl.aggregate(np.array([-1, -2]), a, "sum", axis=0, order=order, negative_idx="skip")
    assert got.shape == (0, 3)


def test_skipped_labels_along_axis_in_fortran_order(impl, rng):
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no axis")
    a = rng.random((4, 5))
    group_idx = np.array([1, -1, 0, 1])
    got = impl.aggregate(group_idx, a, "sum", axis=0, order="F", negative_idx="skip")
    np.testing.assert_allclose(got, impl.aggregate(group_idx[[0, 2, 3]], a[[0, 2, 3]], "sum", axis=0, order="F"))


def test_position_of_float_dtype(impl):
    """A position asked of in a float dtype is the one of the input."""
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no dtype")
    got = impl.aggregate(np.array([0, -1, 0]), np.array([1.0, 9.0, 3.0]), "argmax", dtype=float, negative_idx="skip")
    np.testing.assert_array_equal(got, [2.0])


def test_scalar_value_with_skip(impl):
    got = impl.aggregate(np.array([0, -1, 1, 0]), 1, "sum", negative_idx="skip")
    assert list(got) == [2, 1]


def test_strings_with_skip(impl):
    group_idx = np.array([0, -1, 1, 0])
    a = np.array(["b", "zz", "a", "a"])
    assert list(_call(impl, group_idx, a, "max", negative_idx="skip")) == ["b", "a"]
    assert list(_call(impl, group_idx, a, "sort", negative_idx="skip")) == ["a", "", "a", "b"]


def test_every_label_negative_keeps_dtype_of_values(impl):
    """The values of skipped rows still say the dtype: the max of floats fills with nan."""
    got = _call(impl, np.array([-1, -1]), np.array([1.5, 2.5]), "max", size=2, negative_idx="skip")
    assert np.isnan(got).all()


def test_labels_of_every_cell_refuse_negative_one_by_default(impl):
    """A negative label of a row along an axis is refused - it is no group of
    the row before."""
    if is_purepy(impl):
        pytest.skip("the pure python backend takes no axis")
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        impl.aggregate(np.array([[0, 1], [-1, 0]]), np.arange(4.0).reshape(2, 2), "sum", axis=1)


@pytest.mark.parametrize("func", ["mean", "var", "std", "skew"])
def test_integers_of_no_row_in_group(func):
    """No row in a group gives the exactness gates of the integer averages
    nothing to refuse - every call alike."""
    a = np.array([2**62, 5])
    for _ in range(50):
        got = npg_numba.aggregate(np.array([-1, -1]), a, func, size=2, negative_idx="skip")
        assert np.isnan(got).all()


def test_variance_of_integers_ignores_skipped_value():
    """The exactness gate of the integer variance starts at a value in a group,
    not at the one of a skipped row."""
    a = np.array([np.iinfo(np.int64).min, 5, 7])
    got = npg_numba.aggregate(np.array([-1, 0, 0]), a, "var", negative_idx="skip")
    np.testing.assert_allclose(got, [1.0])


def test_out_with_skip():
    out = np.empty(2)
    got = npg_numba.aggregate(np.array([0, -1, 1]), np.array([1.0, 2.0, 3.0]), "sum", out=out, negative_idx="skip")
    assert got is out
    np.testing.assert_array_equal(out, [1.0, 3.0])


def test_uaggregate_refuses_skip(impl):
    with pytest.raises(ValueError, match="uaggregate answers every item"):
        impl.uaggregate(np.array([0, -1]), np.array([1.0, 2.0]), func="sum", negative_idx="skip")


def test_integer_mean_beyond_float_with_skip_from_list():
    """The exact mean of the integers float64 cannot hold, of labels given as a list."""
    big = 2**62
    got = npg_numba.aggregate([0, 0, -1], np.array([big, big + 2, 5]), "mean", negative_idx="skip")
    np.testing.assert_array_equal(got, [float(big + 1)])


@pytest.mark.mt
@pytest.mark.parametrize("func", ["mean", "var", "std", "sum"])
def test_chunks_of_no_row_in_group_on_parallel_path(rng, func):
    """Whole chunks of the threads of skipped rows: their states hold no value,
    and the integer gates are not widened by them."""
    n = 400_000
    group_idx = rng.integers(0, 50, n)
    group_idx[: 3 * n // 4] = -1
    a = rng.integers(-1000, 1000, n)
    a[: 3 * n // 4] = np.iinfo(np.int64).min
    got = npg_numba.aggregate(group_idx, a, func, negative_idx="skip")
    want = npg_numpy.aggregate(group_idx[3 * n // 4 :], a[3 * n // 4 :], func)
    np.testing.assert_allclose(got, want)


def test_kernel_called_by_name_refuses_negative_label():
    """The kernels of the numba backend, called by their name, refuse a
    negative label by default, as before."""
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        npg_numba.sum(np.array([0, -1]), np.array([1.0, 2.0]))


def test_kernel_called_by_name_skips_negative_label():
    group_idx = np.array([0, -1, 2, 0])
    a = np.array([1.0, 10.0, 2.0, 3.0])
    np.testing.assert_array_equal(npg_numba.sum(group_idx, a, negative_idx="skip"), [4.0, 0.0, 2.0])
    np.testing.assert_array_equal(npg_numba.argmax(group_idx, a, negative_idx="skip"), [3, -1, 2])
    np.testing.assert_array_equal(npg_numba.cumsum(group_idx, a, fill_value=-7.0, negative_idx="skip"), [1, -7, 2, 4])
    np.testing.assert_array_equal(npg_numba.quantile(group_idx, a, 0.5, negative_idx="skip")[[0, 2]], [2.0, 2.0])
    dates = np.array(["2021-01-03", "2021-01-09", "2021-01-02", "2021-01-05"], "datetime64[D]")
    got = npg_numba.max(group_idx, dates, negative_idx="skip")
    np.testing.assert_array_equal(got[[0, 2]], np.array(["2021-01-05", "2021-01-02"], "datetime64[D]"))
    assert len(npg_numba.sum(np.array([-3, -5]), a[:2], negative_idx="skip")) == 0
    with pytest.raises(ValueError, match="negative_idx must be one of"):
        npg_numba.sum(group_idx, a, negative_idx="drop")


@nb.njit
def _jitted_kernels(group_idx, a, dates):
    return (
        npg_numba.sum(group_idx, a, negative_idx="skip"),
        npg_numba.quantile(group_idx, a, 0.5, method="linear", negative_idx="skip"),
        npg_numba.sort(group_idx, a, fill_value=-7.0, negative_idx="skip"),
        npg_numba.max(group_idx, dates, negative_idx="skip"),
        npg_numba.sum(group_idx[group_idx >= 0], a[group_idx >= 0]),
    )


@nb.njit
def _jitted_kernel_refusing(group_idx, a, negative_idx):
    return npg_numba.sum(group_idx, a, negative_idx=negative_idx)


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
    assert len(_jitted_kernel_refusing(np.array([-3, -5]), a[:2], "skip")) == 0
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        _jitted_kernel_refusing(group_idx, a, "raise")
    with pytest.raises(ValueError, match="negative_idx must be one of"):
        _jitted_kernel_refusing(group_idx, a, "drop")


@pytest.mark.mt
@pytest.mark.parametrize(
    "func",
    [
        "sum",
        "mean",
        "first",
        "last",
        "argmax",
        "median",
        "sort",
        "cumsum",
        "nunique",
        "topk",
        "nansum",
        "nanmean",
        "nanfirst",
        "nanargmax",
        "nanlen",
    ],
)
def test_skipped_rows_on_parallel_path(rng, func):
    """The chunks of the threads skip the rows the sequential loop skips."""
    n = 400_000
    group_idx = rng.integers(-3, 50, n)
    a = rng.random(n)
    a[rng.random(n) < 0.05] = np.nan
    got = npg_numba.aggregate(group_idx, a, func, negative_idx="skip")
    want = npg_numpy.aggregate(group_idx, a, func, negative_idx="skip")
    if answers_position(func):
        # the positions bit for bit
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want)
