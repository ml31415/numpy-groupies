"""What a nan does to the group it sits in.

The plain functions propagate it, their nan counterparts skip the value, and
neither may let it reach into a neighbouring group.  A group of nothing but
nans is an empty group for the nan counterparts, so it takes the fill value.
"""

import itertools
import warnings

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    impl_name,
    is_purepy,
    random_values,
)


@pytest.mark.parametrize("groups", [2, 100])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64], ids=["float16", "float32", "float64"])
@pytest.mark.parametrize("func", ["sum", "prod", "mean", "var", "std", "min", "max", "all", "any"])
def test_nan_input(impl, rng, func, dtype, groups):
    group_idx = np.arange(0, groups, dtype=int).repeat(5)
    a = random_values(rng, group_idx.size).astype(dtype)
    a[::2] = np.nan

    if func in ("all", "any"):
        ref = np.ones(groups, dtype=bool)
    else:
        ref = np.full(groups, np.nan, dtype=dtype)
    res = impl.aggregate(group_idx, a, func=func)
    np.testing.assert_array_equal(res, ref)


@pytest.mark.parametrize("groups", [2, 100])
@pytest.mark.parametrize("group_size", [1, 5])
def test_nan_input_len(impl, rng, groups, group_size):
    group_idx = np.arange(0, groups, dtype=int).repeat(group_size)
    a = random_values(rng, len(group_idx))
    a[::2] = np.nan
    ref = np.full(groups, group_size, dtype=int)
    res = impl.aggregate(group_idx, a, func=len)
    np.testing.assert_array_equal(res, ref)


def test_nan_len(impl, rng):
    group_idx = np.arange(0, 20, 2, dtype=int).repeat(5)
    a = random_values(rng, group_idx.size)
    a[::4] = np.nan
    a[::5] = np.nan
    res = np.asarray(impl.aggregate(group_idx, a, func="nanlen"))
    ref = impl.aggregate(group_idx[~np.isnan(a)], 1, func="sum")
    assert issubclass(res.dtype.type, np.integer)
    np.testing.assert_array_equal(res, ref)


@pytest.mark.parametrize(["first_last", "nanoffset"], list(itertools.product(["nanfirst", "nanlast"], [0, 2, 4])))
def test_nan_first_last(impl, first_last, nanoffset):
    group_idx = np.arange(0, 100, 2, dtype=int).repeat(5)
    a = np.arange(group_idx.size, dtype=float)

    a[nanoffset::5] = np.nan
    res = impl.aggregate(group_idx, a, func=first_last, fill_value=-1)
    ref = np.zeros(np.max(group_idx) + 1)
    ref.fill(-1)

    if first_last == "nanfirst":
        ref_offset = 1 if nanoffset == 0 else 0
    else:
        ref_offset = 3 if nanoffset == 4 else 4
    ref[::2] = np.arange(ref_offset, group_idx.size, 5, dtype=int)
    np.testing.assert_array_equal(res, ref)


def test_min_max_nans(impl):
    # a nan of a group wins over the other values, at every position, as in
    # np.min and np.max - the builtin reductions did it only for the first one
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([4, 3, np.nan, 1, 5, 9, 2, 7])

    res = impl.aggregate(group_idx, a, func="min", fill_value=np.nan)
    np.testing.assert_array_equal(res, [np.nan, 2])

    res = impl.aggregate(group_idx, a, func="max", fill_value=np.nan)
    np.testing.assert_array_equal(res, [np.nan, 9])


# the arg reductions over the values that make the difference: a nan in a
# group, and a group that holds none
_ARG_REDUCTION_CASES = [
    # (group_idx, a, {func: expected})
    (
        np.array([0, 0, 0, 0, 3, 3, 3, 3]),
        np.array([4, 4, 3, 1, np.nan, 1, 2, 3]),
        {"argmax": [0, -1, -1, -1], "argmin": [3, -1, -1, -1]},
    ),
    (
        np.array([0, 0, 0, 0, 3, 3, 3, 3]),
        np.array([4, 4, np.nan, 1, np.nan, np.nan, np.nan, np.nan]),
        {"nanargmax": [0, -1, -1, -1], "nanargmin": [3, -1, -1, -1]},
    ),
    (
        np.array([0, 0, 0, 0, 3, 3, 3, 3]),
        np.array([4, 4, 3, 1, 10, 9, 9, 11]),
        {"nanargmax": [0, -1, -1, 7], "nanargmin": [3, -1, -1, 5]},
    ),
]


@pytest.mark.parametrize(("group_idx", "a", "expected"), _ARG_REDUCTION_CASES)
def test_arg_reductions_of_group_with_nans(impl, group_idx, a, expected):
    """A nan in a group is a nan of the whole group, and the plain arg
    reductions have no extreme to point at.

    The nan variants leave the nans out and name the extreme of the values
    that are left - the position is one in the input, and a group that is
    never named takes the fill value of the function.
    """
    for func, want in expected.items():
        res = impl.aggregate(group_idx, a, func=func, fill_value=-1)
        np.testing.assert_array_equal(res, want, err_msg=func)


def test_cumsum_nan(impl):
    # https://github.com/ml31415/numpy-groupies/issues/91 - nans propagate
    # within their own group only, other groups are unaffected
    group_idx = np.array([1, 1, 1, 0, 0])
    a = np.array([[5.0, 6.0, 7.0, 8.0, 9.0], [0.0, 0.0, 0.0, np.nan, 0.0]])
    res = impl.aggregate(group_idx, a, func="cumsum", axis=-1)
    ref = np.array([[5.0, 11.0, 18.0, 8.0, 17.0], [0.0, 0.0, 0.0, np.nan, np.nan]])
    np.testing.assert_array_equal(res, ref)

    res = impl.aggregate(np.array([0, 0, 0, 1]), np.array([np.nan, 1.0, 2.0, 5.0]), func="cumsum")
    np.testing.assert_array_equal(res, [np.nan, np.nan, np.nan, 5.0])


def test_nancumsum(impl):
    # https://github.com/ml31415/numpy-groupies/issues/79
    group_idx = [0, 0, 0, 1, 1, 0, 0]
    a = [2, 2, np.nan, 2, 2, 2, 2]
    ref = [2.0, 4.0, 4.0, 2.0, 4.0, 6.0, 8.0]

    res = impl.aggregate(group_idx, a, func="nancumsum")
    np.testing.assert_array_equal(res, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize(
    "func", ["cumsum", "nancumsum", "cumprod", "nancumprod", "cummax", "nancummax", "cummin", "nancummin"]
)
@pytest.mark.parametrize("large", [2.0**60, np.inf, -np.inf, np.nan])
def test_running_groups_are_independent(impl, dtype, func, large):
    # a value that dwarfs the others, an infinity or a nan in one group leaves
    # the running value of every other group alone - no running value is
    # taken of all groups at once and told apart by offsets afterwards
    group_idx = np.array([0, 1, 0, 1, 2, 2])
    a = np.array([large, 1, large, 2, 3, 4], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a.imag = [large, 2, large, 3, 4, 5]
    original = a.copy()
    expected = aggregate_ref(group_idx, a, func=func, dtype=np.dtype(dtype))
    result = np.asarray(impl.aggregate(group_idx, a, func=func, dtype=np.dtype(dtype)))
    rows = np.ones(group_idx.size, dtype=bool)
    if (
        impl_name(impl) in ("purepy", "numba")
        and func in ("cumprod", "nancumprod")
        and np.issubdtype(dtype, np.complexfloating)
        and np.isinf(large)
    ):
        # the product of the group of the complex infinity starts at 1 there,
        # and 1 times inf+infj is nan+nanj (#259) - in purepy always, in numba
        # up to python 3.13; the other groups are the ones this test is about
        rows = group_idx != 0
    np.testing.assert_array_equal(result[rows], expected[rows])
    np.testing.assert_array_equal(a, original)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("func", ["nancummax", "nancummin"])
def test_nan_running_extreme_into_integers(impl, func):
    # the rows before the first value of a group hold the fill value, in the
    # integer dtype the caller asks for - no nan is cast on the way there
    if is_purepy(impl):
        pytest.skip("the pure python implementation does not honour a dtype")
    group_idx = np.array([0, 0, 1, 0, 1])
    a = np.array([np.nan, 2.5, np.nan, 7.9, -1.2])
    res = impl.aggregate(group_idx, a, func=func, dtype=np.int64, fill_value=-3)
    ref = aggregate_ref(group_idx, a, func=func, dtype=np.dtype(np.int64), fill_value=-3)
    np.testing.assert_array_equal(res, ref)
    assert res.dtype == np.int64


def test_median_nan(impl):
    # plain median propagates nans within their group (like np.median),
    # nanmedian skips them; groups without any member keep the fill value
    group_idx = np.array([0, 0, 0, 1, 1, 2, 4, 4, 4])
    a = np.array([1.0, 5.0, np.nan, 2.0, 8.0, 7.0, 9.0, np.nan, 3.0])
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, "median", fill_value=-1.0),
        [np.nan, 5.0, 7.0, -1.0, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, "nanmedian", fill_value=-1.0),
        [3.0, 5.0, 7.0, -1.0, 6.0],
    )


def test_trapezoid_nan(impl):
    # plain trapezoid is poisoned by nans within their group, while
    # nantrapezoid skips them and bridges the gap they leave
    group_idx = np.array([0, 0, 0, 1, 1, 2, 4, 4, 4])
    a = np.array([1.0, 5.0, np.nan, 2.0, 8.0, 7.0, 9.0, np.nan, 3.0])
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, func="trapezoid", fill_value=-1.0),
        [np.nan, 5.0, 0.0, -1.0, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, func="nantrapezoid", fill_value=-1.0),
        [3.0, 5.0, 0.0, -1.0, 6.0],
    )


@pytest.mark.parametrize("nan_inds", (None, ([1, 4, 5], Ellipsis), (1, (0, 1, 2, 3))))
@pytest.mark.parametrize("ddof", (0, 1))
@pytest.mark.parametrize("func", ("nanvar", "nanstd"))
def test_var_with_nan_fill_value(impl, ddof, nan_inds, func):
    a = np.ones((12, 5))
    group_idx = np.zeros(a.shape[-1:], dtype=int)

    if nan_inds is not None:
        a[nan_inds] = np.nan

    with warnings.catch_warnings():
        # Filter RuntimeWarning: Degrees of freedom <= 0 for slice.
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = getattr(np, func)(a, keepdims=True, axis=-1, ddof=ddof)

    actual = impl.aggregate(group_idx, a, axis=-1, fill_value=np.nan, func=func, ddof=ddof)
    np.testing.assert_equal(actual, expected)


def test_sort_leaves_nan_at_end(impl):
    # numpy orders a nan as the largest value, so it ends up last - and since
    # the descending pass only flips the ordered part of a group, it stays last
    # there too.  The builtin sorted the pure python implementation orders with
    # compares a nan neither way, which leaves it wherever it happened to sit.
    group_idx = np.array([0, 0, 0, 0, 1, 1])
    a = np.array([np.nan, 2.0, 1.0, np.nan, np.nan, 0.5])

    np.testing.assert_array_equal(impl.aggregate(group_idx, a, func="sort"), [1.0, 2.0, np.nan, np.nan, 0.5, np.nan])
    np.testing.assert_array_equal(
        impl.aggregate(group_idx, a, func="sort", reverse=True), [2.0, 1.0, np.nan, np.nan, 0.5, np.nan]
    )
