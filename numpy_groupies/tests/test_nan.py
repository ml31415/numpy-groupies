"""What a nan does to the group it sits in.

The plain functions propagate it, their nan counterparts skip the value, and
neither may let it reach into a neighbouring group.  A group of nothing but
nans is an empty group for the nan counterparts, so it takes the fill value.
"""

import warnings

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
    deselect_when,
    fail_on_runtime_warning,
    is_numpy_dtype_for_purepy,
    not_purepy,
    numpy_dtypes_not_purepy,
)

pytestmark = fail_on_runtime_warning


@pytest.mark.parametrize("groups", [2, 100])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64], ids=["float16", "float32", "float64"])
@pytest.mark.parametrize("func", ["sum", "prod", "mean", "var", "std", "min", "max", "all", "any"])
def test_nan_input(impl, rng, func, dtype, groups):
    group_idx = np.arange(0, groups, dtype=int).repeat(5)
    a = rng.standard_normal(group_idx.size).astype(dtype)
    a[::2] = np.nan

    actual = impl.aggregate(group_idx, a, func=func)
    np.testing.assert_array_equal(actual, aggregate_ref(group_idx, a, func=func))


@deselect_when(
    lambda impl, kwargs: is_numpy_dtype_for_purepy(impl, kwargs.get("dtype")),
    reason="pure python takes python number types alone",
)
@pytest.mark.parametrize(
    ("dtype", "kwargs"),
    [(np.float32, {}), (np.float32, {"dtype": np.float64}), (np.complex64, {})],
    ids=["float32", "float32 in float64", "complex64"],
)
@pytest.mark.parametrize("func", ["nansum", "nanprod", "nansumofsquares", "nancumsum", "nancumprod"])
def test_nan_counterparts_leave_nans_out(impl, rng, func, dtype, kwargs):
    # the nans at random rows, a group of nothing but nans among them; the
    # counterparts skip them in the narrower dtypes, which the sweep of
    # float64 values does not reach.  The tolerance is a few units of float32
    # and pins the nans left out, not the width the values are computed in
    # (the order and the width of the roundings differ between the backends)
    group_idx = np.arange(0, 100, dtype=int).repeat(5)
    a = rng.standard_normal(group_idx.size).astype(dtype)
    a[rng.random(a.size) < 0.3] = np.nan
    a[group_idx == 0] = np.nan
    actual = impl.aggregate(group_idx, a, func=func, **kwargs)
    desired = aggregate_ref(group_idx, a, func=func, **kwargs)
    np.testing.assert_allclose(actual, desired, rtol=1e-6, atol=1e-6)


@not_purepy("pure python takes no axis")
def test_cumsum_nan(impl):
    # along an axis, nans propagate within their own group of their own slice only
    group_idx = np.array([1, 1, 1, 0, 0])
    a = np.array([[5.0, 6.0, 7.0, 8.0, 9.0], [0.0, 0.0, 0.0, np.nan, 0.0]])
    actual = impl.aggregate(group_idx, a, func="cumsum", axis=-1)
    np.testing.assert_array_equal(actual, aggregate_ref_along_axis(group_idx, a, func="cumsum", axis=-1))


@numpy_dtypes_not_purepy
@pytest.mark.parametrize("dtype", [np.float32, float, np.complex64, complex])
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
    with np.errstate(all="ignore"):
        desired = aggregate_ref(group_idx, a, func=func, dtype=dtype)
    actual = np.asarray(impl.aggregate(group_idx, a, func=func, dtype=dtype))
    np.testing.assert_array_equal(actual, desired)
    np.testing.assert_array_equal(a, original)


@not_purepy("pure python takes no axis")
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
        desired = getattr(np, func)(a, keepdims=True, axis=-1, ddof=ddof)

    actual = impl.aggregate(group_idx, a, axis=-1, fill_value=np.nan, func=func, ddof=ddof)
    np.testing.assert_equal(actual, desired)
