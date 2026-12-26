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

    if func in ("all", "any"):
        desired = np.ones(groups, dtype=bool)
    else:
        desired = np.full(groups, np.nan, dtype=dtype)
    actual = impl.aggregate(group_idx, a, func=func)
    np.testing.assert_array_equal(actual, desired)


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


@pytest.mark.parametrize("groups", [2, 100])
@pytest.mark.parametrize("group_size", [1, 5])
def test_nan_input_len(impl, rng, groups, group_size):
    group_idx = np.arange(0, groups, dtype=int).repeat(group_size)
    a = rng.standard_normal(len(group_idx))
    a[::2] = np.nan
    desired = np.full(groups, group_size, dtype=int)
    actual = impl.aggregate(group_idx, a, func=len)
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(["first_last", "nanoffset"], list(itertools.product(["nanfirst", "nanlast"], [0, 2, 4])))
def test_nan_first_last(impl, first_last, nanoffset):
    group_idx = np.arange(0, 100, 2, dtype=int).repeat(5)
    a = np.arange(group_idx.size, dtype=float)

    a[nanoffset::5] = np.nan
    actual = impl.aggregate(group_idx, a, func=first_last, fill_value=-1)
    desired = np.zeros(np.max(group_idx) + 1)
    desired.fill(-1)

    if first_last == "nanfirst":
        desired_offset = 1 if nanoffset == 0 else 0
    else:
        desired_offset = 3 if nanoffset == 4 else 4
    desired[::2] = np.arange(desired_offset, group_idx.size, 5, dtype=int)
    np.testing.assert_array_equal(actual, desired)


# the answers checked by hand of small groups holding a nan: a nan of a group wins over its other values at every
# position, as in np.min and np.max
_NAN_WINS_THE_EXTREME = [
    pytest.param(
        np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        np.array([4, 3, np.nan, 1, 5, 9, 2, 7]),
        {"func": func, "fill_value": np.nan},
        desired,
        id=func,
    )
    for func, desired in (("min", [np.nan, 2]), ("max", [np.nan, 9]))
]

# a nan in a group leaves the plain arg reductions no extreme to point at; the nan forms leave the nans out and name
# the position in the input, and a group that is never named takes the fill value
_POSITIONS_OF_GROUPS_WITH_NANS = [
    pytest.param(np.array([0, 0, 0, 0, 3, 3, 3, 3]), a, {"func": func, "fill_value": -1}, desired, id=f"{func} {name}")
    for name, a, desired_by_func in (
        ("nan first", np.array([4, 4, 3, 1, np.nan, 1, 2, 3]), {"argmax": [0, -1, -1, -1], "argmin": [3, -1, -1, -1]}),
        (
            "group of nans",
            np.array([4, 4, np.nan, 1, np.nan, np.nan, np.nan, np.nan]),
            {"nanargmax": [0, -1, -1, -1], "nanargmin": [3, -1, -1, -1]},
        ),
        ("no nan", np.array([4, 4, 3, 1, 10, 9, 9, 11]), {"nanargmax": [0, -1, -1, 7], "nanargmin": [3, -1, -1, 5]}),
    )
    for func, desired in desired_by_func.items()
]

# the running sum of the nan form skips the nan; the plain median and trapezoid answer it, the nan forms leave it
# out and bridge the gap; a group without a member keeps the fill value
_NAN_IN_RUNNING_SUM_MEDIAN_AND_TRAPEZOID = [
    pytest.param(
        [0, 0, 0, 1, 1, 0, 0],
        [2, 2, np.nan, 2, 2, 2, 2],
        {"func": "nancumsum"},
        [2.0, 4.0, 4.0, 2.0, 4.0, 6.0, 8.0],
        id="nancumsum",
    ),
    *[
        pytest.param(
            np.array([0, 0, 0, 1, 1, 2, 4, 4, 4]),
            np.array([1.0, 5.0, np.nan, 2.0, 8.0, 7.0, 9.0, np.nan, 3.0]),
            {"func": func, "fill_value": -1.0},
            desired,
            id=func,
        )
        for func, desired in (
            ("median", [np.nan, 5.0, 7.0, -1.0, np.nan]),
            ("nanmedian", [3.0, 5.0, 7.0, -1.0, 6.0]),
            ("trapezoid", [np.nan, 5.0, 0.0, -1.0, np.nan]),
            ("nantrapezoid", [3.0, 5.0, 0.0, -1.0, 6.0]),
        )
    ],
]

# numpy orders a nan as the largest value, so it ends up last, in the descending order as well
_NAN_LAST_IN_SORT = [
    pytest.param(
        np.array([0, 0, 0, 0, 1, 1]),
        np.array([np.nan, 2.0, 1.0, np.nan, np.nan, 0.5]),
        {"func": "sort", "reverse": reverse},
        desired,
        id=f"sort, reverse {reverse}",
    )
    for reverse, desired in (
        (False, [1.0, 2.0, np.nan, np.nan, 0.5, np.nan]),
        (True, [2.0, 1.0, np.nan, np.nan, 0.5, np.nan]),
    )
]

# a running extreme fills with a nan, as max and min fill a group of no row: the row of a skipped label, and a row
# of a nan form before the first value of its group that is not nan
_NAN_FILL_OF_RUNNING_EXTREMES = [
    pytest.param(
        np.array([0, -1, 1, 0]),
        np.array([3.0, 5.0, 7.0, 2.0]),
        {"func": "cummax", "skip_negative_idx": True},
        [3.0, np.nan, 7.0, 3.0],
        id="cummax, skipped row",
    ),
    pytest.param(
        np.array([0, 0, 0]), np.array([np.nan, 1.0, 2.0]), {"func": "nancummax"}, [np.nan, 1.0, 2.0], id="nancummax"
    ),
    pytest.param(
        np.array([0, 1, 0, 1]),
        np.array([np.nan, np.nan, 2.0, 1.0]),
        {"func": "nancummin"},
        [np.nan, np.nan, 2.0, 1.0],
        id="nancummin",
    ),
]

_HAND_CHECKED_NANS = [
    *_NAN_WINS_THE_EXTREME,
    *_POSITIONS_OF_GROUPS_WITH_NANS,
    *_NAN_IN_RUNNING_SUM_MEDIAN_AND_TRAPEZOID,
    *_NAN_LAST_IN_SORT,
    *_NAN_FILL_OF_RUNNING_EXTREMES,
]


@pytest.mark.parametrize(("group_idx", "a", "kwargs", "desired"), _HAND_CHECKED_NANS)
def test_hand_checked_answers_of_nans(impl, group_idx, a, kwargs, desired):
    """Every backend answers the values checked by hand of a small group holding a nan."""
    actual = impl.aggregate(group_idx, a, **kwargs)
    np.testing.assert_array_equal(actual, desired)


@not_purepy("pure python takes no axis")
def test_cumsum_nan(impl):
    # nans propagate within their own group only, other groups are unaffected
    group_idx = np.array([1, 1, 1, 0, 0])
    a = np.array([[5.0, 6.0, 7.0, 8.0, 9.0], [0.0, 0.0, 0.0, np.nan, 0.0]])
    actual = impl.aggregate(group_idx, a, func="cumsum", axis=-1)
    desired = np.array([[5.0, 11.0, 18.0, 8.0, 17.0], [0.0, 0.0, 0.0, np.nan, np.nan]])
    np.testing.assert_array_equal(actual, desired)

    actual = impl.aggregate(np.array([0, 0, 0, 1]), np.array([np.nan, 1.0, 2.0, 5.0]), func="cumsum")
    np.testing.assert_array_equal(actual, [np.nan, np.nan, np.nan, 5.0])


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
