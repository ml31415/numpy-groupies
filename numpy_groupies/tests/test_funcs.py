"""Per-function value semantics, run against every backend.

The reductions that need more than one pass over a group (a mean, a variance,
a median, a trapezoid), the cumulative ones and the sort - each against the
reference result of the numpy function of the same name, or against the
group loop of :mod:`numpy_groupies.reference` where a numpy function is not the definition.
The collecting function, whose result is a sequence per group rather than one
number, has a module of its own: :mod:`.test_collect`.
"""

import itertools

import numpy as np
import pytest

from numpy_groupies.dtypes import resolve_output_dtype
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_result_dtype,
    random_values,
)

# no implementation warns about the nan of a group's arithmetic (#291)
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


@pytest.mark.parametrize("group_size", [1, 5, 7])
def test_len(impl, group_size):
    group_idx = np.arange(0, 100, 2, dtype=int).repeat(group_size)
    a = np.arange(group_idx.size)
    actual = np.asarray(impl.aggregate(group_idx, a, func="len"))
    desired = impl.aggregate(group_idx, 1, func="sum")
    assert issubclass(actual.dtype.type, np.integer)
    np.testing.assert_array_equal(actual, desired)
    group_idx = np.arange(0, 100, dtype=int).repeat(group_size)
    a = np.arange(group_idx.size)
    actual = np.asarray(impl.aggregate(group_idx, a, func=len))
    assert np.all(actual == group_size)


@pytest.mark.parametrize("first_last", ["first", "last"])
def test_first_last(impl, first_last):
    group_idx = np.arange(0, 100, 2, dtype=int).repeat(5)
    a = np.arange(group_idx.size)
    actual = impl.aggregate(group_idx, a, func=first_last, fill_value=-1)
    desired = np.zeros(np.max(group_idx) + 1)
    desired.fill(-1)
    desired[::2] = np.arange(0 if first_last == "first" else 4, group_idx.size, 5, dtype=int)
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize("size", [3, 20])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64], ids=["float16", "float32", "float64"])
@pytest.mark.parametrize(["func", "ddof"], list(itertools.product(["var", "std"], [0, 1, 2])))
def test_ddof(impl, rng, func, ddof, dtype, size):
    group_idx = np.zeros(size, dtype=int)
    a = random_values(rng, group_idx.size).astype(dtype)
    actual = impl.aggregate(group_idx, a, func, ddof=ddof)
    ref_func = {"std": np.std, "var": np.var}.get(func)
    desired = ref_func(a.astype(np.float64), ddof=ddof)
    # the tolerance follows the input precision - a float16 keeps roughly
    # three decimal digits, and the pure python implementation accumulates its
    # squares in float16 steps, so the reduced statistic may sit a hundredth
    # off the exact value; float32 keeps seven
    # (a variance of twenty float32 values was seen nine units in the last
    # place off, 1.9e-6 at a value of 1.8 - the data of the test depends on
    # the tests the worker ran before it)
    tol = {np.float16: 1e-2, np.float32: 1e-5, np.float64: 1e-10}[dtype]
    assert abs(actual[0] - desired) < tol


@pytest.mark.parametrize("func", ["var", "std", "nanvar", "nanstd"])
@pytest.mark.parametrize("ddof", [1, 2, 3])
@pytest.mark.parametrize("fill_value", [None, -1.0], ids=["default", "explicit"])
def test_group_without_degrees_of_freedom_takes_fill_value(impl, func, ddof, fill_value):
    """A group with fewer values than the ``ddof`` asks for has no variance.

    The three backends disagreed here: the pure python one raised a
    ``ZeroDivisionError`` on integer values, the numpy one answered an
    infinity and the numba one the fill value.  The doctrine of the package
    wins: a group that cannot be computed takes the fill value, like a group
    that the nan of one of its values poisoned.
    """
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    actual = np.asarray(impl.aggregate(group_idx, a, func=func, ddof=ddof, **kwargs))
    desired = np.asarray(aggregate_ref(group_idx, a, func=func, ddof=ddof, **kwargs))
    np.testing.assert_allclose(actual, desired, equal_nan=True)
    # the group of two values has no degrees of freedom from a ddof of two on,
    # the group of three from a ddof of three on
    for group, count in ((0, 2), (1, 3)):
        if count - ddof <= 0:
            if fill_value is None:
                assert np.isnan(actual[group])
            else:
                assert actual[group] == fill_value


def test_mean(impl):
    group_idx = np.array([0, 0, 0, 0, 3, 3, 3, 3])
    a = np.arange(len(group_idx))

    actual = impl.aggregate(group_idx, a, func="mean")
    np.testing.assert_allclose(actual, [1.5, np.nan, np.nan, 5.5], equal_nan=True)


# the reductions that name a value of a group: the position of the extreme and
# the extreme itself - over the values that make the difference, an infinity
# among them
_REDUCTION_CASES = [
    # (group_idx, a, {func: desired})
    (
        np.array([0, 0, 0, 0, 3, 3, 3, 3]),
        np.array([4, 4, 3, 1, 10, 9, 9, 11]),
        {"argmax": [0, -1, -1, 7], "argmin": [3, -1, -1, 5]},
    ),
    # https://github.com/ml31415/numpy-groupies/issues/40 - an infinity is a
    # value of its own, and the extreme of a group of them is the infinity
    (
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([-np.inf, 0, -np.inf, -np.inf, 0, 0]),
        {"max": [-np.inf, 0, 0], "argmax": [0, 1, 5]},
    ),
    (
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([np.inf, 0, np.inf, np.inf, 0, 0]),
        {"min": [np.inf, 0, 0], "argmin": [0, 1, 5]},
    ),
]


@pytest.mark.parametrize(("group_idx", "a", "desired_by_func"), _REDUCTION_CASES)
def test_reductions_pointing_at_value(impl, group_idx, a, desired_by_func):
    """The extreme of a group, and the position of it in the input.

    The position is one in the input, not one in an array the backend had to
    build on the way to it, and a group that is never named takes the fill
    value of the function.
    """
    for func, desired in desired_by_func.items():
        actual = impl.aggregate(group_idx, a, func=func, fill_value=-1)
        np.testing.assert_array_equal(actual, desired, err_msg=func)


def test_cumsum(impl):
    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    desired = np.array([3, 4, 5, 6, 15, 9, 15, 22, 7, 0, 15, 17, 6, 14, 31, 39])

    actual = impl.aggregate(group_idx, a, func="cumsum")
    np.testing.assert_array_equal(actual, desired)


def test_cumsum_accuracy(impl):
    array = np.array([0.00000000e00, 0.00000000e00, 0.00000000e00, 3.27680000e04, 9.99999975e-06])
    group_idx = np.array([0, 0, 0, 0, 1])

    actual = impl.aggregate(group_idx, array, axis=-1, func="cumsum")
    desired = array
    np.testing.assert_allclose(actual, desired)


def test_cummax(impl):
    group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
    a = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
    desired = np.array([3, 4, 4, 3, 9, 9, 9, 9, 7, 0, 8, 9, 4, 8, 9, 9])

    actual = impl.aggregate(group_idx, a, func="cummax")
    np.testing.assert_array_equal(actual, desired)


# the running values of a group, over values of every kind: a nan at the start
# of a group and inside one, so that the nan forms fill the rows before the
# first value, and the infinities of both signs, so that a product meets
# inf * -inf.  Every product of the values is exact in float16 as well, so the
# float16 product of numba (rounded once, from float32) and the one of numpy
# and the reference (rounded at every step) are the same here
_RUNNING_LABELS = np.array([0, 1, 0, 2, 1, 0, 2, 2, 1, 0, 3, 3])
_RUNNING_FLOATS = np.array([np.nan, 2.5, -1.5, np.inf, np.nan, 3.0, -np.inf, 0.5, 4.0, np.nan, np.nan, -2.0])
_RUNNING_INTS = np.array([3, -2, 5, 1, 0, -4, 2, 6, -1, 2, 7, 3])
_RUNNING_VALUES = {
    "float64": _RUNNING_FLOATS,
    "float16": _RUNNING_FLOATS.astype(np.float16),
    "int64": _RUNNING_INTS,
    "int8": _RUNNING_INTS.astype(np.int8),
    "uint8": np.abs(_RUNNING_INTS).astype(np.uint8),
    "bool": _RUNNING_INTS > 0,
}


@pytest.mark.parametrize(
    "call",
    [{}, {"fill_value": 1}, {"dtype": np.float64}, {"skip_negative_idx": True}],
    ids=["default", "fill", "dtype", "skip"],
)
@pytest.mark.parametrize("values", list(_RUNNING_VALUES))
@pytest.mark.parametrize(
    "func", ["cumsum", "nancumsum", "cumprod", "nancumprod", "cummax", "nancummax", "cummin", "nancummin"]
)
def test_running_functions_match_reference(impl, func, values, call):
    # the running sum, product and extremes of every group against the group
    # loop, in the dtype the package resolves for them: the ladder of the sum,
    # the wide accumulator of the input's sign for the product, the dtype of
    # the values for the extremes - a bool is counted, not or-ed
    group_idx = _RUNNING_LABELS.copy()
    if call.get("skip_negative_idx"):
        group_idx[[4, 10]] = -1
    a = _RUNNING_VALUES[values]
    actual = impl.aggregate(group_idx, a, func=func, **call)
    with np.errstate(all="ignore"):
        desired = aggregate_ref(group_idx, a, func=func, **call)
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), desired.astype(np.float64), equal_nan=True)
    assert_result_dtype(impl, actual, resolve_output_dtype(call.get("dtype"), func, a.dtype, a.size))


# a negative zero alone in its group: the running sum and product start at it,
# 0 + -0.0 and (1+0j) * (-0-2j) would lose its sign (#259)
_SIGNED_ZEROS = {
    "float64": np.array([-0.0]),
    "float32": np.array([-0.0], dtype=np.float32),
    "complex128": np.array([complex(-0.0, -2.0)]),
    "complex64": np.array([complex(-0.0, -0.0)], dtype=np.complex64),
}


@pytest.mark.parametrize("values", list(_SIGNED_ZEROS))
@pytest.mark.parametrize("func", ["cumsum", "nancumsum", "cumprod", "nancumprod"])
def test_running_value_keeps_the_sign_of_a_zero(impl, func, values):
    a = _SIGNED_ZEROS[values]
    group_idx = np.zeros(a.size, dtype=int)
    actual = np.asarray(impl.aggregate(group_idx, a, func=func), dtype=a.dtype)
    desired = aggregate_ref(group_idx, a, func=func)
    np.testing.assert_array_equal(actual, desired)
    for part in (np.real, np.imag):
        np.testing.assert_array_equal(np.signbit(part(actual)), np.signbit(part(desired)))


def test_trapezoid(impl):
    # https://github.com/ml31415/numpy-groupies/issues/54 - the integral
    # follows the order the samples appear in, one sample integrates to zero
    group_idx = np.array([0, 0, 0, 1, 1, 2, 4, 4, 4])
    a = np.array([1.0, 5.0, 2.0, 2.0, 8.0, 7.0, 9.0, 3.0, 4.0])
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, func="trapezoid", fill_value=-1.0),
        [6.5, 5.0, 0.0, -1.0, 9.5],
    )
    np.testing.assert_allclose(
        impl.aggregate(group_idx, a, func="trapezoid", dx=2.0, fill_value=-1.0),
        [13.0, 10.0, 0.0, -1.0, 19.0],
    )


@pytest.mark.parametrize("order", ["normal", "reverse"])
def test_sort(impl, order):
    group_idx = np.array([3, 3, 3, 2, 2, 2, 1, 1, 1])
    a = np.array([3, 2, 1, 3, 4, 5, 5, 10, 1])
    desired_normal = np.array([1, 2, 3, 3, 4, 5, 1, 5, 10])
    desired_reverse = np.array([3, 2, 1, 5, 4, 3, 10, 5, 1])
    reverse = order == "reverse"
    desired = desired_reverse if reverse else desired_normal

    actual = impl.aggregate(group_idx, a, func="sort", reverse=reverse)
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    ("a", "desired"),
    [
        (np.array([-128, 5, 0, -3], dtype=np.int8), [5, 0, -3, -128]),
        (np.array([3, 1, 0, 200], dtype=np.uint8), [200, 3, 1, 0]),
        (np.array([1, 0, 2**63, 2], dtype=np.uint64), [2**63, 2, 1, 0]),
        (np.array([True, False, True]), [True, True, False]),
    ],
    ids=["int8-min", "uint8-zero", "uint64-zero", "bool"],
)
def test_sort_reverse_descends(impl, a, desired):
    # reversing must not come from negating the values: the smallest value of a
    # signed dtype survives negation as itself, a zero of an unsigned one stays
    # the smallest key, and booleans cannot be negated at all
    group_idx = np.zeros(a.size, dtype=int)
    actual = impl.aggregate(group_idx, a, func="sort", reverse=True)
    np.testing.assert_array_equal(np.asarray(actual), desired)


@pytest.mark.parametrize("size", [1, 2, 3, 8, 16, 31, 32, 33, 40, 500, 5000])
@pytest.mark.parametrize(
    "dtype",
    [np.float64, np.float32, np.float16, np.int64, np.uint8, np.bool_],
    ids=["float64", "float32", "float16", "int64", "uint8", "bool"],
)
def test_sort_of_group_matches_reference(impl, rng, size, dtype):
    # a block of a few dozen values is ordered by insertion sort in the flat
    # array, a long one by the quicksort of the package - the values, the nan
    # at their end and the descending order of them all have to come out the
    # same, and the sizes here straddle the limit that switches the two.  The
    # reference is the group loop, so even the numpy backend is compared
    # against something it does not share a sort with
    if dtype is np.bool_:
        a = rng.integers(0, 2, size).astype(dtype)
    elif dtype is np.int64:
        a = rng.integers(0, 100, size).astype(dtype)
    elif dtype is np.uint8:
        a = rng.integers(0, 20, size).astype(dtype)
    else:
        a = rng.random(size).astype(dtype)
        a[rng.random(size) < 0.25] = np.nan
    group_idx = np.zeros(size, dtype=int)

    for reverse in (False, True):
        actual = impl.aggregate(group_idx, a, func="sort", reverse=reverse)
        desired = aggregate_ref(group_idx, a, func="sort", reverse=reverse)
        np.testing.assert_array_equal(actual, desired)


def test_reference_answers_input_without_value():
    """The group loop has no group to ask for the dtype of an empty answer."""
    actual = aggregate_ref(np.array([], dtype=np.intp), np.array([], dtype=np.float32), func="cumsum", size=3)
    assert actual.shape == (0,)
    assert actual.dtype == np.float32
