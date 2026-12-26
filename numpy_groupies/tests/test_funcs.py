"""Per-function value semantics against every backend: the reductions of more than one
pass, the running functions and the sort, against numpy or the group loop.
"""

import functools
import itertools

import numpy as np
import pytest

from numpy_groupies.dtypes import resolve_output_dtype
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_requested_dtype,
    assert_result_dtype,
    checked,
    fail_on_runtime_warning,
    not_purepy,
)

pytestmark = fail_on_runtime_warning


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


# groups of five values, every other label absent
_FIVES = np.arange(0, 20, 2).repeat(5)


def _nan_every_fifth(offset):
    """The values of :data:`_FIVES` with a nan at ``offset`` of every group."""
    a = np.arange(_FIVES.size, dtype=float)
    a[offset::5] = np.nan
    return a


# the first, the last and the count of groups of five values, every other label absent
_FIRST_LAST_AND_COUNT = {"groups of five": (_FIVES, np.arange(_FIVES.size), ("first", "last", "len", len))}

# the nan forms of them leave out a nan first, in the middle and last of every group
_NAN_FORMS_OF_FIRST_LAST_AND_COUNT = {
    f"nan at {offset} of five": (_FIVES, _nan_every_fifth(offset), ("nanfirst", "nanlast", "nanlen")) for offset in (0, 2, 4)
}

# an extreme two values of a group share is named by its first position; the mean of the same groups
_TIES = {
    "ties": (
        np.array([0, 0, 0, 0, 3, 3, 3, 3]),
        np.array([4, 4, 3, 1, 10, 9, 9, 11]),
        ("argmax", "argmin", "nanargmax", "nanargmin", "mean"),
    ),
}

# an infinity is a value of its own, and the extreme of a group of them is the infinity
_INFINITIES = {
    "negative infinities": (
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([-np.inf, 0, -np.inf, -np.inf, 0, 0]),
        ("max", "argmax"),
    ),
    "positive infinities": (
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([np.inf, 0, np.inf, np.inf, 0, 0]),
        ("min", "argmin"),
    ),
}

# a nan of a group wins over its other values at every position, as in np.min and np.max, and leaves the plain
# positions no extreme to point at; the nan forms leave the nans out and name the extreme of the values left, a
# group of nothing but nans takes the fill value
_NAN_IN_A_GROUP = {
    name: (np.array([0, 0, 0, 0, 3, 3, 3, 3]), a, ("min", "max", "argmin", "argmax", "nanargmin", "nanargmax"))
    for name, a in (
        ("nan first", np.array([4, 4, 3, 1, np.nan, 1, 2, 3])),
        ("nan inside", np.array([4, 3, np.nan, 1, 5, 9, 2, 7])),
        ("group of nans", np.array([4, 4, np.nan, 1, np.nan, np.nan, np.nan, np.nan])),
    )
}

# a position is the one in the input, of labels out of order as well
_LABELS_OUT_OF_ORDER = {
    "labels out of order": (
        np.array([1, 2, 0, 1, 0, 2]),
        np.array([np.nan, 5.0, 3.0, 7.0, 1.0, 9.0]),
        ("argmin", "argmax", "nanargmin", "nanargmax"),
    ),
}

# the cases of the reductions by name: the labels, the values and the functions asked
_REDUCTION_CASES = {
    **_FIRST_LAST_AND_COUNT,
    **_NAN_FORMS_OF_FIRST_LAST_AND_COUNT,
    **_TIES,
    **_INFINITIES,
    **_NAN_IN_A_GROUP,
    **_LABELS_OUT_OF_ORDER,
}


@pytest.mark.parametrize(
    ("group_idx", "a", "func"),
    [
        pytest.param(group_idx, a, func, id=f"{name}-{func if isinstance(func, str) else func.__name__ + '()'}")
        for name, (group_idx, a, funcs) in _REDUCTION_CASES.items()
        for func in funcs
    ],
)
def test_reductions_match_reference(impl, group_idx, a, func):
    """A value of a group, its position in the input or the count of its values, as the group loop answers them;
    a group never named takes the fill value."""
    actual = impl.aggregate(group_idx, a, func=func, fill_value=-1)
    desired = aggregate_ref(group_idx, a, func=func, fill_value=-1)
    np.testing.assert_array_equal(actual, desired)
    assert_requested_dtype(impl, actual, desired.dtype)


@pytest.mark.parametrize("size", [3, 20])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64], ids=["float16", "float32", "float64"])
@pytest.mark.parametrize(["func", "ddof"], list(itertools.product(["var", "std"], [0, 1, 2])))
def test_ddof(impl, rng, func, ddof, dtype, size):
    group_idx = np.zeros(size, dtype=int)
    a = rng.standard_normal(group_idx.size).astype(dtype)
    actual = impl.aggregate(group_idx, a, func, ddof=ddof)
    desired = aggregate_ref(group_idx, a, func=func, ddof=ddof)
    # the tolerance follows the input precision - a float16 keeps roughly
    # three decimal digits, and the pure python implementation accumulates its
    # squares in float16 steps, so the reduced statistic may sit a hundredth
    # off the exact value; float32 keeps seven
    # (a variance of twenty float32 values can sit nine units in the last
    # place off, 1.9e-6 at a value of 1.8)
    tol = {np.float16: 1e-2, np.float32: 1e-5, np.float64: 1e-10}[dtype]
    assert abs(float(actual[0]) - float(desired[0])) < tol


@pytest.mark.parametrize("func", ["var", "std", "nanvar", "nanstd"])
@pytest.mark.parametrize("ddof", [1, 2, 3])
@pytest.mark.parametrize("fill_value", [None, -1.0], ids=["default", "explicit"])
def test_group_without_degrees_of_freedom_takes_fill_value(impl, func, ddof, fill_value):
    """A group with fewer values than ``ddof`` asks for takes the fill value, like a poisoned group."""
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    kwargs = {} if fill_value is None else {"fill_value": fill_value}
    actual = np.asarray(impl.aggregate(group_idx, a, func=func, ddof=ddof, **kwargs))
    desired = np.asarray(aggregate_ref(group_idx, a, func=func, ddof=ddof, **kwargs))
    np.testing.assert_allclose(actual, desired, equal_nan=True)


@not_purepy("pure python takes no axis")
def test_cumsum_accuracy(impl):
    array = np.array([0.00000000e00, 0.00000000e00, 0.00000000e00, 3.27680000e04, 9.99999975e-06])
    group_idx = np.array([0, 0, 0, 0, 1])

    actual = impl.aggregate(group_idx, array, axis=-1, func="cumsum")
    desired = array
    np.testing.assert_allclose(actual, desired)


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
    [{}, {"fill_value": 1}, {"dtype": float}, {"skip_negative_idx": True}],
    ids=["default", "fill", "dtype", "skip"],
)
@pytest.mark.parametrize("values", list(_RUNNING_VALUES))
@pytest.mark.parametrize("func", ["cumsum", "nancumsum", "cumprod", "nancumprod", "cummax", "nancummax", "cummin", "nancummin"])
def test_running_functions_match_reference(impl, func, values, call):
    # the running sum, product and extremes of every group against the group
    # loop, in the dtype the package resolves for them: the sum widened by the rows,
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
# 0 + -0.0 and (1+0j) * (-0-2j) would lose its sign
_SIGNED_ZEROS = [
    pytest.param(np.array([-0.0]), id="float64"),
    pytest.param(np.array([-0.0], dtype=np.float32), id="float32"),
    pytest.param(np.array([complex(-0.0, -2.0)]), id="complex128"),
    pytest.param(np.array([complex(-0.0, -0.0)], dtype=np.complex64), id="complex64"),
]


@pytest.mark.parametrize("values", _SIGNED_ZEROS)
@pytest.mark.parametrize("func", ["cumsum", "nancumsum", "cumprod", "nancumprod"])
def test_running_value_keeps_the_sign_of_a_zero(impl, func, values):
    group_idx = np.zeros(values.size, dtype=int)
    actual = np.asarray(impl.aggregate(group_idx, values, func=func), dtype=values.dtype)
    desired = aggregate_ref(group_idx, values, func=func)
    np.testing.assert_array_equal(actual, desired)
    for part in (np.real, np.imag):
        np.testing.assert_array_equal(np.signbit(part(actual)), np.signbit(part(desired)))


def _samples(values, group_idx, *, id):
    """The row of the samples of a trapezoid and their labels, both as arrays."""
    return pytest.param(np.array(group_idx), np.array(values), id=id)


# the samples of a trapezoid are integrated in the order they appear in: one sample integrates to zero, a group
# without one takes the fill
_FINITE_SAMPLES = [
    _samples([1.0, 5.0, 2.0, 2.0, 8.0, 7.0, 9.0, 3.0, 4.0], [0, 0, 0, 1, 1, 2, 4, 4, 4], id="finite"),
]

# a nan inside a group and last in one: the plain form answers nan, the nan form leaves it out
_NAN_SAMPLES = [
    _samples([1.0, 5.0, np.nan, 2.0, 8.0, 7.0, 9.0, np.nan, 3.0], [0, 0, 0, 1, 1, 2, 4, 4, 4], id="nan"),
]

# an infinity first, last, at both ends of one sign and of both, alone, between finite samples and beside a nan,
# which the nan form leaves out
_INFINITE_SAMPLES = [
    _samples([np.inf, -np.inf, 7.0, 1.0, 2.0, 5.0], [0, 1, 0, 1, 1, 3], id="infinity first"),
    _samples([7.0, 1.0, np.inf, 2.0, -np.inf, 5.0], [0, 1, 0, 1, 1, 3], id="infinity last"),
    _samples([np.inf, 1.0, -np.inf, 2.0, np.inf, -np.inf, 5.0], [0, 0, 1, 1, 0, 1, 3], id="infinities at both ends"),
    _samples([np.inf, 1.0, -np.inf, -np.inf, np.inf, 5.0], [0, 0, 0, 1, 1, 3], id="opposite infinities at the ends"),
    _samples([np.inf, -np.inf, 3.0, 5.0], [0, 1, 1, 3], id="infinity alone"),
    _samples([1.0, np.inf, 2.0, 1.0, -np.inf, np.inf, 2.0, 5.0], [0, 0, 0, 1, 1, 1, 1, 3], id="infinity between"),
    _samples([np.nan, 3.0, np.inf, np.inf, np.nan, -np.inf, 5.0], [0, 0, 0, 1, 1, 1, 3], id="infinity beside a nan"),
]

# the rows of the trapezoid: the labels and the samples
_TRAPEZOID_CASES = [
    *_FINITE_SAMPLES,
    *_NAN_SAMPLES,
    *_INFINITE_SAMPLES,
]


@pytest.mark.parametrize("dx", [1.0, -2.0, 0.0])
@pytest.mark.parametrize("func", ["trapezoid", "nantrapezoid"])
@pytest.mark.parametrize(("group_idx", "values"), _TRAPEZOID_CASES)
def test_trapezoid_matches_reference(impl, group_idx, values, func, dx):
    """The trapezoidal integral of every group against the group loop: an infinity at an end of a group is its
    integral, a nan where the opposite infinity is among its samples too or ``dx`` is 0."""
    actual = impl.aggregate(group_idx, values, func=func, dx=dx, fill_value=-1.0)
    with np.errstate(all="ignore"):
        desired = aggregate_ref(group_idx, values, func=func, dx=dx, fill_value=-1.0)
    np.testing.assert_allclose(actual, desired)


# the groups are sorted one by one, whatever the order of their labels
_SORT_OF_DESCENDING_LABELS = [
    pytest.param(np.array([3, 3, 3, 2, 2, 2, 1, 1, 1]), np.array([3, 2, 1, 3, 4, 5, 5, 10, 1]), id="groups descending"),
]

# a nan, which numpy orders as the largest value, is last in its group whatever the order - the descending pass
# flips the ordered part of a group alone, and the builtin sorted of pure python compares a nan neither way
_SORT_WITH_NAN = [
    pytest.param(np.array([0, 0, 0, 0, 1, 1]), np.array([np.nan, 2.0, 1.0, np.nan, np.nan, 0.5]), id="nan"),
]

# values whose order cannot be reversed by negating them: the smallest value of a signed dtype survives negation as
# itself, a zero of an unsigned one stays the smallest key, and flags cannot be negated at all
_SORT_OF_VALUES_NEGATION_DOES_NOT_REVERSE = [
    pytest.param(np.zeros(4, dtype=int), np.array([-128, 5, 0, -3], dtype=np.int8), id="int8-min"),
    pytest.param(np.zeros(4, dtype=int), np.array([3, 1, 0, 200], dtype=np.uint8), id="uint8-zero"),
    pytest.param(np.zeros(4, dtype=int), np.array([1, 0, 2**63, 2], dtype=np.uint64), id="uint64-zero"),
    pytest.param(np.zeros(3, dtype=int), np.array([True, False, True]), id="bool"),
]

# the rows of the sort, each sorted in both orders: the labels and the values
_SORT_CASES = [
    *_SORT_OF_DESCENDING_LABELS,
    *_SORT_WITH_NAN,
    *_SORT_OF_VALUES_NEGATION_DOES_NOT_REVERSE,
]


@pytest.mark.parametrize("reverse", [False, True], ids=["normal", "reverse"])
@pytest.mark.parametrize(("group_idx", "values"), _SORT_CASES)
def test_sort_matches_reference(impl, group_idx, values, reverse):
    actual = impl.aggregate(group_idx, values, func="sort", reverse=reverse)
    np.testing.assert_array_equal(np.asarray(actual), aggregate_ref(group_idx, values, func="sort", reverse=reverse))


# the answers checked by hand of small groups, each part's input bound once above its rows: the mean of groups never
# named among them; an extreme two values of a group share is named by its first position, and a group never named
# takes the fill value
_in_groups_0_and_3 = functools.partial(checked, group_idx=np.array([0, 0, 0, 0, 3, 3, 3, 3]))
_ties_in_groups_0_and_3 = functools.partial(_in_groups_0_and_3, np.array([4, 4, 3, 1, 10, 9, 9, 11]), fill_value=-1)
_HAND_CHECKED_MEAN_AND_POSITIONS = [
    _in_groups_0_and_3(np.arange(8), "mean", [1.5, np.nan, np.nan, 5.5], id="mean"),
    _ties_in_groups_0_and_3("argmax", [0, -1, -1, 7], id="argmax of ties"),
    _ties_in_groups_0_and_3("argmin", [3, -1, -1, 5], id="argmin of ties"),
]

# an infinity is a value of its own, and the extreme of a group of them is the infinity
_in_three_groups = functools.partial(checked, group_idx=np.array([0, 1, 2, 0, 1, 2]), fill_value=-1)
_negative_infinities = functools.partial(_in_three_groups, np.array([-np.inf, 0, -np.inf, -np.inf, 0, 0]))
_positive_infinities = functools.partial(_in_three_groups, np.array([np.inf, 0, np.inf, np.inf, 0, 0]))
_HAND_CHECKED_INFINITIES = [
    _negative_infinities("max", [-np.inf, 0, 0], id="max of negative infinities"),
    _negative_infinities("argmax", [0, 1, 5], id="argmax of negative infinities"),
    _positive_infinities("min", [np.inf, 0, 0], id="min of positive infinities"),
    _positive_infinities("argmin", [0, 1, 5], id="argmin of positive infinities"),
]


def _reversed_in_a_group(values, desired, *, id):
    """The row of the descending sort of values in one group and its result checked by hand."""
    return checked(values, "sort", desired, group_idx=np.zeros(values.size, dtype=int), reverse=True, id=id)


# the groups are sorted one by one, whatever the order of their labels; the descending order comes from no negation
# of the values: the smallest value of a signed dtype survives negation as itself, a zero of an unsigned one stays
# the smallest key, and flags cannot be negated at all
_sort_of_descending_labels = functools.partial(
    checked, np.array([3, 2, 1, 3, 4, 5, 5, 10, 1]), "sort", group_idx=np.array([3, 3, 3, 2, 2, 2, 1, 1, 1])
)
_HAND_CHECKED_SORTS = [
    _sort_of_descending_labels([1, 2, 3, 3, 4, 5, 1, 5, 10], reverse=False, id="sort, reverse False"),
    _sort_of_descending_labels([3, 2, 1, 5, 4, 3, 10, 5, 1], reverse=True, id="sort, reverse True"),
    _reversed_in_a_group(np.array([-128, 5, 0, -3], dtype=np.int8), [5, 0, -3, -128], id="sort reverse int8-min"),
    _reversed_in_a_group(np.array([3, 1, 0, 200], dtype=np.uint8), [200, 3, 1, 0], id="sort reverse uint8-zero"),
    _reversed_in_a_group(np.array([1, 0, 2**63, 2], dtype=np.uint64), [2**63, 2, 1, 0], id="sort reverse uint64-zero"),
    _reversed_in_a_group(np.array([True, False, True]), [True, True, False], id="sort reverse bool"),
]

_HAND_CHECKED_CALLS = [*_HAND_CHECKED_MEAN_AND_POSITIONS, *_HAND_CHECKED_INFINITIES, *_HAND_CHECKED_SORTS]


@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs", "desired"), _HAND_CHECKED_CALLS)
def test_hand_checked_answers(impl, group_idx, values, func, kwargs, desired):
    """Every backend answers the values checked by hand of a small case."""
    actual = impl.aggregate(group_idx, values, func=func, **kwargs)
    np.testing.assert_array_equal(np.asarray(actual), desired)


@pytest.mark.parametrize("size", [1, 2, 3, 8, 16, 31, 32, 33, 40, 500, 5000])
@pytest.mark.parametrize(
    "dtype",
    # a big-endian column answers as the native one
    [np.float64, np.dtype(">f8"), np.float32, np.float16, np.int64, np.uint8, np.bool_],
    ids=["float64", "big-endian float64", "float32", "float16", "int64", "uint8", "bool"],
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


def test_reference_returns_empty_result_for_input_without_value():
    """The group loop has no group to ask for the dtype of an empty answer."""
    actual = aggregate_ref(np.array([], dtype=np.intp), np.array([], dtype=np.float32), func="cumsum", size=3)
    assert actual.shape == (0,)
    assert actual.dtype == np.float32
