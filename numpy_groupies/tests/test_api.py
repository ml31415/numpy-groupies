"""The calling contract of ``aggregate``, run against every backend.

Arguments are validated the same way everywhere, the shape of the output
follows ``size`` (or the labels), an absent group takes the fill value of its
function, and whatever is not a plain group reduction (a list, a callable, a
single value instead of a column) behaves like it does in numpy.
"""

import functools
import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numba as nb
import numpy as np
import pytest

from numpy_groupies import LossyConversionError, OutOfRangeError, npg_numpy, npg_purepy
from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import default_fill_values, has_one_result_per_item, has_position_result
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.registry import fill_value_key, function_names
from numpy_groupies.tests.helpers import (
    ALONG_AXIS,
    FLAT,
    PYTHON_TYPE_OF_KIND,
    TWO_DIMENSIONS,
    assert_equal_by_parts,
    assert_requested_dtype,
    assert_same_result,
    deselect_when,
    func_list,
    is_numba,
    is_numpy_dtype_for_purepy,
    is_purepy,
    not_purepy,
    numpy_dtypes_not_purepy,
    xfail_when,
)
from numpy_groupies.validation import (
    CALLABLE_TAKES_NO_ARGUMENT,
    FILL_NONE_NOT_HELD,
    FILL_NOT_COUNT,
    FILL_NOT_POSITION,
    FUNC_NOT_A_FUNCTION,
    FUNCTION_TAKES_NO_ARGUMENT,
    OUT_ONLY_NUMBA,
    PUREPY_DTYPE_NOT_PYTHON_NUMBER,
    PUREPY_INTEGER_BEYOND_FLOATS,
    PUREPY_SIZE_NOT_ARRAY,
    RESULT_BEYOND_MEMORY,
    TEMPORAL_VALUES_NOT_SUPPORTED,
)

# the one-out-per-item functions (the cumulative ones, sort) have nothing to fill an absent
# group with - see test_one_out_per_in_cannot_fill in test_axis.py
# the topk answers a row per group, and the test below compares the row with
# the fill value - one value against many - so the topk is measured by the
# test of the fill value against the group loop instead
default_fill_funcs = tuple(fn for fn in func_list if "cum" not in fn and fn not in ("sort", "topk"))


def _first_value(group):
    return group[0]


# every spelling of "one value instead of a column": python numbers carry no
# dtype at all, numpy scalars and 0d arrays carry their own
scalar_input_values = [
    pytest.param(1, id="python int"),
    pytest.param(2.5, id="python float"),
    pytest.param(True, id="python bool"),
    pytest.param(np.float64(2.5), id="float64"),
    pytest.param(np.float32(2.5), id="float32"),
    pytest.param(np.int64(3), id="int64"),
    pytest.param(np.complex64(2.5 + 1j), id="complex64"),
    pytest.param(np.array(2.5), id="0d float64"),
    pytest.param(np.array(np.float32(2.5)), id="0d float32"),
    pytest.param(np.array(True), id="0d bool"),
]


def test_preserve_missing(impl):
    actual = impl.aggregate(np.array([0, 1, 3, 1, 3]), np.arange(101, 106, dtype=int))
    np.testing.assert_array_equal(actual, np.array([101, 206, 0, 208]))
    if not is_purepy(impl):
        # the pure python implementation derives no dtype of its own
        assert "int" in actual.dtype.name


# labels of another byte order answer as the native ones
@pytest.mark.parametrize("group_idx_type", [int, "uint32", "uint64", ">u4"])
def test_uint_group_idx(impl, group_idx_type):
    group_idx = np.array([1, 1, 2, 2, 2, 2, 4, 4], dtype=group_idx_type)
    actual = impl.aggregate(group_idx, np.ones(group_idx.size, dtype=int), dtype=int)
    np.testing.assert_array_equal(actual, np.array([0, 2, 4, 0, 2]))
    assert_requested_dtype(impl, actual, int)


def test_start_with_offset_prod(impl):
    group_idx = np.array([2, 2, 4, 4, 4, 7, 7, 7])
    actual = impl.aggregate(group_idx, group_idx, func=np.prod, dtype=int)
    np.testing.assert_array_equal(actual, np.array([1, 1, 4, 1, 64, 1, 1, 343]))


def test_create_lists(impl):
    actual = impl.aggregate(np.array([0, 1, 3, 1, 3]), np.arange(101, 106, dtype=int), func=list)
    np.testing.assert_array_equal(np.array(actual[0]), np.array([101]))
    assert len(actual[2]) == 0
    np.testing.assert_array_equal(np.array(actual[3]), np.array([103, 105]))


@pytest.mark.parametrize("func", default_fill_funcs, ids=lambda x: getattr(x, "__name__", x))
def test_default_fill_value_of_float16_result(impl, func):
    """The default fill of a float16 answer lands in float16 for every function."""
    # group 1 has no items at all, so it takes the function specific default
    group_idx = np.array([0, 0, 2, 2])
    a = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float16)

    actual = impl.aggregate(group_idx, a, func=func, size=3)
    if isinstance(actual, list) and isinstance(actual[0], list):
        # the array function gives a list of lists, which no ndarray accepts
        assert len(actual[1]) == 0
        return

    actual = np.asarray(actual)
    desired = default_fill_value(func, actual.dtype)
    if isinstance(desired, list):
        assert len(actual[1]) == 0
    else:
        # nan is only equal to itself in the eyes of this test
        assert actual[1] == desired or (actual[1] != actual[1] and desired != desired)


@pytest.mark.parametrize(
    ["func", "dtype", "desired"],
    [
        # the counts and the flags
        ("len", "int64", 0),
        ("nunique", "int64", 0),
        ("all", "bool", False),
        ("any", "bool", False),
        ("allnan", "bool", False),
        ("anynan", "bool", False),
        # the sums and the products
        ("sum", "int64", 0),
        ("prod", "int64", 1),
        ("sumofsquares", "int64", 0),
        ("trapezoid", "float64", 0),
        # the positions
        ("argmax", "int64", -1),
        ("argmin", "int64", -1),
        # the sequences
        ("array", "object", []),
        ("sort", "object", []),
        # the running values
        ("cumsum", "float64", 0),
        ("cumprod", "float64", 1),
        ("cummax", "float64", 0),
        ("cummin", "float64", 0),
        # the averages and the order statistics: a nan, where the answer can
        # hold one
        ("mean", "float64", np.nan),
        ("median", "float64", np.nan),
        ("quantile", "float64", np.nan),
        ("percentile", "float64", np.nan),
        ("var", "float64", np.nan),
        ("std", "float64", np.nan),
        ("skew", "float64", np.nan),
        ("kurt", "float64", np.nan),
        ("min", "float64", np.nan),
        ("max", "float64", np.nan),
        ("first", "float64", np.nan),
        ("last", "float64", np.nan),
        ("topk", "float64", np.nan),
        ("mode", "float64", np.nan),
        # an integer output cannot hold a nan, so those keep the
        # conservative 0
        ("mean", "int64", 0),
        ("median", "int64", 0),
        ("var", "int64", 0),
        ("std", "int64", 0),
        ("skew", "int64", 0),
        ("kurt", "int64", 0),
        ("min", "int64", 0),
        ("max", "int64", 0),
        ("first", "int64", 0),
        ("last", "int64", 0),
        ("topk", "int64", 0),
        ("mode", "int64", 0),
        # the nan variants inherit the default of the function they skip the
        # nans of
        ("nanmean", "float64", np.nan),
        ("nanmedian", "float64", np.nan),
        ("nanquantile", "float64", np.nan),
        ("nanpercentile", "float64", np.nan),
        ("nanvar", "float64", np.nan),
        ("nanstd", "float64", np.nan),
        ("nanskew", "float64", np.nan),
        ("nankurt", "float64", np.nan),
        ("nanmin", "float64", np.nan),
        ("nanmax", "float64", np.nan),
        ("nanfirst", "float64", np.nan),
        ("nanlast", "float64", np.nan),
        ("nansum", "int64", 0),
        ("nanprod", "int64", 1),
        ("nansumofsquares", "int64", 0),
        ("nantrapezoid", "float64", 0),
        ("nanlen", "int64", 0),
        ("nannunique", "int64", 0),
        ("nanargmin", "int64", -1),
        ("nanargmax", "int64", -1),
        ("nanall", "bool", False),
        ("nanany", "bool", False),
        ("nancumsum", "float64", 0),
        ("nancumprod", "float64", 1),
        ("nancummax", "float64", 0),
        ("nancummin", "float64", 0),
        # the dtype in any spelling numpy reads: a scalar type, a short name, a python type
        (_first_value, np.float32, np.nan),
        (_first_value, np.complex64, complex(np.nan, np.nan)),
        (_first_value, "f4", np.nan),
        (_first_value, object, np.nan),
        ("max", np.float16, np.nan),
        ("max", np.int32, 0),
    ],
)
def test_default_fill_value_table(func, dtype, desired):
    """The default fill of every function: a nan where the answer holds one,
    else the neutral value of the operation (0 of a sum, 1 of a product, False of a flag)."""
    # comparing by repr because neither nan nor the empty sequence compare
    # equal to themselves
    assert repr(default_fill_value(func, dtype)) == repr(desired)


def test_every_function_of_registry_has_default():
    """Every function of the registry has a default of its own; a nan variant shares the one of its plain form."""
    for name in function_names():
        assert fill_value_key(name) in default_fill_values, name


@pytest.mark.parametrize(["func", "fill_value"], [(np.array, None), (np.sum, -1)], ids=["array", "sum"])
def test_fill_value(impl, func, fill_value):
    group_idx = np.array([0, 2, 2], dtype=int)
    actual = impl.aggregate(
        group_idx,
        np.arange(len(group_idx), dtype=int),
        func=func,
        fill_value=fill_value,
    )
    assert actual[1] == fill_value


@pytest.mark.parametrize("fills", [(5, 5.0, 5 + 0j), (5 + 0j, 5.0, 5)], ids=["int first", "complex first"])
def test_fill_value_is_its_own_whatever_was_asked_before(impl, fills):
    """A fill value is asked as it is, after an equal one of another type as
    well - ``5 == 5.0 == 5 + 0j``, and a sum of integers in int64 takes each
    of them as the integer 5 by its value."""
    group_idx = np.array([0, 2])
    kwargs = {"func": "sum", "dtype": int}
    for fill_value in fills:
        actual = impl.aggregate(group_idx, np.array([1, 2]), fill_value=fill_value, **kwargs)
        desired = aggregate_ref(group_idx, np.array([1, 2]), fill_value=fill_value, **kwargs)
        np.testing.assert_array_equal(actual, desired)
        assert_requested_dtype(impl, actual, int)


@pytest.mark.parametrize("value", scalar_input_values)
@pytest.mark.parametrize("func", ["sum", "prod", "mean", pytest.param(_first_value, id="callable")])
def test_scalar_input(impl, func, value):
    group_idx = np.arange(0, 100, dtype=int).repeat(5)
    if func not in ("sum", "prod"):
        with pytest.raises((ValueError, NotImplementedError)):
            impl.aggregate(group_idx, value, func=func)
    else:
        actual = impl.aggregate(group_idx, value, func=func)
        desired = impl.aggregate(group_idx, np.full(group_idx.size, value), func=func)
        np.testing.assert_array_equal(actual, desired)


# sequences of numpy scalars and of strings, each of a dtype with a path of its own
_SEQUENCES = [
    ("sum", [np.float16(1.5), np.float16(2), np.float16(3)]),
    ("max", [np.datetime64(1, "D"), np.datetime64("NaT", "D"), np.datetime64(3, "D")]),
    ("sum", [np.timedelta64(1, "s"), np.timedelta64(2, "s"), np.timedelta64(3, "s")]),
    ("len", ["a", "bb", "c"]),
    ("mean", (np.longdouble(2**53 + 1), np.longdouble(-(2**53)), np.longdouble(3))),
]


@not_purepy("pure python answers the python values of a sequence, not the array numpy reads of it")
@pytest.mark.parametrize(("func", "values"), _SEQUENCES, ids=[type(values[0]).__name__ for _, values in _SEQUENCES])
def test_sequence_of_values_is_answered_as_its_array(impl, func, values):
    """A list or a tuple of values is answered as the array numpy reads of it, whatever its dtype."""
    group_idx = np.array([0, 0, 2])
    actual = impl.aggregate(group_idx, values, func=func)
    desired = aggregate_ref(group_idx, np.asarray(values), func=func)
    assert actual.dtype == desired.dtype
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    "func",
    ["sum", "mean", "min", "max", "median", "std", "var", "first", "last", "cumsum", "array", "sort"],
)
def test_input_arrays_are_not_touched(impl, rng, func):
    """No implementation writes into the data it aggregates, writable or read-only."""
    group_idx = rng.integers(0, 4, 100)
    a = rng.random(100)

    for readonly in (False, True):
        idx = group_idx.copy()
        values = a.copy()
        if readonly:
            idx.flags.writeable = False
            values.flags.writeable = False
        before = (idx.tobytes(), values.tobytes())
        impl.aggregate(idx, values, func=func, size=4)
        assert (idx.tobytes(), values.tobytes()) == before


@not_purepy("pure python takes no axis")
def test_custom_callable(impl, rng):
    def custom_callable(x):
        return x.sum()

    size = (10,)
    axis = -1

    group_idx = np.zeros(size, dtype=int)
    a = rng.standard_normal(size)

    desired = a.sum(axis=axis, keepdims=True)
    actual = impl.aggregate(group_idx, a, axis=axis, func=custom_callable, fill_value=0)
    assert actual.ndim == a.ndim

    np.testing.assert_allclose(actual, desired)


def test_callable_of_caller_runs_as_is(impl):
    """A callable of the caller is called as it is, also one named like a function of the package."""

    def len(x):
        return 42.0

    group_idx = np.array([0, 0, 1])
    a = np.array([1.0, 2.0, 3.0])
    actual = impl.aggregate(group_idx, a, func=len)
    assert np.asarray(actual)[0] == 42.0


def test_custom_callable_gets_values_in_order_of_input(impl):
    """The values of a group reach the callable in the order they appear in
    the input - the backends group them in different ways (the numba one
    counts them into blocks, the numpy ones sort them), and the order has to
    come out the same everywhere."""
    group_idx = np.array([0, 1, 0, 1, 0])
    a = np.array([1.0, 10.0, 2.0, 11.0, 3.0])

    def first_and_last(x):
        return x[0] + 10 * x[-1]

    actual = impl.aggregate(group_idx, a, func=first_and_last)
    np.testing.assert_allclose(actual, [31.0, 120.0])


@dataclass
class _Spread:
    """The spread of a group as an unhashable object: a dataclass with ``eq=True`` has no ``__hash__``."""

    def __call__(self, x):
        return float(np.max(x) - np.min(x))


class _SpreadObject:
    """The spread of a group as a hashable object, still no function numba compiles."""

    def __call__(self, x):
        return float(np.max(x) - np.min(x))


def _spread(x):
    return x.max() - x.min()


def _spread_of_fractions(x):
    """The spread of a group in fractions, a library numba does not compile."""
    return float(max(map(Fraction, x)) - min(map(Fraction, x)))


# (callable object, keywords of the call): an unhashable object (no key of the
# dispatch table), a hashable one, a partial and a numpy function no name stands
# for; numba compiles none of them and hands them to numpy
_CALLABLE_OBJECTS = [
    (_Spread, {"size": 2}),
    (_Spread, {"size": 2, "dtype": complex}),
    (_Spread, {"axis": 0}),
    (_SpreadObject, {"size": 2}),
    (_SpreadObject, {"size": 3, "fill_value": -1.0}),
    (lambda: np.ptp, {"size": 2}),
    (lambda: functools.partial(np.percentile, q=50), {"size": 2}),
]

# functions compiled with numba: numba calls them from its compiled loop, with
# their options and with an explicit signature of another layout; one of object
# mode and a parallel one its loop cannot call, and numba hands them to numpy
_COMPILED_FUNCTIONS = [
    (lambda: nb.njit(_spread), {"size": 2}),
    (lambda: nb.njit(fastmath=True, nogil=True)(_spread), {"size": 3, "fill_value": -1.0}),
    (lambda: nb.njit("float64(float64[:])")(_spread), {"size": 2, "dtype": complex}),
    (lambda: nb.jit(forceobj=True)(_spread), {"size": 2}),
    (lambda: nb.njit(parallel=True)(_spread), {"size": 2}),
]

# a function of python numba fails to compile for the values: numba hands it to numpy, with the dtype it
# infers from the answers and with one asked for
_UNCOMPILABLE_FUNCTIONS = [
    (lambda: _spread_of_fractions, {"size": 2}),
    (lambda: _spread_of_fractions, {"size": 2, "dtype": complex}),
]


@pytest.mark.parametrize(("factory", "kwargs"), _CALLABLE_OBJECTS + _COMPILED_FUNCTIONS + _UNCOMPILABLE_FUNCTIONS)
@deselect_when(
    lambda impl, factory: is_purepy(impl) and any(factory is row[0] for row in _COMPILED_FUNCTIONS),
    reason="pure python hands a group as a list, which a compiled function takes as a reflected list at best",
)
@deselect_when(lambda impl, kwargs: is_purepy(impl) and "axis" in kwargs, reason="pure python takes no axis")
def test_callable_object_of_caller_is_run(impl, factory, kwargs):
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    func = factory()
    actual = impl.aggregate(group_idx, a, func=func, **kwargs)
    # the flat call is the one along the axis of the 1-d values
    along_axis = {"axis": 0, **kwargs}
    desired = aggregate_ref_along_axis(group_idx, a, func=func, **along_axis)
    assert_requested_dtype(impl, actual, desired.dtype)
    np.testing.assert_array_equal(np.asarray(actual), desired)


def _unknown_attribute(x):
    return x.nonexistent


def _first_two_values(x):
    return x[0], x[1]


@pytest.mark.parametrize(
    ("func", "error"),
    [(_unknown_attribute, AttributeError), (_first_two_values, ValueError)],
    ids=["fails to compile", "tuple result"],
)
@deselect_when(
    lambda impl, func: is_purepy(impl) and func is _first_two_values,
    reason="pure python returns whatever the callable returns",
)
def test_callable_handed_to_numpy_raises_error_of_numpy(impl, func, error):
    """A callable numba fails to compile, or whose result its loop cannot store, raises the error numpy raises
    in every implementation: numba hands it to numpy."""
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    with pytest.raises(error):
        impl.aggregate(group_idx, a, func=func, size=2)


@pytest.mark.parametrize(
    "func",
    [42, "no_such_function", [1, 2], {"a": 1}, np.array([1.0])],
    ids=["int", "unknown name", "list", "dict", "array"],
)
def test_func_named_nothing_says_same_everywhere(impl, func):
    # whether a func cannot be a key of the dispatch table or only is no key of
    # it makes no difference to the answer: the table is no mistake the caller
    # made, and no implementation is entitled to report it as one
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    with pytest.raises(ValueError, match=re.escape(FUNC_NOT_A_FUNCTION.format(func=func))):
        impl.aggregate(group_idx, a, func=func, size=2)


@pytest.mark.parametrize("order", ["C", "F"])
def test_array_ordering(impl, order, size=10):
    mat = np.zeros((size, size), order=order, dtype=float)
    mat.flat[:] = np.arange(size * size)
    assert impl.aggregate(np.zeros(size, dtype=int), mat[0, :], order=order)[0] == sum(range(size))


def test_no_negative_indices(impl):
    for pos in (0, 10, -1):
        group_idx = np.arange(5).repeat(5)
        group_idx[pos] = -1
        with pytest.raises(ValueError):
            impl.aggregate(group_idx, np.arange(len(group_idx)))


# the empty labels and values of every kind: an empty list of labels names no label of
# floats, numpy's dtype of it, but the empty labels; the dates and the strings are
# asked of the functions that take every kind of value
_FLOATS, _LISTS, _DATES, _STRINGS = "floats", "lists", "dates", "strings"
_EMPTY_INPUTS = {
    _FLOATS: (np.array([], dtype=int), np.array([], dtype=float)),
    _LISTS: ([], []),
    _DATES: (np.array([], dtype=int), np.array([], dtype="M8[s]")),
    _STRINGS: (np.array([], dtype=int), np.array([], dtype="U3")),
}
_EVERY_KIND_FUNCS = ("min", "first", "argmax", "nunique", "len", "sort")


def _is_untaken_empty_labels_case(impl, func, size, layout, values):
    """Whether no implementation takes the case, or another case asks it already."""
    # the values but floats are asked of the functions that take every kind of value, flat and along an
    # axis; the labels of two dimensions reach the same flat labels for every kind of value
    if values != _FLOATS and (func not in _EVERY_KIND_FUNCS or layout == TWO_DIMENSIONS):
        return True
    # pure python takes no axis, no labels of two dimensions and no dates
    if is_purepy(impl) and (layout != FLAT or values == _DATES):
        return True
    # the topk takes no labels of an axis or of two dimensions
    if layout != FLAT and func == "topk":
        return True
    # an answer per row has no row for a cell of a size of two dimensions: refused
    if layout == TWO_DIMENSIONS and has_one_result_per_item(func) and size is not None:
        return True
    # the list of no rows of pure python has no width of a row to compare
    return is_purepy(impl) and func == "topk" and size is None


@deselect_when(_is_untaken_empty_labels_case, reason="see _is_untaken_empty_labels_case")
@pytest.mark.parametrize("values", list(_EMPTY_INPUTS))
@pytest.mark.parametrize("layout", [FLAT, ALONG_AXIS, TWO_DIMENSIONS])
@pytest.mark.parametrize("size", [None, 3])
@pytest.mark.parametrize("func", func_list)
def test_empty_labels_match_the_reference(impl, func, size, layout, values):
    """Empty labels answer: the fill of every group of the size, no group without one, an empty array of
    a function that answers per row - flat, along an axis, where the other dimension stays, and in two
    dimensions, a row of no label per dimension. Pure python answers the fill in the kind of the answer."""
    group_idx, a = _EMPTY_INPUTS[values]
    if layout == FLAT:
        actual = impl.aggregate(group_idx, a, func=func, size=size)
        desired = aggregate_ref(group_idx, a, func=func, size=size)
        if is_purepy(impl):
            assert_requested_dtype(impl, actual, desired.dtype)
    elif layout == TWO_DIMENSIONS:
        group_idx = np.empty((2, 0), dtype=int)
        size = None if size is None else (size, size + 1)
        actual = impl.aggregate(group_idx, a, func=func, size=size)
        desired = aggregate_ref(group_idx, a, func=func, size=size)
        assert actual.shape == desired.shape
    else:
        a = np.zeros((2, 0), dtype=np.asarray(a).dtype)
        actual = impl.aggregate(group_idx, a, func=func, size=size, axis=1)
        desired = aggregate_ref_along_axis(group_idx, a, func=func, size=size, axis=1)
    assert_same_result(actual, desired, func)


def test_parameter_missing(impl):
    with pytest.raises(TypeError):
        impl.aggregate(np.arange(5))


def test_shape_mismatch(impl):
    with pytest.raises(ValueError):
        impl.aggregate(np.array((1, 2, 3)), np.array((1, 2)))


# the input the validation of the package refuses - the words are the ones of
# ``numpy_groupies.validation``, and every path into a computation says the
# same ones.
_VALIDATION_CASES = [
    # (name, group_idx, a, kwargs, error, message)
    ("axis too large", np.array([0, 1]), np.zeros((2, 2)), {"axis": 5}, ValueError, "axis arg too large"),
    (
        "a of two dimensions without an axis",
        np.array([0, 1]),
        np.zeros((2, 2)),
        {},
        ValueError,
        "must be scalar or 1 dimensional",
    ),
    (
        "labels of another shape than the values",
        np.zeros((2, 3), dtype=int),
        np.zeros((2, 2)),
        {"axis": 0},
        ValueError,
        "cannot be broadcast",
    ),
    (
        "a sequence of sizes with flat labels",
        np.array([0, 1]),
        np.array([1.0, 2.0]),
        {"size": (2,)},
        ValueError,
        "output size must be scalar",
    ),
    (
        "a sequence of sizes of another length",
        np.zeros((2, 2), dtype=int),
        np.array([1.0, 2.0]),
        {"size": (2, 2, 2)},
        ValueError,
        "output dimensions specified",
    ),
    # one row of labels per dimension of the answer is as deep as labels ever
    # go - a dimension beyond that names no group in any backend
    (
        "labels of three dimensions",
        np.zeros((2, 2, 3), dtype=int),
        np.array([1.0, 2.0, 3.0]),
        {},
        ValueError,
        "or 2-D with one row",
    ),
    (
        "labels nested three deep in a list",
        [[[0, 1]]],
        np.array([1.0, 2.0]),
        {},
        ValueError,
        "or 2-D with one row",
    ),
    (
        "labels of three dimensions and the sizes they would ask for",
        np.zeros((2, 2, 3), dtype=int),
        np.array([1.0, 2.0, 3.0]),
        {"size": (2, 2, 2)},
        ValueError,
        "or 2-D with one row",
    ),
    # the cells of labels of two dimensions beyond memory, counted before numpy counts them in intp
    (
        "labels of two dimensions of uint64 beyond the memory",
        np.array([[0, 2**63], [0, 1]], dtype=np.uint64),
        np.array([1.0, 2.0]),
        {},
        OutOfRangeError,
        re.escape(RESULT_BEYOND_MEMORY),
    ),
    (
        "labels that are no numbers",
        np.array([0.5, 1.0]),
        np.array([1.0, 2.0]),
        {},
        TypeError,
        "must be of integer type",
    ),
    (
        "labels that are flags",
        np.array([True, False]),
        np.array([1.0, 2.0]),
        {},
        TypeError,
        "must be of integer type",
    ),
    (
        "labels that are whole floats in a list",
        [0.0, 1.0],
        [1.0, 2.0],
        {},
        TypeError,
        "must be of integer type",
    ),
    (
        "labels that are flags in a list",
        [True, False],
        [1.0, 2.0],
        {},
        TypeError,
        "must be of integer type",
    ),
    (
        "labels beyond the size",
        np.array([0, 5]),
        np.array([1.0, 2.0]),
        {"size": 2},
        ValueError,
        "too large",
    ),
    (
        "a misspelled argument",
        np.array([0, 0, 1]),
        np.array([1.0, 2.0, 3.0]),
        {"fill_valeu": -1},
        TypeError,
        re.escape(FUNCTION_TAKES_NO_ARGUMENT.format(func="sum", argument="fill_valeu")),
    ),
    (
        "reverse, an argument of the sort, given to the topk (the numpy driver resolves its k apart)",
        np.array([0, 0, 1]),
        np.array([1.0, 2.0, 3.0]),
        {"func": "topk", "k": 1, "reverse": True},
        TypeError,
        re.escape(FUNCTION_TAKES_NO_ARGUMENT.format(func="topk", argument="reverse")),
    ),
    (
        "a keyword of a callable of the caller, called with the values of a group alone",
        np.array([0, 0, 1]),
        np.array([1.0, 2.0, 3.0]),
        {"func": _first_value, "q": 0.5},
        TypeError,
        re.escape(CALLABLE_TAKES_NO_ARGUMENT.format(func="_first_value", argument="q")),
    ),
]


@pytest.mark.parametrize(
    ("name", "group_idx", "a", "kwargs", "error", "message"),
    _VALIDATION_CASES,
    ids=[case[0] for case in _VALIDATION_CASES],
)
@deselect_when(
    lambda impl, group_idx, kwargs: (
        is_purepy(impl)
        and (
            "axis" in kwargs
            or np.ndim(group_idx) == 2
            or (np.ndim(group_idx) == 1 and not np.isscalar(kwargs.get("size", 0)))
        )
    ),
    reason="pure python takes no axis, no labels of two dimensions and no sequence of sizes",
)
def test_refused_input_is_refused_in_words_of_package(impl, name, group_idx, a, kwargs, error, message):
    """Every backend refuses the input in the words of ``numpy_groupies.validation``."""
    with pytest.raises(error, match=message):
        kwargs = {"func": "sum"} | kwargs  # a row names its own func where it is not sum
        impl.aggregate(group_idx, a, **kwargs)


@pytest.mark.parametrize(
    "values",
    [{"0": 1, "1": 2}, {1, 2}, frozenset({1, 2}), iter([1, 2]), (x for x in (1, 2))],
    ids=["dict", "set", "frozenset", "iterator", "generator"],
)
def test_pure_python_path_refuses_non_sequence_values(values):
    """The pure python path refuses values that are no sequence: a mapping or a set
    yields its keys, a generator is spent by the first look."""
    with pytest.raises(ValueError, match="must be scalar or 1 dimensional"):
        npg_purepy.aggregate(np.array([0, 1]), values, func="sum", size=2)


@pytest.mark.parametrize("dtype", ["M8[s]", "m8[s]"])
def test_pure_python_path_refuses_temporal_values(dtype):
    # it computes with python objects and has no numpy to reach their ticks
    group_idx = np.array([0, 0, 1])
    a = np.array([10, 20, 30], dtype=np.int64).view(dtype)
    with pytest.raises(NotImplementedError, match=re.escape(TEMPORAL_VALUES_NOT_SUPPORTED)):
        npg_purepy.aggregate(group_idx, a, func="min", size=2)


@pytest.mark.parametrize("fill", [np.datetime64("2000-01-01", "s"), np.timedelta64(5, "s")])
def test_pure_python_path_refuses_temporal_fill_of_numbers(fill):
    # same kind rule as the other two paths, in the same words
    group_idx = np.array([0, 0, 1])
    with pytest.raises(TypeError, match="is no number"):
        npg_purepy.aggregate(group_idx, [1, 2, 3], func="sum", size=2, fill_value=fill)


@pytest.mark.parametrize("func", ["sum", "array", _first_value], ids=["sum", "array", "callable"])
def test_pure_python_path_refuses_numpy_dtype(func):
    """A dtype of numpy is refused for every function, a named one, the collecting one and a callable of the
    caller alike: the answer is python numbers, which have no width."""
    with pytest.raises(TypeError, match=re.escape(PUREPY_DTYPE_NOT_PYTHON_NUMBER.format(dtype=np.float64))):
        npg_purepy.aggregate(np.array([0, 0]), [1.0, 2.0], func=func, dtype=np.float64)


def _compute_exact_moment(func, values):
    """The skewness or the excess kurtosis of the values by the formula of the reference, in fractions from the
    exact deviations from the mean, rounded to a float once (the square root of the skewness to 64 bits below the
    point first)."""
    n = len(values)
    mean = Fraction(sum(values), n)
    s2, s3, s4 = (sum((value - mean) ** power for value in values) for power in (2, 3, 4))
    if func.removeprefix("nan") == "skew":
        square = Fraction(n * n * (n - 1), (n - 2) ** 2) * s3**2 / s2**3
        root = Fraction(math.isqrt(square.numerator * 4**64 // square.denominator), 2**64)
        return float(root) if s3 >= 0 else -float(root)
    excess = Fraction(n * (n + 1) * (n - 1), (n - 2) * (n - 3)) * s4 / s2**2 - Fraction(
        3 * (n - 1) ** 2, (n - 2) * (n - 3)
    )
    return float(excess)


# integers float64 does not tell apart (it gives the moments of equal values, 0.0), whose deviations from the mean
# are exact in python ints; their powers and sums are exact floats (16 the sum of the squares of the skewed ones, its
# 1.5th power 64), so the moment is the exact one rounded once on any platform
_SKEWED_BEYOND_2_53 = [2**62 + offset for offset in (0, 0, 0, 0, 0, 0, 2, 2, 3, 3)]
_PEAKED_BEYOND_2_53 = [2**62 + offset for offset in (0, 4, 4, 4)]
_PEAKED_BEYOND_FLOATS = [2**1100 + offset for offset in (0, 4, 4, 4)]

# values pure python computes exactly where the reference refuses them or rounds them: python ints beyond int64,
# which numpy reads as objects, long doubles, which keep their width (float64 would sum the first group to 0), and
# the moments of ints beyond 2**53, whose deviations are exact; a float the ints give beyond the floats is the
# infinity of its sign, as a float overflow gives it, a deviation as well (a nan of the moments of ``2**1100`` and
# small ints) - no other implementation holds such ints
_EXACT_VALUES = [
    pytest.param([2**70, 1, 5], {}, [2**70 + 1, 5], id="int beyond int64"),
    pytest.param(
        np.array([2**53 + 1, -(2**53), 3], dtype=np.longdouble),
        {},
        [1.0, 3.0],
        id="long double",
        marks=pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="the long double is a float64 here"),
    ),
    pytest.param([2**1100, 1, 5], {"func": "mean"}, [math.inf, 5.0], id="mean beyond the floats"),
    pytest.param([-(2**1100), 1, 5], {"func": "nanmedian"}, [-math.inf, 5.0], id="median between two ints"),
    pytest.param([2**1100, 2**1100, 0, 5], {"func": "median"}, [math.inf, 5.0], id="median of an odd count"),
    pytest.param([-(2**1100), 0, 5], {"func": "quantile", "q": 0.25}, [-math.inf, 5.0], id="quantile"),
    pytest.param([-(2**1098), 3 * 2**1098, 5], {"func": "quantile", "q": 0.25}, [0.0, 5.0], id="quantile inside"),
    pytest.param([2**1100, 0, 5], {"func": "percentile", "method": "higher"}, [math.inf, 5.0], id="percentile"),
    pytest.param([2**1100, 1, 5], {"func": "trapezoid"}, [math.inf, 0.0], id="trapezoid"),
    pytest.param([2**1100, 0, 0, 5], {"func": "skew"}, [math.nan, math.nan], id="skew"),
    pytest.param([2**1100, 0, 0, 0, 5], {"func": "nankurt"}, [math.nan, math.nan], id="kurt"),
    pytest.param(
        [*_SKEWED_BEYOND_2_53, 5],
        {"func": "skew"},
        [_compute_exact_moment("skew", _SKEWED_BEYOND_2_53), math.nan],
        id="skew of ints beyond 2**53",
    ),
    pytest.param(
        [*_PEAKED_BEYOND_2_53, 5],
        {"func": "nankurt"},
        [_compute_exact_moment("kurt", _PEAKED_BEYOND_2_53), math.nan],
        id="kurt of ints beyond 2**53",
    ),
    pytest.param(
        [*_PEAKED_BEYOND_FLOATS, 5],
        {"func": "kurt"},
        [_compute_exact_moment("kurt", _PEAKED_BEYOND_FLOATS), math.nan],
        id="kurt of close ints beyond the floats",
    ),
    pytest.param([2**1100, 1, 5], {"dtype": float}, [math.inf, 5.0], id="sum in float"),
    pytest.param([-(2**1100), 1, 5], {"dtype": complex}, [complex(-math.inf), 5 + 0j], id="sum in complex"),
]


@pytest.mark.parametrize(("values", "kwargs", "desired"), _EXACT_VALUES)
def test_pure_python_path_computes_exactly(values, kwargs, desired):
    """The last value is a group of its own, the others are one."""
    group_idx = [0] * (len(values) - 1) + [1]
    actual = npg_purepy.aggregate(group_idx, values, **{"func": "sum"} | kwargs)
    np.testing.assert_equal(actual, desired)
    assert [type(value) for value in actual] == [type(value) for value in desired]


@pytest.mark.parametrize(
    ("values", "func"),
    [([2**1100, 1.5], "sum"), ([2**1100, 1j], "sum"), ([1j, -(2**1100)], "len")],
    ids=["float", "complex", "complex first, len"],
)
def test_pure_python_path_refuses_integer_beyond_floats(values, func):
    """A python int beyond the floats among floats or complex numbers, which are computed in floats, is out of
    their range - for every function, as the values are read before anything is computed."""
    beyond = next(value for value in values if isinstance(value, int))
    with pytest.raises(OutOfRangeError, match=re.escape(PUREPY_INTEGER_BEYOND_FLOATS.format(value=beyond))):
        npg_purepy.aggregate(np.array([0, 0]), values, func=func)


@pytest.mark.parametrize(
    ("group_idx", "size"),
    [
        ([0, 1], np.array(3)),
        ([0, 1], np.array(3.0)),
        (np.array([[0, 1], [0, 1]]), np.array([3, 2])),
    ],
    ids=["0-d", "0-d of floats", "1-d of labels of two dimensions"],
)
def test_pure_python_path_refuses_array_as_size(group_idx, size):
    """An array of numpy is no size here, of any dimension and dtype, before the labels are looked at."""
    with pytest.raises(TypeError, match=re.escape(PUREPY_SIZE_NOT_ARRAY.format(size=size))):
        npg_purepy.aggregate(group_idx, [1.0, 2.0], func="sum", size=size)


# the functions of one number a group, whose kind the reference answers
_ONE_NUMBER_FUNCS = ("sum", "first", "mode")


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint8, np.bool_, np.complex128])
@pytest.mark.parametrize(
    "func", [*_ONE_NUMBER_FUNCS, "array", "topk", _first_value], ids=[*_ONE_NUMBER_FUNCS, "array", "topk", "callable"]
)
def test_pure_python_path_returns_python_numbers(dtype, func):
    """Without a dtype the pure python path answers python numbers, not the numpy scalars of the values -
    in the sequences of a group as well; one number a group is of the kind the reference answers."""
    group_idx, a = np.array([0, 0, 1]), np.array([1, 0, 1], dtype=dtype)
    actual = npg_purepy.aggregate(group_idx, a, func=func)
    values = [value for group in actual for value in (group if isinstance(group, list) else [group])]
    assert {type(value) for value in values} <= {bool, int, float, complex}
    if func in _ONE_NUMBER_FUNCS:
        kind = aggregate_ref(group_idx, a, func=func).dtype.kind
        assert {type(value) for value in values} == {PYTHON_TYPE_OF_KIND[kind]}


def test_out_argument_is_of_numba_backend(impl):
    """Only the numba backend takes ``out=``; the others refuse it."""
    group_idx = np.array([0, 0, 1])
    a = np.array([1.0, 2.0, 3.0])
    out = np.empty(2)
    if is_numba(impl):
        ret = impl.aggregate(group_idx, a, func="sum", out=out)
        assert ret is out
        np.testing.assert_array_equal(out, [3.0, 3.0])
    else:
        with pytest.raises(NotImplementedError, match=re.escape(OUT_ONLY_NUMBA)):
            impl.aggregate(group_idx, a, func="sum", out=out)


# the fill values an explicit call is asked for, and the combos that carry
# no statement of their own: a fill value that is the default of the function
# (against the floating result the table names) is the very call the generic
# sweep runs over the block - twice the sizes, six sets of values - so those
# combos are dropped here at the collection, where they show up as
# deselected instead of as a skip at the runtime
_FILL_CASES = [
    (func, fill)
    for func in default_fill_funcs
    for fill in (0, np.nan)
    if fill != default_fill_value(func, np.float64) or fill != fill
]


@pytest.mark.parametrize(
    ("func", "fill_value"),
    _FILL_CASES,
    ids=[f"{func}-{fill}" for func, fill in _FILL_CASES],
)
def test_fill_value_matches_group_loop(impl, func, fill_value, block):
    """An absent group takes the fill value as the group loop fills it; a nan for a count,
    a flag or a position is refused before anything is computed."""
    labels, a = block.group_idx, block.a
    kwargs = {"func": func, "size": block.size, "fill_value": fill_value}
    try:
        desired = aggregate_ref(labels, a, **kwargs)
    except (TypeError, ValueError) as refusal:
        # (a nan is no position and no count - a TypeError for both)
        with pytest.raises(type(refusal)):
            impl.aggregate(labels, a, **kwargs)
    else:
        assert_same_result(impl.aggregate(labels, a, **kwargs), desired, func)


_TOTAL_INTEGERS = np.array([1, 2, 4, 8])
_TOTAL_FLOATS = np.array([1.0, 2.0, 4.0, 8.0])


@pytest.mark.parametrize(
    ("values", "dtype", "desired"),
    [
        (_TOTAL_INTEGERS, None, [3.0, np.nan, 12.0]),
        (_TOTAL_FLOATS, None, [3.0, np.nan, 12.0]),
        # a numpy scalar type is read as its dtype
        (_TOTAL_FLOATS, np.float32, [3.0, np.nan, 12.0]),
        (_TOTAL_FLOATS, np.complex64, [3.0, complex(np.nan, np.nan), 12.0]),
    ],
    ids=["integers", "floats", "float32 scalar type", "complex64 scalar type"],
)
@numpy_dtypes_not_purepy
def test_callable_of_caller_fills_absent_group_like_result(impl, values, dtype, desired):
    """An absent group of a callable of the caller takes the fill of the answer's dtype:
    float64 without ``dtype=``, so a nan; the nan of a float or complex dtype asked for, whatever its spelling."""
    group_idx = np.array([0, 0, 2, 2])  # group 1 is never named

    def total(x):
        return float(np.sum(x))

    actual = impl.aggregate(group_idx, values, func=total, dtype=dtype)
    np.testing.assert_array_equal(actual, desired)
    assert_requested_dtype(impl, actual, np.float64 if dtype is None else dtype)


def _total(group):
    return np.sum(group)


def _mean(group):
    return np.mean(group)


def _total_in_float64(group):
    return np.float64(np.sum(group))


def _is_pair(group):
    return len(group) > 1


def _n_values(group):
    return len(group)


def _half_total(group):
    return sum(group) / 2


def _real_of_a_pair(group):
    return group[0].real if len(group) > 1 else group[0]


def _a_string(group):
    return "a"


def _a_date(group):
    return np.datetime64(1, "s")


_first_value_compiled = nb.njit(_first_value)


def _first_value_named_sum(group):
    return _first_value(group)


# a callable of the caller named like a function of the package is called as it is
_first_value_named_sum.__name__ = "sum"


# every label negative and skipped: no group has a value
_EVERY_ROW_SKIPPED = {"skip_negative_idx": True}

_STRINGS_OF_THREE_WIDTHS = np.array(["a", "bb", "ccc"])
_DATES_IN_SECONDS = np.array([1, 3, 5]).astype("M8[s]")


def _values(dtype, n_values=3):
    """The first ``n_values`` of three values of ``dtype``, complex ones with an imaginary part."""
    values = np.array([1 + 2j, 3 + 4j, 5 - 6j])
    return (values if np.dtype(dtype).kind == "c" else values.real).astype(dtype)[:n_values]


@pytest.mark.parametrize(
    ("a", "func", "kwargs", "dtype"),
    [
        pytest.param(_values(np.int64), _total, {"fill_value": 0}, np.int64, id="int sum, fill 0"),
        # the default fill is the one of the answer, as for a named function whose default is a nan: 0 here
        pytest.param(_values(np.int64), _total, {}, np.int64, id="int sum"),
        # a fill of the caller the answer does not hold widens it, as for the named functions
        pytest.param(_values(np.int64), _total, {"fill_value": np.nan}, np.float64, id="int sum, fill nan"),
        # no group answers: the answer of the callable for no values, as numba infers it from their dtype
        pytest.param(_values(np.int64, 0), _total, {}, np.int64, id="int sum of no values"),
        pytest.param(_values(np.int64, 0), _is_pair, {}, np.bool_, id="flag of no values"),
        pytest.param(_values(np.int64, 0), _n_values, {}, np.int64, id="count of no values"),
        pytest.param(_values(np.int64, 0), _half_total, {}, np.float64, id="float of no values"),
        # the callable refuses no values: the default fill of the values
        pytest.param(_values(np.float64, 0), _first_value, {}, np.float64, id="refused no values"),
        # with a fill of the caller alike, brought into that kind: other values give float64, a list of none too
        pytest.param(_values(np.int64, 0), _first_value, {"fill_value": 1}, np.float64, id="refused no ints, fill"),
        pytest.param([], _first_value, {"fill_value": True}, np.float64, id="refused no values of a list, flag fill"),
        pytest.param(
            _values(np.float32, 0), _first_value, {"fill_value": 1}, np.float32, id="refused no float32, fill"
        ),
        pytest.param(
            _values(np.complex64, 0), _first_value, {"fill_value": 1}, np.complex64, id="refused no complex64, fill"
        ),
        pytest.param(_values(np.int64, 0), _half_total, {"fill_value": 1}, np.float64, id="float of no values, fill"),
        pytest.param(_values(np.int64), _is_pair, _EVERY_ROW_SKIPPED, np.bool_, id="flag, every row skipped"),
        pytest.param(_values(np.int64), _n_values, _EVERY_ROW_SKIPPED, np.int64, id="count, every row skipped"),
        pytest.param(_values(np.int64), _half_total, _EVERY_ROW_SKIPPED, np.float64, id="float, every row skipped"),
        pytest.param(
            _values(np.float64), _first_value, _EVERY_ROW_SKIPPED, np.float64, id="refused, every row skipped"
        ),
        pytest.param(_values(np.int64), _mean, {}, np.float64, id="int mean"),
        pytest.param(_values(np.int64), _is_pair, {"fill_value": False}, np.bool_, id="flag, flag fill"),
        pytest.param(_values(np.int64), _is_pair, {}, np.bool_, id="flag"),
        pytest.param(_values(np.float32), _total, {}, np.float32, id="float32 sum"),
        pytest.param(_values(np.float32), _total_in_float64, {}, np.float64, id="float32 sum in float64"),
        pytest.param(_values(np.float32), _total, {"fill_value": 1e300}, np.float64, id="float32, fill beyond float32"),
        pytest.param(_values(np.float16), _first_value, {}, np.float16, id="float16"),
        pytest.param(_values(np.float16), _first_value, {"dtype": float}, np.float64, id="float16, dtype asked for"),
        # the next wider float that holds the fill, as for the named functions
        pytest.param(
            _values(np.float16), _first_value, {"fill_value": 1e10}, np.float32, id="float16, fill beyond float16"
        ),
        # a function compiled with numba: numba calls it from its loop with the values widened to float32, and
        # hands it to numpy with dates
        pytest.param(_values(np.float16), _first_value_compiled, {}, np.float16, id="float16, compiled"),
        pytest.param(_DATES_IN_SECONDS, _first_value_compiled, {"dtype": "M8[s]"}, "M8[s]", id="dates, compiled"),
        pytest.param(_values(np.complex64), _total, {}, np.complex64, id="complex64 sum"),
        pytest.param(_values(np.complex128), _first_value, {}, np.complex128, id="complex128"),
        pytest.param(_values(np.complex128), _first_value, {"fill_value": 1j}, np.complex128, id="complex fill"),
        # a real answer beside complex ones: the complex dtype of the answers together
        pytest.param(_values(np.complex128), _real_of_a_pair, {}, np.complex128, id="complex, a real answer"),
        # a numpy scalar type asked for: its default fill is the nan of its dtype as well
        pytest.param(
            _values(np.complex128), _first_value, {"dtype": np.complex64}, np.complex64, id="complex, dtype asked for"
        ),
        # a result the loop of numba cannot store (a date, as a duration or a string), or one in a dtype it cannot
        # store in: numba hands the call to numpy
        # (a fill of no nan: nans among objects are not equal)
        pytest.param(
            _values(np.int64), _first_value, {"dtype": object, "fill_value": -1}, object, id="int, object asked for"
        ),
        pytest.param(_values(np.float64), _first_value, {"dtype": np.float16}, np.float16, id="float16 asked for"),
        # a dtype of numbers asked for of their kind: integers in a narrower integer dtype that holds them (numba
        # computes in int64 and narrows after its loop) or in a float one, floats in a narrower float one (rounded
        # once, in the loop of numba), flags in any dtype of numbers or flags
        pytest.param(_values(np.int64), _first_value, {"dtype": np.int8}, np.int8, id="int, int8 asked for"),
        pytest.param(_values(np.float64), _first_value, {"dtype": np.float32}, np.float32, id="float32 asked for"),
        pytest.param(_values(np.int64), _n_values, {"dtype": np.float32}, np.float32, id="count, float32 asked for"),
        pytest.param(_values(np.int64), _is_pair, {"dtype": int}, np.int64, id="flag, int asked for"),
        pytest.param(_values(np.int64), _is_pair, {"dtype": bool}, np.bool_, id="flag, bool asked for"),
        # a result of strings, as of the named functions that hand out strings: as wide as the longest string and
        # the fill, the empty string as the default fill, also in a dtype asked for and where no group has a value
        pytest.param(_STRINGS_OF_THREE_WIDTHS, _first_value, {}, "U3", id="strings"),
        pytest.param(_STRINGS_OF_THREE_WIDTHS, _first_value, {"fill_value": "longer"}, "U6", id="strings, longer fill"),
        pytest.param(_STRINGS_OF_THREE_WIDTHS, _first_value_named_sum, {}, "U3", id="strings, callable named sum"),
        pytest.param(_values(np.int64), _a_string, {"dtype": "U3"}, "U3", id="string, U3 asked for"),
        pytest.param(_STRINGS_OF_THREE_WIDTHS, _first_value, {"dtype": "U5"}, "U5", id="strings, U5 asked for"),
        # objects asked for are the callable's own: its strings are taken as they are
        pytest.param(
            _STRINGS_OF_THREE_WIDTHS, _first_value, {"dtype": object, "fill_value": ""}, object, id="strings, object"
        ),
        pytest.param(_values(np.int64, 0), _a_string, {}, "U1", id="string of no values"),
        # a result of dates or durations, as of first of them: their dtype, NaT as the default fill (also in a dtype
        # asked for: "dates, compiled"), a fill of another unit read in theirs, an integer fill as a tick
        pytest.param(_DATES_IN_SECONDS, _first_value, {}, "M8[s]", id="dates"),
        pytest.param(_DATES_IN_SECONDS.view("m8[s]"), _first_value, {}, "m8[s]", id="durations"),
        pytest.param(
            _DATES_IN_SECONDS, _first_value, {"fill_value": np.datetime64(7000, "ms")}, "M8[s]", id="dates, fill of ms"
        ),
        pytest.param(_DATES_IN_SECONDS, _first_value, {"fill_value": 7}, "M8[s]", id="dates, integer fill"),
        pytest.param(_DATES_IN_SECONDS[:0], _a_date, {}, "M8[s]", id="date of no values"),
        # the results decide the kind of the fill, not the values: a date fill of dates made of numbers
        pytest.param(
            _values(np.int64), _a_date, {"fill_value": np.datetime64(7, "s")}, "M8[s]", id="date of numbers, date fill"
        ),
    ],
)
@deselect_when(
    lambda impl, a, func, kwargs: (
        (is_purepy(impl) and func is _total and len(a) == 0)
        or is_numpy_dtype_for_purepy(impl, kwargs.get("dtype"))
        or (is_purepy(impl) and (np.asarray(a).dtype.kind in "Mm" or func is _a_date))
        or (func is _first_value_compiled and a.dtype == np.float16 and not is_numba(impl))
    ),
    reason="pure python asks the callable an empty list, of no dtype, and takes python number types alone and no "
    "dates or durations; a function compiled with numba takes no float16 from a python call",
)
@xfail_when(
    lambda impl, a, func, kwargs: (
        is_numba(impl) and func is _first_value and len(a) == 0 and np.asarray(a).dtype.kind not in "fc"
    ),
    reason="numba infers the type of x[0] of no integers from their dtype, an integer, and never runs the callable, "
    "which numpy finds refusing no values",
)
def test_callable_of_caller_takes_dtype_of_its_results(impl, a, func, kwargs, dtype):
    """The answers of a callable of the caller are of the dtype the callable answers, widened for a fill of the
    caller as those of the named functions are; a dtype asked for of their kind is taken. An absent group takes
    the default fill of the answer, as for a named function whose default is a nan: a nan in both parts of a
    complex one, 0 of an integer one, False of a flag, NaT of dates and durations. Where no group has a value,
    the answer is the one of the callable for no values."""
    group_idx = np.array([0, 0, 2])[: len(a)]
    if kwargs.get("skip_negative_idx"):
        group_idx = np.full(len(a), -1)
    actual = impl.aggregate(group_idx, a, func=func, size=3, **kwargs)
    assert_requested_dtype(impl, actual, dtype)
    # the reference runs a function compiled with numba as the python function it is: numba takes no float16
    # from a python call
    desired = aggregate_ref(group_idx, a, func=getattr(func, "py_func", func), size=3, **kwargs)
    assert desired.dtype == np.dtype(dtype)
    assert_equal_by_parts(actual, desired)


def test_arg_reductions_name_position_in_input(impl):
    """An arg reduction names a position in the input; a group holding a nan takes the fill value."""
    group_idx = np.array([1, 2, 0, 1, 0, 2])  # the labels are out of order and
    a = np.array([np.nan, 5.0, 3.0, 7.0, 1.0, 9.0])  # a nan poisons group 1
    for func, desired in (
        ("argmin", [4, -1, 1]),  # group 0: 1.0 at 4, group 2: 5.0 at 1
        ("argmax", [2, -1, 5]),  # group 0: 3.0 at 2, group 2: 9.0 at 5
        ("nanargmin", [4, 3, 1]),  # group 1 keeps 7.0 at 3 once the nan is gone
        ("nanargmax", [2, 3, 5]),
    ):
        actual = np.asarray(impl.aggregate(group_idx, a, func=func, size=3))
        np.testing.assert_array_equal(actual, desired, err_msg=func)


# the fills of a position and of a count, and the exception they are refused
# with - none for a fill that is taken: a whole number, of any type
_POSITION_FILLS = [
    (5, None),
    (np.int32(5), None),
    (np.uint8(5), None),
    (-1, None),
    (True, None),
    (np.bool_(True), None),
    # a 0-d array is the scalar it holds
    (np.array(5), None),
    (5.0, None),
    (np.float32(2), None),
    (5 + 0j, None),
    (np.nan, LossyConversionError),
    (1.5, LossyConversionError),
    # an infinity is beyond every integer
    (np.inf, OutOfRangeError),
    (5 + 1j, TypeError),
    ("x", TypeError),
    ([1], TypeError),
    ((1,), TypeError),
    (np.array([1]), TypeError),
    (Fraction(5), TypeError),
    (np.timedelta64(5, "s"), TypeError),
]


@pytest.mark.parametrize(
    "func", ["argmin", "argmax", "nanargmin", "nanargmax", np.argmax, "len", "nanlen", "nunique", "nannunique", len]
)
@pytest.mark.parametrize("dtype", ["float64", "datetime64[D]"])
@pytest.mark.parametrize(("fill_value", "refusal"), _POSITION_FILLS, ids=[repr(f) for f, _ in _POSITION_FILLS])
@deselect_when(
    lambda impl, dtype, refusal: is_purepy(impl) and dtype == "datetime64[D]" and refusal is None,
    reason="pure python knows no datetime64 values; it refuses the fill before it looks at the values",
)
def test_position_or_count_takes_an_integer_fill_alone(impl, func, dtype, fill_value, refusal):
    """The fill of a position or a count is a whole number: a number that is no
    whole one is a ``LossyConversionError``, any other fill (a sequence, a duration) a ``TypeError``.
    The values are numbers or dates alike."""
    name = func if isinstance(func, str) else {np.argmax: "argmax", len: "len"}[func]
    is_position = has_position_result(name)
    group_idx = np.array([0, 2])
    a = np.array([1, 2]).astype(dtype)
    if refusal is not None:
        # (a duration is refused by the rules of its kind, in their words)
        result_words = "the position of a row" if is_position else "a count of rows"
        words = None if isinstance(fill_value, np.timedelta64) else f"answers {result_words} - fill_value must be"
        with pytest.raises(refusal, match=words):
            impl.aggregate(group_idx, a, func=func, fill_value=fill_value)
        return
    actual = impl.aggregate(group_idx, a, func=func, fill_value=fill_value)
    # (an integer answer whatever the fill - a bool fill turns none into bools)
    desired = np.array([0 if is_position else 1, int(np.real(fill_value)), 1], dtype=np.intp)
    np.testing.assert_array_equal(actual, desired, strict=True)


@pytest.mark.parametrize("func", ["argmax", "nanargmin", "len", "nannunique"])
@pytest.mark.parametrize("dtype", ["float64", "datetime64[D]"])
@pytest.mark.parametrize(("fill_value", "refusal"), _POSITION_FILLS, ids=[repr(f) for f, _ in _POSITION_FILLS])
def test_reference_takes_an_integer_fill_alone(func, dtype, fill_value, refusal):
    """The reference refuses the fill of a position or a count that is no
    whole number as the package does - the same sentence, said in its own
    code; a duration by the rules of its kind, in their words, as the
    backends."""
    group_idx = np.array([0, 2])
    a = np.array([1, 2]).astype(dtype)
    if refusal is None:
        aggregate_ref(group_idx, a, func=func, fill_value=fill_value)
        return
    if isinstance(fill_value, np.timedelta64):
        # a duration by the rules of its kind, in the words the backends say
        with pytest.raises(TypeError) as desired:
            npg_numpy.aggregate(group_idx, a, func=func, fill_value=fill_value)
        with pytest.raises(TypeError) as actual:
            aggregate_ref(group_idx, a, func=func, fill_value=fill_value)
        assert str(actual.value) == str(desired.value)
        return
    message = FILL_NOT_POSITION if has_position_result(func) else FILL_NOT_COUNT
    with pytest.raises(refusal, match=re.escape(message.format(func=func, fill=fill_value))):
        aggregate_ref(group_idx, a, func=func, fill_value=fill_value)


@pytest.mark.parametrize("func", ["sum", "mean", "all", "len", "argmax", "min", "sort"])
def test_none_is_refused_where_no_result_holds_it(impl, func):
    """``fill_value=None`` is a value only an object answer holds; the default is ``DEFAULT_FILL_VALUE``."""
    labels = np.array([0, 2])
    a = np.array([1.0, 2.0])  # group 1 is never named
    with pytest.raises(TypeError, match=re.escape(FILL_NONE_NOT_HELD)):
        impl.aggregate(labels, a, func=func, size=3, fill_value=None)
