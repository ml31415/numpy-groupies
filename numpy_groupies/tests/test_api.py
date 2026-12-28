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

from numpy_groupies import OutOfRangeError, npg_purepy
from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import default_fill_values, has_one_result_per_item
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.registry import fill_value_key, function_names
from numpy_groupies.tests.helpers import (
    ALONG_AXIS,
    FLAT,
    PYTHON_TYPE_OF_KIND,
    TWO_DIMENSIONS,
    assert_equal_by_parts,
    assert_refuses_alike,
    assert_requested_dtype,
    assert_same_result,
    deselect_when,
    first_value,
    func_list,
    is_numba,
    is_numpy_dtype_for_purepy,
    is_purepy,
    not_purepy,
    numpy_dtypes_not_purepy,
    xfail_when,
)
from numpy_groupies.validation import (
    AXIS_GROUP_IDX_NOT_BROADCAST,
    AXIS_TOO_LARGE,
    CALLABLE_TAKES_NO_ARGUMENT,
    FUNC_NOT_A_FUNCTION,
    FUNCTION_TAKES_NO_ARGUMENT,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    NON_INTEGER_GROUP_IDX,
    OUT_ONLY_NUMBA,
    OUTPUT_SIZE_DIMENSIONS,
    OUTPUT_SIZE_NOT_SCALAR,
    PUREPY_DTYPE_NOT_PYTHON_NUMBER,
    PUREPY_INTEGER_BEYOND_FLOATS,
    PUREPY_SIZE_NOT_ARRAY,
    RESULT_BEYOND_MEMORY,
    SCALAR_INPUT_REFUSED,
    TEMPORAL_VALUES_NOT_SUPPORTED,
    VALUES_NOT_ONE_DIMENSIONAL,
)

# the one-out-per-item functions (the cumulative ones, sort) have nothing to fill an absent
# group with - see test_one_out_per_in_cannot_fill in test_axis.py
# the topk answers a row per group, and the test below compares the row with
# the fill value - one value against many - so the topk is measured by the
# test of the fill value against the group loop instead
default_fill_funcs = tuple(fn for fn in func_list if "cum" not in fn and fn not in ("sort", "topk"))


# every spelling of "one value instead of a column": python numbers carry no
# dtype at all, numpy scalars and 0d arrays carry their own
scalar_input_values = [
    pytest.param(1, id="python int"),
    pytest.param(2.5, id="python float"),
    pytest.param(True, id="python bool"),
    pytest.param(np.float64(2.5), id="float64"),
    pytest.param(np.float32(2.5), id="float32"),
    pytest.param(np.int64(3), id="int64"),
    pytest.param(2 + 3j, id="python complex"),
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
        ("all", "bool", True),
        ("any", "bool", False),
        ("allnan", "bool", True),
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
        ("cummax", "float64", np.nan),
        ("cummin", "float64", np.nan),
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
        ("cummax", "int64", 0),
        ("cummin", "int64", 0),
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
        ("nanall", "bool", True),
        ("nanany", "bool", False),
        ("nancumsum", "float64", 0),
        ("nancumprod", "float64", 1),
        ("nancummax", "float64", np.nan),
        ("nancummin", "float64", np.nan),
        # the dtype in any spelling numpy reads: a scalar type, a short name, a python type
        (first_value, np.float32, np.nan),
        (first_value, np.complex64, complex(np.nan, np.nan)),
        (first_value, "f4", np.nan),
        (first_value, object, np.nan),
        ("max", np.float16, np.nan),
        ("max", np.int32, 0),
        # a string output holds the empty string, whatever the function (aggregate refuses a sum of strings); the
        # collection keeps its placeholder
        ("first", "U3", ""),
        ("sum", "U3", ""),
        ("array", "U3", []),
    ],
)
def test_default_fill_value_table(func, dtype, desired):
    """The default fill of every function: a nan where the answer holds one,
    else the neutral value of the operation (0 of a sum, 1 of a product, True of ``all``, False of ``any``)."""
    # comparing by repr because neither nan nor the empty sequence compare
    # equal to themselves
    assert repr(default_fill_value(func, dtype)) == repr(desired)


# the functions numpy has a result of for no values, and numpy's own
_NUMPY_OF_NO_VALUES = [
    *(
        pytest.param(name, getattr(np, name), id=name)
        for name in [
            *["sum", "prod", "mean", "median", "var", "std", "all", "any", "trapezoid"],
            *["nansum", "nanprod", "nanmean", "nanmedian", "nanvar", "nanstd"],
        ]
    ),
    pytest.param("nanall", np.all, id="nanall"),
    pytest.param("nanany", np.any, id="nanany"),
    pytest.param("allnan", lambda values: np.isnan(values).all(), id="allnan"),
    pytest.param("anynan", lambda values: np.isnan(values).any(), id="anynan"),
]
_FUNCTIONS_OF_DATES = frozenset({"all", "any", "nanall", "nanany", "allnan", "anynan"})


@numpy_dtypes_not_purepy
@deselect_when(
    lambda func, dtype: dtype == "M8[s]" and func not in _FUNCTIONS_OF_DATES, reason="numpy computes nothing of dates here"
)
@pytest.mark.parametrize("dtype", [float, "M8[s]"], ids=["floats", "dates"])
@pytest.mark.parametrize(["func", "numpy_function"], _NUMPY_OF_NO_VALUES)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_group_without_a_value_has_result_of_numpy(impl, func, numpy_function, dtype):
    """The group 1 has no row, and the group 2 a missing value alone, which the nan forms leave out."""
    a = np.array([1, 0, "NaT" if dtype == "M8[s]" else np.nan], dtype=dtype)
    actual = impl.aggregate(np.array([0, 0, 2]), a, func=func, size=3)
    desired = numpy_function(a[:0])
    np.testing.assert_equal(actual[1], desired)
    if func.startswith("nan"):
        np.testing.assert_equal(actual[2], desired)


def test_every_function_of_registry_has_default():
    """Every function of the registry has a default of its own; a nan variant shares the one of its plain form."""
    for name in function_names():
        assert fill_value_key(name) in default_fill_values, name


# a masked array as the labels, as the values or as the fill, whether an item of it is masked or not, and inside a tuple
# or a list, of which numpy makes an array without a mask
_LABELS, _VALUES = np.array([0, 0, 1]), np.array([1.0, 2.0, 4.0])
_MASKED_LABELS, _MASKED_VALUES = (np.ma.array(x, mask=[False, True, False]) for x in (_LABELS, _VALUES))
_MASKED_CALLS = [
    pytest.param(_LABELS, _MASKED_VALUES, {}, id="floats"),
    pytest.param(_LABELS, np.ma.array(["a", None, "c"], mask=[False, True, False], dtype=object), {}, id="objects"),
    pytest.param(_LABELS, np.ma.array(_VALUES), {}, id="no masked item"),
    pytest.param(_MASKED_LABELS, _VALUES, {}, id="labels"),
    pytest.param((_LABELS, _MASKED_LABELS), _VALUES, {}, id="labels in a tuple"),
    pytest.param(_LABELS, [_VALUES, _MASKED_VALUES], {"axis": 1}, id="values in a list, along an axis"),
    pytest.param(_LABELS, _VALUES, {"fill_value": np.ma.masked}, id="fill"),
]


@deselect_when(
    lambda impl, door, kwargs: (
        (door == "kernel" and (not is_numba(impl) or "axis" in kwargs)) or ("axis" in kwargs and is_purepy(impl))
    ),
    reason="the kernels are numba's and take no axis, as pure python takes none",
)
@pytest.mark.parametrize("door", ["aggregate", "callable", "kernel"])
@pytest.mark.parametrize(["group_idx", "a", "kwargs"], _MASKED_CALLS)
def test_masked_array_is_refused(impl, door, group_idx, a, kwargs):
    func = first_value if door == "callable" else "first"
    call = impl.first if door == "kernel" else functools.partial(impl.aggregate, func=func)
    reference = aggregate_ref_along_axis if "axis" in kwargs else aggregate_ref
    assert_refuses_alike(lambda: call(group_idx, a, **kwargs), lambda: reference(group_idx, a, func=func, **kwargs))


def test_fill_value(impl):
    group_idx = np.array([0, 2, 2], dtype=int)
    actual = impl.aggregate(group_idx, np.arange(len(group_idx), dtype=int), func=np.sum, fill_value=-1)
    assert actual[1] == -1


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


@pytest.mark.parametrize("a", scalar_input_values)
@pytest.mark.parametrize("func", ["sum", "prod"])
def test_scalar_input(impl, func, a):
    """One value instead of a column is the value of every row, for the sum and the product (the functions that
    refuse it: ``_SCALAR_INPUT_OF_FUNCTIONS_NEEDING_VALUES``)."""
    group_idx = np.arange(0, 100, dtype=int).repeat(5)
    actual = impl.aggregate(group_idx, a, func=func)
    desired = aggregate_ref(group_idx, np.full(group_idx.size, a), func=func)
    np.testing.assert_array_equal(actual, desired)


# sequences of numpy scalars and of strings, each of a dtype with a path of its own
_SEQUENCES = [
    pytest.param([np.float16(1.5), np.float16(2), np.float16(3)], "sum", id="float16"),
    pytest.param([np.datetime64(1, "D"), np.datetime64("NaT", "D"), np.datetime64(3, "D")], "max", id="datetime64"),
    pytest.param([np.timedelta64(1, "s"), np.timedelta64(2, "s"), np.timedelta64(3, "s")], "sum", id="timedelta64"),
    pytest.param(["a", "bb", "c"], "len", id="str"),
    pytest.param((np.longdouble(2**53 + 1), np.longdouble(-(2**53)), np.longdouble(3)), "mean", id="longdouble"),
]


@not_purepy("pure python answers the python values of a sequence, not the array numpy reads of it")
@pytest.mark.parametrize(("a", "func"), _SEQUENCES)
def test_sequence_of_values_is_answered_as_its_array(impl, a, func):
    """A list or a tuple of values is answered as the array numpy reads of it, whatever its dtype."""
    group_idx = np.array([0, 0, 2])
    actual = impl.aggregate(group_idx, a, func=func)
    desired = aggregate_ref(group_idx, np.asarray(a), func=func)
    assert actual.dtype == desired.dtype
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    "func",
    ["sum", "mean", "min", "max", "median", "std", "var", "first", "last", "cumsum", "array", "sort"],
)
def test_input_arrays_are_not_touched(impl, rng, func):
    """No implementation writes into the data it aggregates, writable or read-only."""
    group_idx = rng.integers(0, 4, 100)
    original = rng.random(100)

    for readonly in (False, True):
        idx = group_idx.copy()
        a = original.copy()
        if readonly:
            idx.flags.writeable = False
            a.flags.writeable = False
        before = (idx.tobytes(), a.tobytes())
        impl.aggregate(idx, a, func=func, size=4)
        assert (idx.tobytes(), a.tobytes()) == before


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
    lambda impl, factory: is_purepy(impl) and any(factory is listed[0] for listed in _COMPILED_FUNCTIONS),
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
    [
        pytest.param(_unknown_attribute, AttributeError, id="fails to compile"),
        pytest.param(_first_two_values, ValueError, id="tuple result"),
    ],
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


@pytest.mark.parametrize("order", ["C", "F"])
def test_array_ordering(impl, order, size=10):
    mat = np.zeros((size, size), order=order, dtype=float)
    mat.flat[:] = np.arange(size * size)
    assert impl.aggregate(np.zeros(size, dtype=int), mat[0, :], order=order)[0] == sum(range(size))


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


def _refused_in_words(group_idx, a, func, *, words, error=ValueError, id, **kwargs):
    """The row of a call the validation refuses, ``aggregate(group_idx, a, func, **kwargs)``, with the class of
    the refusal and its whole words: the arguments of ``aggregate`` in its order as in :func:`row`, the rest by
    keyword."""
    return pytest.param(group_idx, a, func, kwargs, error, re.escape(words), id=id)


# the labels and the values several rows below share
_TWO_LABELS = np.array([0, 1])
_VALUES_OF_TWO_ROWS = np.array([1.0, 2.0])
_VALUES_OF_THREE_ROWS = np.array([1.0, 2.0, 3.0])

# the axis, and the shapes of the values, the labels and the sizes that do not fit one another
_sum_of_2_by_2 = functools.partial(_refused_in_words, a=np.zeros((2, 2)), func="sum")
_sum_of_two_rows = functools.partial(_refused_in_words, a=_VALUES_OF_TWO_ROWS, func="sum")
_SHAPES_THAT_DO_NOT_FIT = [
    _sum_of_2_by_2(_TWO_LABELS, words=AXIS_TOO_LARGE, axis=5, id="axis too large"),
    _sum_of_2_by_2(_TWO_LABELS, words=VALUES_NOT_ONE_DIMENSIONAL, id="a of two dimensions without an axis"),
    _sum_of_2_by_2(
        np.zeros((2, 3), int),
        words=AXIS_GROUP_IDX_NOT_BROADCAST.format(idx_shape=(2, 3), a_shape=(2, 2)),
        axis=0,
        id="labels of another shape than the values",
    ),
    _sum_of_two_rows(_TWO_LABELS, words=OUTPUT_SIZE_NOT_SCALAR, size=(2,), id="a sequence of sizes with flat labels"),
    _sum_of_two_rows(
        np.zeros((2, 2), int),
        words=OUTPUT_SIZE_DIMENSIONS.format(n_sizes=3, n_dims=2),
        size=(2, 2, 2),
        id="a sequence of sizes of another length",
    ),
]

# one row of labels per dimension of the answer is as deep as labels ever go - a dimension beyond that names no
# group in any backend, also where the sizes ask for it
_too_deep = functools.partial(_refused_in_words, words=GROUP_IDX_TOO_MANY_DIMS)
_sum_by_labels_of_three_dimensions = functools.partial(_too_deep, np.zeros((2, 2, 3), int), _VALUES_OF_THREE_ROWS, "sum")
_LABELS_OF_THREE_DIMENSIONS = [
    _sum_by_labels_of_three_dimensions(id="labels of three dimensions"),
    _too_deep([[[0, 1]]], _VALUES_OF_TWO_ROWS, "sum", id="labels nested three deep in a list"),
    _sum_by_labels_of_three_dimensions(size=(2, 2, 2), id="labels of three dimensions and the sizes they would ask for"),
]

# the cells of labels of two dimensions beyond memory, counted before numpy counts them in intp
_LABELS_BEYOND_THE_MEMORY = [
    _refused_in_words(
        np.array([[0, 2**63], [0, 1]], np.uint64),
        _VALUES_OF_TWO_ROWS,
        "sum",
        words=RESULT_BEYOND_MEMORY,
        error=OutOfRangeError,
        id="labels of two dimensions of uint64 beyond the memory",
    ),
]

# labels that are no whole numbers, flags, whole floats or flags in a list
_sum_by_labels_of_no_integers = functools.partial(_refused_in_words, func="sum", words=NON_INTEGER_GROUP_IDX, error=TypeError)
_LABELS_OF_NO_INTEGERS = [
    _sum_by_labels_of_no_integers(np.array([0.5, 1.0]), _VALUES_OF_TWO_ROWS, id="labels that are no numbers"),
    _sum_by_labels_of_no_integers(np.array([True, False]), _VALUES_OF_TWO_ROWS, id="labels that are flags"),
    _sum_by_labels_of_no_integers([0.0, 1.0], [1.0, 2.0], id="labels that are whole floats in a list"),
    _sum_by_labels_of_no_integers([True, False], [1.0, 2.0], id="labels that are flags in a list"),
]

# an argument the function does not take: misspelled, the reverse of the sort given to the topk, a keyword of a
# callable of the caller
_three_rows_refusing_an_argument = functools.partial(
    _refused_in_words, np.array([0, 0, 1]), _VALUES_OF_THREE_ROWS, error=TypeError
)
_ARGUMENTS_NOT_TAKEN = [
    _three_rows_refusing_an_argument(
        "sum",
        words=FUNCTION_TAKES_NO_ARGUMENT.format(func="sum", argument="fill_valeu"),
        fill_valeu=-1,
        id="a misspelled argument",
    ),
    _three_rows_refusing_an_argument(
        "topk",
        words=FUNCTION_TAKES_NO_ARGUMENT.format(func="topk", argument="reverse"),
        k=1,
        reverse=True,
        id="reverse, an argument of the sort, given to the topk (the numpy driver resolves its k apart)",
    ),
    _three_rows_refusing_an_argument(
        first_value,
        words=CALLABLE_TAKES_NO_ARGUMENT.format(func="first_value", argument="q"),
        q=0.5,
        id="a keyword of a callable of the caller, called with the values of a group alone",
    ),
]

# a func that names no function, whether it cannot be a key of the dispatch table or only is no key of it: the
# table is no mistake the caller made, and no implementation reports it as one
_FUNCS_NAMING_NOTHING = [
    _refused_in_words(
        np.array([0, 0, 1, 1]),
        np.array([1.0, 3.0, 7.0, 2.0]),
        func,
        words=FUNC_NOT_A_FUNCTION.format(func=func),
        size=2,
        id=f"func {name}",
    )
    for name, func in [
        ("int", 42),
        ("unknown name", "no_such_function"),
        ("list", [1, 2]),
        ("dict", {"a": 1}),
        ("array", np.array([1.0])),
    ]
]

# one value instead of a column is refused by every function but the sum, the product and the count, which need the
# values of the rows: the functions of one number, a callable of the caller and the collecting function, of a python
# number and of a 0d array
_SCALAR_INPUT_OF_FUNCTIONS_NEEDING_VALUES = [
    _refused_in_words(
        np.arange(3).repeat(2),
        value,
        func,
        words=SCALAR_INPUT_REFUSED,
        id=f"scalar input of {getattr(func, '__name__', func)}, {value_id}",
    )
    for func in ("mean", "var", "std", "min", "max", "array", list, first_value)
    for value_id, value in (("python float", 2.5), ("0d array", np.array(2.5)))
]

# a call wrong in the dtype of the values and in their number is refused for the number, in every implementation
_VALUES_NOT_TAKEN_OF_ANOTHER_LENGTH = [
    _refused_in_words(
        _TWO_LABELS, np.array([1j, 2j, 3j]), "skew", words=LENGTH_MISMATCH_OR_SCALAR, id="complex values of another length"
    ),
]

# the input the validation of the package refuses - the words are the ones of ``numpy_groupies.validation``, and
# every path into a computation says the same ones
_VALIDATION_CASES = [
    *_SHAPES_THAT_DO_NOT_FIT,
    *_LABELS_OF_THREE_DIMENSIONS,
    *_LABELS_BEYOND_THE_MEMORY,
    *_LABELS_OF_NO_INTEGERS,
    *_ARGUMENTS_NOT_TAKEN,
    *_FUNCS_NAMING_NOTHING,
    *_SCALAR_INPUT_OF_FUNCTIONS_NEEDING_VALUES,
    *_VALUES_NOT_TAKEN_OF_ANOTHER_LENGTH,
]


@pytest.mark.parametrize(("group_idx", "a", "func", "kwargs", "error", "message"), _VALIDATION_CASES)
@deselect_when(
    lambda impl, group_idx, kwargs: (
        is_purepy(impl)
        and ("axis" in kwargs or np.ndim(group_idx) == 2 or (np.ndim(group_idx) == 1 and not np.isscalar(kwargs.get("size", 0))))
    ),
    reason="pure python takes no axis, no labels of two dimensions and no sequence of sizes",
)
def test_refused_input_is_refused_in_words_of_package(impl, group_idx, a, func, kwargs, error, message):
    """Every backend refuses the input in the words of ``numpy_groupies.validation``, the whole sentence."""
    with pytest.raises(error, match=f"^{message}$"):
        impl.aggregate(group_idx, a, func=func, **kwargs)


@pytest.mark.parametrize(
    "a",
    [{"0": 1, "1": 2}, {1, 2}, frozenset({1, 2}), iter([1, 2]), (x for x in (1, 2))],
    ids=["dict", "set", "frozenset", "iterator", "generator"],
)
def test_pure_python_path_refuses_non_sequence_values(a):
    """The pure python path refuses values that are no sequence: a mapping or a set
    yields its keys, a generator is spent by the first look."""
    with pytest.raises(ValueError, match=re.escape(VALUES_NOT_ONE_DIMENSIONAL)):
        npg_purepy.aggregate(np.array([0, 1]), a, func="sum", size=2)


@pytest.mark.parametrize("dtype", ["M8[s]", "m8[s]"])
def test_pure_python_path_refuses_temporal_values(dtype):
    # it computes with python objects and has no numpy to reach their ticks
    group_idx = np.array([0, 0, 1])
    a = np.array([10, 20, 30], dtype=np.int64).view(dtype)
    with pytest.raises(NotImplementedError, match=re.escape(TEMPORAL_VALUES_NOT_SUPPORTED)):
        npg_purepy.aggregate(group_idx, a, func="min", size=2)


@pytest.mark.parametrize("func", ["sum", "array", first_value], ids=["sum", "array", "callable"])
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
    excess = Fraction(n * (n + 1) * (n - 1), (n - 2) * (n - 3)) * s4 / s2**2 - Fraction(3 * (n - 1) ** 2, (n - 2) * (n - 3))
    return float(excess)


# ints beyond the floats, whose deviations from the mean are exact in python ints; their powers and sums are exact
# floats, so the moment is the exact one rounded once on any platform
_PEAKED_BEYOND_FLOATS = [2**1100 + offset for offset in (0, 4, 4, 4)]


def _exact(a, func, desired, *, id, marks=(), **kwargs):
    """The row of the call ``aggregate(labels, a, func, **kwargs)`` of pure python and its exact result, the
    last value a group of its own: the values, the function and the result positional, the rest by keyword."""
    return pytest.param(a, func, kwargs, desired, id=id, marks=marks)


# values pure python computes exactly where the reference refuses them or rounds them: python ints beyond int64,
# which numpy reads as objects, long doubles, which keep their width (float64 would sum the first group to 0), and
# the moments of ints beyond the floats, whose deviations are exact; a float the ints give beyond the floats is the
# infinity of its sign, as a float overflow gives it, a deviation as well (a nan of the moments of ``2**1100`` and
# small ints) - no other implementation holds such ints; the long doubles are the ones whose first group float64
# sums to 0
_EXACT_VALUES = [
    _exact([2**70, 1, 5], "sum", [2**70 + 1, 5], id="int beyond int64"),
    _exact(
        np.array([2**53 + 1, -(2**53), 3], dtype=np.longdouble),
        "sum",
        [1.0, 3.0],
        id="long double",
        marks=pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="the long double is a float64 here"),
    ),
    _exact([2**1100, 1, 5], "mean", [math.inf, 5.0], id="mean beyond the floats"),
    _exact([-(2**1100), 1, 5], "nanmedian", [-math.inf, 5.0], id="median between two ints"),
    _exact([2**1100, 2**1100, 0, 5], "median", [math.inf, 5.0], id="median of an odd count"),
    _exact([-(2**1100), 0, 5], "quantile", [-math.inf, 5.0], q=0.25, id="quantile"),
    _exact([-(2**1098), 3 * 2**1098, 5], "quantile", [0.0, 5.0], q=0.25, id="quantile inside"),
    _exact([2**1100, 0, 5], "percentile", [math.inf, 5.0], method="higher", id="percentile"),
    _exact([2**1100, 1, 5], "trapezoid", [math.inf, 0.0], id="trapezoid"),
    _exact([2**1100, 0, 0, 5], "skew", [math.nan, math.nan], id="skew"),
    _exact([2**1100, 0, 0, 0, 5], "nankurt", [math.nan, math.nan], id="kurt"),
    _exact(
        [*_PEAKED_BEYOND_FLOATS, 5],
        "kurt",
        [_compute_exact_moment("kurt", _PEAKED_BEYOND_FLOATS), math.nan],
        id="kurt of close ints beyond the floats",
    ),
    _exact([2**1100, 1, 5], "sum", [math.inf, 5.0], dtype=float, id="sum in float"),
    _exact([-(2**1100), 1, 5], "sum", [complex(-math.inf), 5 + 0j], dtype=complex, id="sum in complex"),
]


@pytest.mark.parametrize(("a", "func", "kwargs", "desired"), _EXACT_VALUES)
def test_pure_python_path_computes_exactly(a, func, kwargs, desired):
    """The last value is a group of its own, the others are one."""
    group_idx = [0] * (len(a) - 1) + [1]
    actual = npg_purepy.aggregate(group_idx, a, func=func, **kwargs)
    np.testing.assert_equal(actual, desired)
    assert [type(value) for value in actual] == [type(value) for value in desired]


@pytest.mark.parametrize(
    ("a", "func"),
    [
        pytest.param([2**1100, 1.5], "sum", id="float"),
        pytest.param([2**1100, 1j], "sum", id="complex"),
        pytest.param([1j, -(2**1100)], "len", id="complex first, len"),
    ],
)
def test_pure_python_path_refuses_integer_beyond_floats(a, func):
    """A python int beyond the floats among floats or complex numbers, which are computed in floats, is out of
    their range - for every function, as the values are read before anything is computed."""
    beyond = next(value for value in a if isinstance(value, int))
    with pytest.raises(OutOfRangeError, match=re.escape(PUREPY_INTEGER_BEYOND_FLOATS.format(value=beyond))):
        npg_purepy.aggregate(np.array([0, 0]), a, func=func)


@pytest.mark.parametrize(
    ("group_idx", "size"),
    [
        pytest.param([0, 1], np.array(3), id="0-d"),
        pytest.param([0, 1], np.array(3.0), id="0-d of floats"),
        pytest.param(np.array([[0, 1], [0, 1]]), np.array([3, 2]), id="1-d of labels of two dimensions"),
    ],
)
def test_pure_python_path_refuses_array_as_size(group_idx, size):
    """An array of numpy is no size here, of any dimension and dtype, before the labels are looked at."""
    with pytest.raises(TypeError, match=re.escape(PUREPY_SIZE_NOT_ARRAY.format(size=size))):
        npg_purepy.aggregate(group_idx, [1.0, 2.0], func="sum", size=size)


# the functions of one number a group, whose kind the reference answers
_ONE_NUMBER_FUNCS = ("sum", "first", "mode")


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint8, np.bool_, np.complex128])
@pytest.mark.parametrize(
    "func", [*_ONE_NUMBER_FUNCS, "array", "topk", first_value], ids=[*_ONE_NUMBER_FUNCS, "array", "topk", "callable"]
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
    pytest.param(func, fill, id=f"{func}-{fill}")
    for func in default_fill_funcs
    for fill in (0, np.nan)
    if fill != default_fill_value(func, np.float64) or fill != fill
]


@pytest.mark.parametrize(("func", "fill_value"), _FILL_CASES)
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
    ("a", "dtype", "desired"),
    [
        pytest.param(_TOTAL_INTEGERS, None, [3.0, np.nan, 12.0], id="integers"),
        pytest.param(_TOTAL_FLOATS, None, [3.0, np.nan, 12.0], id="floats"),
        # a numpy scalar type is read as its dtype
        pytest.param(_TOTAL_FLOATS, np.float32, [3.0, np.nan, 12.0], id="float32 scalar type"),
        pytest.param(_TOTAL_FLOATS, np.complex64, [3.0, complex(np.nan, np.nan), 12.0], id="complex64 scalar type"),
    ],
)
@numpy_dtypes_not_purepy
def test_callable_of_caller_fills_absent_group_like_result(impl, a, dtype, desired):
    """An absent group of a callable of the caller takes the fill of the answer's dtype:
    float64 without ``dtype=``, so a nan; the nan of a float or complex dtype asked for, whatever its spelling."""
    group_idx = np.array([0, 0, 2, 2])  # group 1 is never named

    def total(x):
        return float(np.sum(x))

    actual = impl.aggregate(group_idx, a, func=total, dtype=dtype)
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


_first_value_compiled = nb.njit(first_value)


def _first_value_named_sum(group):
    return first_value(group)


# a callable of the caller named like a function of the package is called as it is
_first_value_named_sum.__name__ = "sum"


_STRINGS_OF_THREE_WIDTHS = np.array(["a", "bb", "ccc"])
_DATES_IN_SECONDS = np.array([1, 3, 5]).astype("M8[s]")


def _values(dtype, n_values=3):
    """The first ``n_values`` of three values of ``dtype``, complex ones with an imaginary part."""
    a = np.array([1 + 2j, 3 + 4j, 5 - 6j])
    return (a if np.dtype(dtype).kind == "c" else a.real).astype(dtype)[:n_values]


def _dtype_of(a, func, result_dtype, *, id, **kwargs):
    """The row of the call ``aggregate(labels, a, func, size=3, **kwargs)`` of a callable of the caller and the
    dtype of its result, the arguments in the order of :func:`checked` without the labels, which the test makes
    (``dtype=`` is a keyword of the call)."""
    return pytest.param(a, func, kwargs, result_dtype, id=id)


# the dtypes of the results of a callable of the caller
_DTYPES_OF_CALLABLE_RESULTS = [
    _dtype_of(_values(np.int64), _total, np.int64, fill_value=0, id="int sum, fill 0"),
    # the default fill is the one of the answer, as for a named function whose default is a nan: 0 here
    _dtype_of(_values(np.int64), _total, np.int64, id="int sum"),
    # a fill of the caller the answer does not hold widens it, as for the named functions
    _dtype_of(_values(np.int64), _total, np.float64, fill_value=np.nan, id="int sum, fill nan"),
    # no group answers: the answer of the callable for no values, as numba infers it from their dtype
    _dtype_of(_values(np.int64, 0), _total, np.int64, id="int sum of no values"),
    _dtype_of(_values(np.int64, 0), _is_pair, np.bool_, id="flag of no values"),
    _dtype_of(_values(np.int64, 0), _n_values, np.int64, id="count of no values"),
    _dtype_of(_values(np.int64, 0), _half_total, np.float64, id="float of no values"),
    # the callable refuses no values: the default fill of the values
    _dtype_of(_values(np.float64, 0), first_value, np.float64, id="refused no values"),
    # with a fill of the caller alike, brought into that kind: other values give float64, a list of none too
    _dtype_of(_values(np.int64, 0), first_value, np.float64, fill_value=1, id="refused no ints, fill"),
    _dtype_of([], first_value, np.float64, fill_value=True, id="refused no values of a list, flag fill"),
    _dtype_of(_values(np.float32, 0), first_value, np.float32, fill_value=1, id="refused no float32, fill"),
    _dtype_of(_values(np.complex64, 0), first_value, np.complex64, fill_value=1, id="refused no complex64, fill"),
    _dtype_of(_values(np.int64, 0), _half_total, np.float64, fill_value=1, id="float of no values, fill"),
    _dtype_of(_values(np.int64), _is_pair, np.bool_, skip_negative_idx=True, id="flag, every row skipped"),
    _dtype_of(_values(np.int64), _n_values, np.int64, skip_negative_idx=True, id="count, every row skipped"),
    _dtype_of(_values(np.int64), _half_total, np.float64, skip_negative_idx=True, id="float, every row skipped"),
    _dtype_of(_values(np.float64), first_value, np.float64, skip_negative_idx=True, id="refused, every row skipped"),
    _dtype_of(_values(np.int64), _mean, np.float64, id="int mean"),
    _dtype_of(_values(np.int64), _is_pair, np.bool_, fill_value=False, id="flag, flag fill"),
    _dtype_of(_values(np.int64), _is_pair, np.bool_, id="flag"),
    _dtype_of(_values(np.float32), _total, np.float32, id="float32 sum"),
    _dtype_of(_values(np.float32), _total_in_float64, np.float64, id="float32 sum in float64"),
    _dtype_of(_values(np.float32), _total, np.float64, fill_value=1e300, id="float32, fill beyond float32"),
    _dtype_of(_values(np.float16), first_value, np.float16, id="float16"),
    _dtype_of(_values(np.float16), first_value, np.float64, dtype=float, id="float16, dtype asked for"),
    # the next wider float that holds the fill, as for the named functions
    _dtype_of(_values(np.float16), first_value, np.float32, fill_value=1e10, id="float16, fill beyond float16"),
    # a function compiled with numba: numba calls it from its loop with the values widened to float32, and
    # hands it to numpy with dates
    _dtype_of(_values(np.float16), _first_value_compiled, np.float16, id="float16, compiled"),
    _dtype_of(_DATES_IN_SECONDS, _first_value_compiled, "M8[s]", dtype="M8[s]", id="dates, compiled"),
    _dtype_of(_values(np.complex64), _total, np.complex64, id="complex64 sum"),
    _dtype_of(_values(np.complex128), first_value, np.complex128, id="complex128"),
    _dtype_of(_values(np.complex128), first_value, np.complex128, fill_value=1j, id="complex fill"),
    # a real answer beside complex ones: the complex dtype of the answers together
    _dtype_of(_values(np.complex128), _real_of_a_pair, np.complex128, id="complex, a real answer"),
    # a numpy scalar type asked for: its default fill is the nan of its dtype as well
    _dtype_of(_values(np.complex128), first_value, np.complex64, dtype=np.complex64, id="complex, dtype asked for"),
    # a result the loop of numba cannot store (a date, as a duration or a string), or one in a dtype it cannot
    # store in: numba hands the call to numpy
    # (a fill of no nan: nans among objects are not equal)
    _dtype_of(_values(np.int64), first_value, object, dtype=object, fill_value=-1, id="int, object asked for"),
    _dtype_of(_values(np.float64), first_value, np.float16, dtype=np.float16, id="float16 asked for"),
    # a dtype of numbers asked for of their kind: integers in a narrower integer dtype that holds them (numba
    # computes in int64 and narrows after its loop) or in a float one, floats in a narrower float one (rounded
    # once, in the loop of numba), flags in any dtype of numbers or flags
    _dtype_of(_values(np.int64), first_value, np.int8, dtype=np.int8, id="int, int8 asked for"),
    _dtype_of(_values(np.float64), first_value, np.float32, dtype=np.float32, id="float32 asked for"),
    _dtype_of(_values(np.int64), _n_values, np.float32, dtype=np.float32, id="count, float32 asked for"),
    _dtype_of(_values(np.int64), _is_pair, np.int64, dtype=int, id="flag, int asked for"),
    _dtype_of(_values(np.int64), _is_pair, np.bool_, dtype=bool, id="flag, bool asked for"),
    # a result of strings, as of the named functions that hand out strings: as wide as the longest string and
    # the fill, the empty string as the default fill, also in a dtype asked for and where no group has a value
    _dtype_of(_STRINGS_OF_THREE_WIDTHS, first_value, "U3", id="strings"),
    _dtype_of(_STRINGS_OF_THREE_WIDTHS, first_value, "U6", fill_value="longer", id="strings, longer fill"),
    _dtype_of(_STRINGS_OF_THREE_WIDTHS, _first_value_named_sum, "U3", id="strings, callable named sum"),
    _dtype_of(_values(np.int64), _a_string, "U3", dtype="U3", id="string, U3 asked for"),
    _dtype_of(_STRINGS_OF_THREE_WIDTHS, first_value, "U5", dtype="U5", id="strings, U5 asked for"),
    # objects asked for are the callable's own: its strings are taken as they are
    _dtype_of(_STRINGS_OF_THREE_WIDTHS, first_value, object, dtype=object, fill_value="", id="strings, object"),
    _dtype_of(_values(np.int64, 0), _a_string, "U1", id="string of no values"),
    # a result of dates or durations, as of first of them: their dtype, NaT as the default fill (also in a dtype
    # asked for: "dates, compiled"), a fill of another unit read in theirs, an integer fill as a tick
    _dtype_of(_DATES_IN_SECONDS, first_value, "M8[s]", id="dates"),
    _dtype_of(_DATES_IN_SECONDS.view("m8[s]"), first_value, "m8[s]", id="durations"),
    _dtype_of(_DATES_IN_SECONDS, first_value, "M8[s]", fill_value=np.datetime64(7000, "ms"), id="dates, fill of ms"),
    _dtype_of(_DATES_IN_SECONDS, first_value, "M8[s]", fill_value=7, id="dates, integer fill"),
    _dtype_of(_DATES_IN_SECONDS[:0], _a_date, "M8[s]", id="date of no values"),
    # the results decide the kind of the fill, not the values: a date fill of dates made of numbers
    _dtype_of(_values(np.int64), _a_date, "M8[s]", fill_value=np.datetime64(7, "s"), id="date of numbers, date fill"),
]


@pytest.mark.parametrize(("a", "func", "kwargs", "dtype"), _DTYPES_OF_CALLABLE_RESULTS)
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
    lambda impl, a, func, kwargs: is_numba(impl) and func is first_value and len(a) == 0 and np.asarray(a).dtype.kind not in "fc",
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
