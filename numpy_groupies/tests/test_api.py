"""The calling contract of ``aggregate``, run against every backend.

Arguments are validated the same way everywhere, the shape of the output
follows ``size`` (or the labels), an absent group takes the fill value of its
function, and whatever is not a plain group reduction (a list, a callable, a
single value instead of a column) behaves like it does in numpy.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest

from numpy_groupies import LossyConversionError, OutOfRangeError, npg_numpy, npg_purepy
from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import answers_position, default_fill_values
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.registry import fill_value_key, function_names
from numpy_groupies.tests.helpers import (
    assert_requested_dtype,
    assert_same_result,
    func_list,
    is_numba,
    is_purepy,
    random_values,
)
from numpy_groupies.validation import (
    EMPTY_GROUP_IDX,
    FILL_NONE_NOT_HELD,
    FILL_NOT_COUNT,
    FILL_NOT_POSITION,
    TEMPORAL_VALUES_NOT_SUPPORTED,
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


@pytest.mark.parametrize("group_idx_type", [int, "uint32", "uint64"])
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


def test_item_counting(impl):
    group_idx = np.array([0, 1, 2, 3, 3, 3, 3, 4, 5, 5, 5, 6, 5, 4, 3, 8, 8])
    a = np.arange(group_idx.size)

    def more_than_one(x):
        return len(x) > 1

    actual = np.asarray(impl.aggregate(group_idx, a, func=more_than_one))
    # group 7 is never named - a callable of the caller's own has a result of
    # its own making, and without a dtype of the caller the answer is read as
    # a float in every backend, so the absent group takes the nan of the
    # generic rule
    desired = np.array([0, 0, 0, 1, 1, 1, 0, np.nan, 1])
    np.testing.assert_array_equal(actual, desired, err_msg="absent group")


@pytest.mark.parametrize("func", default_fill_funcs, ids=lambda x: getattr(x, "__name__", x))
def test_default_fill_value_of_float16_result(impl, func):
    """the default of a float16 result, the one dtype the sweep does not see.

    The defaults of the float64 results are the business of the generic
    sweep - it runs every function over the floating values of the block,
    absent groups included - and the defaults of the integer results over
    its integer values.  What neither sees is the narrow float: min, first
    and their kind keep the dtype of float16 values, and the nan of their
    default has to land in it, against every backend.
    """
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
    ],
)
def test_default_fill_value_table(func, dtype, desired):
    """The default of every function of the package, written out.

    The table is the policy of the package: a nan where the answer can hold
    one, a zero where it cannot, and the value that makes the operation
    neutral - the zero of a sum, the one of a product, the false of a flag.
    Every function of the registry has an entry here, so a function that is
    added without a default is a hole in the table.
    """
    # comparing by repr because neither nan nor the empty sequence compare
    # equal to themselves
    assert repr(default_fill_value(func, dtype)) == repr(desired)


def test_every_function_of_registry_has_default():
    """Every function of the package resolves to a default of its own.

    The table above names them all - a function that is added to the registry
    without a default would be answered with the nan of the generic rule,
    which is no policy at all.  The nan variants share the default of the
    function they skip the nans of.
    """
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
    of them as the integer 5 by its value (#344), in every backend as in the
    group loop.  The numba backend once handed the fill of a call to the next
    one from a cache, whatever its type."""
    group_idx = np.array([0, 2])
    kwargs = {"func": "sum", "dtype": np.int64}
    for fill_value in fills:
        actual = impl.aggregate(group_idx, np.array([1, 2]), fill_value=fill_value, **kwargs)
        desired = aggregate_ref(group_idx, np.array([1, 2]), fill_value=fill_value, **kwargs)
        np.testing.assert_array_equal(actual, desired)
        assert_requested_dtype(impl, actual, np.int64)


@pytest.mark.parametrize("value", scalar_input_values)
@pytest.mark.parametrize("func", ["sum", "prod", "mean"])
def test_scalar_input(impl, func, value):
    group_idx = np.arange(0, 100, dtype=int).repeat(5)
    if func not in ("sum", "prod"):
        with pytest.raises((ValueError, NotImplementedError)):
            impl.aggregate(group_idx, value, func=func)
    else:
        actual = impl.aggregate(group_idx, value, func=func)
        desired = impl.aggregate(group_idx, np.full(group_idx.size, value), func=func)
        np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    "func",
    ["sum", "mean", "min", "max", "median", "std", "var", "first", "last", "cumsum", "array", "sort"],
)
def test_input_arrays_are_not_touched(impl, rng, func):
    """No implementation may write into the data it aggregates.

    The data belongs to the caller, and a write into it would change the
    results of the calls that follow - silently.  The promise holds whether
    the caller hands out writable or read-only arrays.
    """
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


def test_custom_callable(impl, rng):
    def custom_callable(x):
        return x.sum()

    size = (10,)
    axis = -1

    group_idx = np.zeros(size, dtype=int)
    a = random_values(rng, size)

    desired = a.sum(axis=axis, keepdims=True)
    actual = impl.aggregate(group_idx, a, axis=axis, func=custom_callable, fill_value=0)
    assert actual.ndim == a.ndim

    np.testing.assert_allclose(actual, desired)


def test_callable_of_caller_runs_as_is(impl):
    """A callable of the caller is called, whatever its name is.

    A func that is no key of the table of the aliases is the callable of the
    caller, and every backend runs it as it is - a callable is asked for by
    its identity, and its name names nothing.  The name of a function of the
    package is no exception: a callable whose name is one of them is still
    the callable of the caller, in every backend alike.
    """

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
class _spread:
    """The spread of a group, written as an object of one's own.

    A dataclass has its ``__hash__`` taken away by the ``__eq__`` that
    ``eq=True`` gives it, so it can be no key of a dict - which is what makes it
    interesting here: the dispatch table cannot be asked about it at all.
    """

    def __call__(self, x):
        return float(np.max(x) - np.min(x))


class _spread_object:
    """The same aggregation as an object of one's own that is hashable.

    Hashable enough to be a key of the table, and still no function that numba
    could compile: hashability is not the question numba asks.
    """

    def __call__(self, x):
        return float(np.max(x) - np.min(x))


@pytest.mark.parametrize("dtype", [None, np.int64])
def test_unhashable_callable(impl, dtype):
    # not being a key of the dispatch table is no mistake of the func, it is what
    # makes it one of the caller's own: numpy and pure python run it, and numba,
    # which compiles its func, says which kind of func it compiles instead - with
    # a dtype asked for as well
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    if is_numba(impl):
        with pytest.raises(TypeError, match="can only compile a function"):
            impl.aggregate(group_idx, a, func=_spread(), size=2, dtype=dtype)
    else:
        actual = np.asarray(impl.aggregate(group_idx, a, func=_spread(), size=2, dtype=dtype))
        np.testing.assert_allclose(actual, [2.0, 5.0])


def test_unhashable_callable_along_axis(impl):
    # the axis path names the function it validates against, and a func that
    # names no function is the caller's own there as anywhere else
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    if is_numba(impl):
        with pytest.raises(TypeError, match="can only compile a function"):
            impl.aggregate(group_idx, a, func=_spread(), axis=0)
    else:
        actual = np.asarray(impl.aggregate(group_idx, a, func=_spread(), axis=0))
        np.testing.assert_allclose(actual, [2.0, 5.0])


def test_callable_object_is_no_function_for_numba(impl):
    # what ran before keeps running in numpy and pure python, and numba refuses
    # the hashable object as it refused the other one - in its own words, which
    # name the object it was handed rather than the table that could not hold it
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    if is_numba(impl):
        with pytest.raises(TypeError):
            impl.aggregate(group_idx, a, func=_spread_object(), size=2)
    else:
        actual = np.asarray(impl.aggregate(group_idx, a, func=_spread_object(), size=2))
        np.testing.assert_allclose(actual, [2.0, 5.0])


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
    with pytest.raises(ValueError, match="neither a valid function string nor a callable object"):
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


def test_empty_group_idx_raises(impl):
    with pytest.raises(ValueError, match=EMPTY_GROUP_IDX):
        impl.aggregate(np.array([], dtype=int), np.array([], dtype=float))


def test_parameter_missing(impl):
    with pytest.raises(TypeError):
        impl.aggregate(np.arange(5))


def test_shape_mismatch(impl):
    with pytest.raises(ValueError):
        impl.aggregate(np.array((1, 2, 3)), np.array((1, 2)))


# the input the validation of the package refuses - the words are the ones of
# ``numpy_groupies.validation``, and every path into a computation says the
# same ones.  The pure python implementation knows no axis and no sequence of
# sizes, so it refuses those with a ``NotImplementedError`` of its own - the
# proxy of the ``impl`` fixture turns that into a skip.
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
]


@pytest.mark.parametrize(
    ("name", "group_idx", "a", "kwargs", "error", "message"),
    _VALIDATION_CASES,
    ids=[case[0] for case in _VALIDATION_CASES],
)
def test_refused_input_is_refused_in_words_of_package(impl, name, group_idx, a, kwargs, error, message):
    """The validation of the input says the same thing in every path.

    The words are the ones of ``numpy_groupies.validation`` - the negative
    indices, the labels that are no numbers, the labels beyond the size - so
    that a caller of any of the backends reads one complaint and not three.
    """
    with pytest.raises(error, match=message):
        impl.aggregate(group_idx, a, func="sum", **kwargs)


@pytest.mark.parametrize(
    "values",
    [{"0": 1, "1": 2}, {1, 2}, frozenset({1, 2}), iter([1, 2]), (x for x in (1, 2))],
    ids=["dict", "set", "frozenset", "iterator", "generator"],
)
def test_pure_python_path_refuses_non_sequence_values(values):
    """The values of a call are a sequence of values.

    A mapping and a set are no such sequence: iterating over them yields
    their keys, and the answer would be the one of the keys instead of the
    one of the values - silently.  A generator is spent by the first look at
    it.  The pure python path reads the values as a python sequence, so it
    is the path that has to say so.
    """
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


@pytest.mark.parametrize(
    ("answer", "error"),
    [(np.nan, LossyConversionError), (np.inf, OutOfRangeError), (-np.inf, OutOfRangeError)],
    ids=["nan", "inf", "-inf"],
)
def test_pure_python_path_refuses_callable_answer_no_integer_holds(answer, error):
    """The answer of a callable of the caller's own in an integer dtype: a
    nan an integer holds only with a loss, an infinity is beyond every
    integer."""
    with pytest.raises(error) as refusal:
        npg_purepy.aggregate(np.array([0, 0]), [1.0, 2.0], func=lambda group: answer, dtype=int)
    assert refusal.type is error


def test_out_argument_is_of_numba_backend(impl):
    """``out=`` is the numba business, and the others say so.

    The protocol of the public ``aggregate`` promises it: only the numba
    implementation honours the argument, the others raise it.
    """
    group_idx = np.array([0, 0, 1])
    a = np.array([1.0, 2.0, 3.0])
    out = np.empty(2)
    if is_numba(impl):
        ret = impl.aggregate(group_idx, a, func="sum", out=out)
        assert ret is out
        np.testing.assert_array_equal(out, [3.0, 3.0])
    else:
        with pytest.raises(NotImplementedError, match="out="):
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
    """what an absent group is filled with, and which fill value is refused.

    Only the calls the default does not answer anyway are collected here:
    what is left is the override of the default and the value the result
    cannot hold - the nan for a count, a flag or a position, which the
    package refuses before it computes anything.  The one-out-per-item
    functions are the business of :mod:`.test_axis` - they have no absent
    group to fill at all.
    """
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


def test_callable_of_caller_fills_absent_group_like_result(impl):
    """the fill of a callable of the caller's own follows the dtype of the
    result, and that one is the same in every backend.

    Without a dtype of the caller the answer of a callable is read as a
    float - the numpy based backends build their answer in float64 and the
    numba one does the same now - so an absent group takes the nan of the
    generic rule, whether the values were integers or floats.  The dtype
    the caller asks for decides where the result cannot hold the nan: an
    integer result is filled with 0.
    """
    group_idx = np.array([0, 0, 2, 2])  # group 1 is never named

    def total(x):
        return float(np.sum(x))

    for values in (np.array([1, 2, 4, 8]), np.array([1.0, 2.0, 4.0, 8.0])):
        actual = np.asarray(impl.aggregate(group_idx, values, func=total))
        assert actual[1] != actual[1], "an absent group takes the nan of the generic rule"

    # the dtype of the caller is the one the fill has to fit
    actual = impl.aggregate(group_idx, np.array([1.0, 2.0, 4.0, 8.0]), func=total, dtype=np.int64)
    np.testing.assert_array_equal(actual, [3, 0, 12])
    assert_requested_dtype(impl, actual, np.int64)


def test_arg_reductions_name_position_in_input(impl):
    """the position an arg reduction reports is one in the input, not in an
    array the backend had to build on the way to it, and a group holding a nan
    has no extreme to point at - so it names no position at all and takes the
    fill value of its function.
    """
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
# with - none for a fill that is taken: a whole number, of any type (#344)
_POSITION_FILLS = [
    (5, None),
    (np.int32(5), None),
    (np.uint8(5), None),
    (-1, None),
    (True, None),
    (np.bool_(True), None),
    # a 0-d array is the scalar it holds (#304)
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
def test_position_or_count_takes_an_integer_fill_alone(impl, func, dtype, fill_value, refusal):
    """The position of a row and the number of rows are whole numbers, and so
    is the fill of a group without one: an integer of python or numpy, a bool,
    a whole float, a complex number without an imaginary part and an array of
    no dimension holding one fill it as the integer they are (#344, #304).  A
    number that is no whole one is refused with a ``LossyConversionError``, every other
    fill with a ``TypeError`` by every backend - a sequence and an array of
    numpy even where they hold one integer, a fraction and a duration (which
    numpy counts among its
    integers), in one sentence where the kind of a temporal fill has none of
    its own.  The values are numbers or dates alike: the fill is a position or
    a count, not a value of them (#240)."""
    name = func if isinstance(func, str) else {np.argmax: "argmax", len: "len"}[func]
    is_position = answers_position(name)
    group_idx = np.array([0, 2])
    a = np.array([1, 2]).astype(dtype)
    if refusal is not None:
        # (a duration is refused by the rules of its kind, in their words)
        answer = "the position of a row" if is_position else "a count of rows"
        words = None if isinstance(fill_value, np.timedelta64) else f"answers {answer} - fill_value must be"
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
    message = FILL_NOT_POSITION if answers_position(func) else FILL_NOT_COUNT
    with pytest.raises(refusal, match=re.escape(message.format(func=func, fill=fill_value))):
        aggregate_ref(group_idx, a, func=func, fill_value=fill_value)


@pytest.mark.parametrize("func", ["sum", "mean", "all", "len", "argmax", "min", "sort"])
def test_none_is_refused_where_no_result_holds_it(impl, func):
    """``fill_value=None`` is a value, and only an object result holds one.

    The sentinel that asks for the default of a function is ``DEFAULT_FILL_VALUE``
    and the suite pins ``None`` as the value of an empty sequence result
    (`test_fill_value`).  Asked of a number, a flag, a count, a position or the
    values of a sort, the request used to be answered three different ways:
    ``isnan`` of an object (numpy), a kernel that failed to type (numba) and a
    ``None`` written into a column of floats (purepy, making the result an
    object array).
    """
    labels = np.array([0, 2])
    a = np.array([1.0, 2.0])  # group 1 is never named
    with pytest.raises(TypeError, match=re.escape(FILL_NONE_NOT_HELD)):
        impl.aggregate(labels, a, func=func, size=3, fill_value=None)
