"""The gather of a result: the answer of every group, back on the input, alike in every backend."""

import numpy as np
import pytest
from numba.core.dispatcher import Dispatcher

from numpy_groupies import npg_numba, npg_numpy, npg_purepy
from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.gathering import bind_uaggregate
from numpy_groupies.npg_numba import gather, mt
from numpy_groupies.npg_numba.gather import _gather_1d
from numpy_groupies.npg_numpy.gather import check_rows_in_no_group_filled
from numpy_groupies.npg_numpy.labeling import Labeling
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when, is_numba, is_purepy
from numpy_groupies.validation import DEFAULT_FILL_VALUE, check_indices_in_range


@pytest.mark.parametrize(
    ("groups", "byteorder", "first_label"),
    # labels and a result of another byte order, gathered as the native ones into the native byte order; a negative
    # label is a row in no group, which holds the nan of the floats
    [(7, "=", 0), (1000, "=", 0), (7, ">", 0), (7, "=", -3)],
    ids=["few groups", "many groups", "big-endian", "rows in no group"],
)
def test_unpack_is_the_same(impl, rng, groups, byteorder, first_label):
    """Every backend gathers the same, over labels in shuffled order and groups of equal size."""
    group_idx = np.repeat(np.arange(first_label, first_label + groups), 20)
    rng.shuffle(group_idx)
    vals = rng.standard_normal(groups)
    desired = np.where(group_idx >= 0, vals[np.maximum(group_idx, 0)], np.nan)
    group_idx = group_idx.astype(group_idx.dtype.newbyteorder(byteorder))
    vals = vals.astype(vals.dtype.newbyteorder(byteorder))
    actual = impl.unpack(group_idx, vals)
    np.testing.assert_array_equal(actual, desired)
    if is_purepy(impl):
        # the result of the pure python implementation is a list - the gather
        # of a list is a list as well
        assert isinstance(actual, list)
    else:
        assert actual.dtype.isnative


# the labels the fills below are gathered by: a row in no group between two rows of a group
_ONE_ROW_IN_NO_GROUP = np.array([1, -1, 0])

# without a fill a row in no group holds the missing value of the result
_DEFAULT_FILLS = [
    pytest.param(_ONE_ROW_IN_NO_GROUP, np.array([0.5, 2.0]), {}, np.array([2.0, np.nan, 0.5]), id="floats"),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array([1 + 1j, 2.0]),
        {},
        np.array([2.0, complex(np.nan, np.nan), 1 + 1j]),
        id="complex",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array(["x", None], dtype=object),
        {},
        np.array([None, np.nan, "x"], dtype=object),
        id="objects",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array(["2021-01-02", "2021-03-04"], dtype="M8[D]"),
        {},
        np.array(["2021-03-04", "NaT", "2021-01-02"], dtype="M8[D]"),
        id="dates",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array([5, 7], dtype="m8[s]"),
        {},
        np.array([7, "NaT", 5], dtype="m8[s]"),
        id="durations",
    ),
]
# the fill of the caller is read as a value of the result: the dtype widens for a fill it does not hold
_FILLS_OF_THE_CALLER = [
    pytest.param(_ONE_ROW_IN_NO_GROUP, np.array([5, 7]), {"fill_value": -1}, np.array([7, -1, 5]), id="integers"),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array([5, 7]),
        {"fill_value": np.nan},
        np.array([7.0, np.nan, 5.0]),
        id="nan among integers",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array([5, 7], dtype=np.int8),
        {"fill_value": 300},
        np.array([7, 300, 5], dtype=np.int32),
        id="300 in int8",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP, np.array([True, False]), {"fill_value": True}, np.array([False, True, True]), id="flags"
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array(["a", "bb"]),
        {"fill_value": "ccc"},
        np.array(["bb", "ccc", "a"]),
        id="a longer string",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array([5, 7], dtype="m8[s]"),
        {"fill_value": np.timedelta64(9000, "ms")},
        np.array([7, 9, 5], dtype="m8[s]"),
        id="a duration of another unit",
    ),
    pytest.param(
        _ONE_ROW_IN_NO_GROUP,
        np.array(["2021-01-02", "2021-03-04"], dtype="M8[D]"),
        {"fill_value": 0},
        np.array(["2021-03-04", "1970-01-01", "2021-01-02"], dtype="M8[D]"),
        id="a tick among dates",
    ),
]
# a result without a missing value takes labels without a negative one; the dtype is the one the fill decides,
# whether a row needs the fill or not
_NO_ROW_IN_NO_GROUP = [
    pytest.param(np.array([1, 0, 1]), np.array([5, 7]), {}, np.array([7, 5, 7]), id="integers without a fill"),
    pytest.param(
        np.array([1, 0, 1]), np.array(["a", "bb"]), {}, np.array(["bb", "a", "bb"]), id="strings without a fill"
    ),
    pytest.param(
        np.array([1, 0, 1]), np.array([5, 7]), {"fill_value": 0.5}, np.array([7.0, 5.0, 7.0]), id="a fill of floats"
    ),
]


@deselect_when(
    lambda impl, ret: is_purepy(impl) and ret.dtype.kind in "mMO",
    reason="the pure python backend knows no dates, durations or objects",
)
@pytest.mark.parametrize(
    ("group_idx", "ret", "kwargs", "desired"), [*_DEFAULT_FILLS, *_FILLS_OF_THE_CALLER, *_NO_ROW_IN_NO_GROUP]
)
def test_unpack_fills_rows_in_no_group(impl, group_idx, ret, kwargs, desired):
    """A negative index is a row in no group: it holds the fill, in the dtype of the result widened for it."""
    actual = impl.unpack(group_idx, ret, **kwargs)
    # (item by item: a nan among objects is equal to a nan here)
    np.testing.assert_equal(list(actual), list(desired))
    if not is_purepy(impl):
        assert actual.dtype == desired.dtype


# the result the refused gathers below gather from: two groups
_RET = np.array([10.0, 20.0])

# an index at or beyond the number of groups of the result names no row of it
_INDICES_OUT_OF_RANGE = [
    pytest.param(np.array([0, 2]), id="at the number of groups"),
    pytest.param(np.array([5, 0]), id="beyond the number of groups"),
    pytest.param(np.array([-3, 5]), id="beyond the number of groups, a row in no group before it"),
    pytest.param(np.array([0, 2], dtype=np.int8), id="int8"),
    pytest.param(np.array([0, 2**63], dtype=np.uint64), id="uint64 beyond int64"),
]


# the doors of the gather, each called with the labels and the result of a row above: unpack of every backend, the
# inverse of a labeling (the unpack of its uniques), and the paths of the numba gather beside its jitted loop - into
# the caller's array, fancy indexing for a result compiled code takes no values of, and the chunks of the parallel
# path (the labels behind enough labels in range to reach it)
_GATHERS = [
    pytest.param(lambda group_idx, ret: npg_purepy.unpack(group_idx, ret), id="purepy"),
    pytest.param(lambda group_idx, ret: npg_numpy.unpack(group_idx, ret), id="numpy"),
    pytest.param(lambda group_idx, ret: npg_numba.unpack(group_idx, ret), id="numba"),
    pytest.param(lambda group_idx, ret: Labeling(group_idx, ret).inverse(group_idx), id="inverse"),
    pytest.param(
        lambda group_idx, ret: npg_numba.unpack_into(group_idx, ret, np.empty(group_idx.shape, ret.dtype)),
        id="numba unpack_into",
    ),
    pytest.param(lambda group_idx, ret: npg_numba.unpack(group_idx, ret.astype(object)), id="numba object result"),
    pytest.param(
        lambda group_idx, ret: npg_numba.unpack(
            np.r_[np.zeros(4 * mt.GATHER_MT_MIN_VALUES, dtype=group_idx.dtype), group_idx], ret
        ),
        id="numba parallel path",
        marks=pytest.mark.mt,
    ),
]


@pytest.mark.parametrize("group_idx", _INDICES_OUT_OF_RANGE)
@pytest.mark.parametrize("gather_labels", _GATHERS)
def test_gather_refuses_index_out_of_range(gather_labels, group_idx):
    """Every backend and every path of the numba gather refuses an index beyond the rows of the result, as the
    check of the package does."""
    assert_refuses_alike(lambda: gather_labels(group_idx, _RET), lambda: check_indices_in_range(group_idx, _RET.size))


@pytest.mark.parametrize(
    "ret",
    [np.array([10, 20]), np.array([True, False]), np.array(["a", "bb"])],
    ids=["integers", "flags", "strings"],
)
# (an object result holds its nan)
@pytest.mark.parametrize("gather_labels", [door for door in _GATHERS if door.id != "numba object result"])
def test_gather_refuses_row_in_no_group_without_fill(gather_labels, ret):
    """A result without a missing value refuses a negative index without a fill, on every path, as the check of
    the package does."""
    assert_refuses_alike(
        lambda: gather_labels(np.array([0, -1, 1]), ret),
        lambda: check_rows_in_no_group_filled(DEFAULT_FILL_VALUE, ret.dtype),
    )


def _bind_uaggregate_of(impl):
    """The ``uaggregate`` of the backend, bound as the package binds its own."""
    return bind_uaggregate(impl.aggregate, impl.unpack, gather.gather_into if is_numba(impl) else None)


# the functions of a value per item, by name and by an alias; uaggregate answers their result as aggregate does
_FUNCTIONS_OF_A_VALUE_PER_ITEM = [
    *(name for name, spec in FUNCTIONS.items() if spec.one_per_item),
    "nancumsum",
    pytest.param(np.cumsum, id="np.cumsum"),
]


@pytest.mark.parametrize("func", _FUNCTIONS_OF_A_VALUE_PER_ITEM)
@pytest.mark.parametrize(
    "group_idx",
    # labels beyond the number of items included: the result has a row per item, not per group
    [np.array([0, 1, 0, 1]), np.array([5, 5, 7, 5])],
    ids=["labels of the items", "labels beyond the items"],
)
def test_uaggregate_answers_value_per_item_as_aggregate(impl, func, group_idx):
    """A function of a value per item has answered every item: uaggregate gives the result of aggregate, which
    the reference computes."""
    a = np.array([3.0, 1.0, 4.0, 2.0])
    actual = _bind_uaggregate_of(impl)(group_idx, a, func=func)
    np.testing.assert_array_equal(actual, aggregate_ref(group_idx, a, func=func))


@pytest.mark.mt
def test_parallel_path_is_the_same(rng):
    """The plain loop and the parallel path of the numba gather answer the same: every
    value writes one position of its own.
    """

    for n in (mt.GATHER_MT_MIN_VALUES - 1, mt.GATHER_MT_MIN_VALUES, 4 * mt.GATHER_MT_MIN_VALUES):
        group_idx = rng.integers(0, 7, size=n)
        vals = rng.standard_normal(7)
        np.testing.assert_array_equal(npg_numba.unpack(group_idx, vals), vals[group_idx])


@pytest.mark.mt
def test_parallel_path_keeps_shape_of_out(rng):
    """The gather fills every position of the caller's array and nothing beside it."""

    n = 3 * mt.GATHER_MT_MIN_VALUES + 7
    group_idx = rng.integers(0, 1000, n)
    ret = rng.random(1000)
    out = np.empty(n)
    actual = gather.unpack_into(group_idx, ret, out)
    assert actual is out
    np.testing.assert_array_equal(out, ret[group_idx])


def test_unpack_into_gathers_into_byte_order_of_out():
    """The caller's array keeps its byte order: labels and a result of another one are gathered all the same."""
    group_idx = np.array([1, 0, 1], dtype=">i8")
    ret = np.array([1.5, 2.5], dtype=">f8")
    out = np.empty(3, dtype=ret.dtype)
    assert gather.unpack_into(group_idx, ret, out) is out
    assert out.dtype == ret.dtype
    np.testing.assert_array_equal(out, ret[group_idx])


def test_parallelism_follows_model(rng):
    """The floor of the gather is within the model's margin; below it the result is the same."""
    n_threads = mt.mt_thread_count()
    if n_threads < 2:
        pytest.skip("the machine has no second thread to compare against")
    # the model of the reductions with no groups and no partial matrix: the
    # gather moves the bytes and holds no state
    ratio = mt.estimate_mt_ratio(0, n_threads, mt.GATHER_MT_MIN_VALUES, 0)
    assert ratio <= mt.MT_MAX_RATIO, "the floor of the gather is above the size the model pays for"

    # below the floor the plain loop runs - and the result is the same either
    # way, because every value writes the one position of its own
    group_idx = rng.integers(0, 10, 1000)
    vals = rng.standard_normal(10)
    out = np.empty(1000)
    gather.unpack_into(group_idx, vals, out)
    np.testing.assert_array_equal(out, vals[group_idx])


def test_gather_is_jitted():
    """The gather of the results stays jitted, as the docstring of ``unpack_into`` promises."""
    assert isinstance(_gather_1d, Dispatcher)


def test_uaggregate_gathers_collected_groups():
    """The collecting function answers an object array, whose values no
    compiled loop takes - it is gathered all the same."""
    group_idx = np.array([0, 1, 0])
    actual = npg_numba.unpack(group_idx, npg_numba.aggregate(group_idx, np.array([1.0, 2.0, 3.0]), func="array"))
    assert actual.dtype == object
    for values, desired in zip(actual, ([1.0, 3.0], [2.0], [1.0, 3.0]), strict=True):
        np.testing.assert_array_equal(values, desired)
    out = np.empty(3, dtype=object)
    assert npg_numba.unpack_into(group_idx, npg_numba.aggregate(group_idx, np.arange(3.0), func="array"), out) is out
