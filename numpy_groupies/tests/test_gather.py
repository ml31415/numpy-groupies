"""The gather of a result: the answer of every group, back on the input, alike in every backend."""

import numpy as np
import pytest
from numba.core.dispatcher import Dispatcher

from numpy_groupies import npg_numba, npg_numpy, npg_purepy
from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.gathering import bind_uaggregate
from numpy_groupies.npg_numba import gather, mt
from numpy_groupies.npg_numba.gather import _gather_1d
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, is_numba, is_purepy
from numpy_groupies.validation import check_indices_in_range


@pytest.mark.parametrize(
    ("groups", "byteorder", "first_label"),
    # labels and a result of another byte order, gathered as the native ones into the native byte order; negative
    # labels down to minus the number of groups count from the end, as numpy indexes
    [(7, "=", 0), (1000, "=", 0), (7, ">", 0), (7, "=", -7)],
    ids=["few groups", "many groups", "big-endian", "counted from the end"],
)
def test_unpack_is_the_same(impl, rng, groups, byteorder, first_label):
    """Every backend gathers the same, over labels in shuffled order and groups of equal size."""
    group_idx = np.repeat(np.arange(first_label, first_label + groups), 20)
    rng.shuffle(group_idx)
    vals = rng.standard_normal(groups)
    group_idx = group_idx.astype(group_idx.dtype.newbyteorder(byteorder))
    vals = vals.astype(vals.dtype.newbyteorder(byteorder))
    actual = impl.unpack(group_idx, vals)
    np.testing.assert_array_equal(actual, vals[group_idx])
    if is_purepy(impl):
        # the result of the pure python implementation is a list - the gather
        # of a list is a list as well
        assert isinstance(actual, list)
    else:
        assert actual.dtype.isnative


# the result the refused gathers below gather from: two groups
_RET = np.array([10.0, 20.0])

# an index at or beyond the number of groups of the result, or below minus it, names no group
_INDICES_OUT_OF_RANGE = [
    pytest.param(np.array([0, 2]), id="at the number of groups"),
    pytest.param(np.array([5, 0]), id="beyond the number of groups"),
    pytest.param(np.array([0, -3]), id="below minus the number of groups"),
    pytest.param(np.array([0, 2], dtype=np.int8), id="int8"),
    pytest.param(np.array([0, 2**63], dtype=np.uint64), id="uint64 beyond int64"),
]


# the doors of the gather, each called with the labels of a row above: unpack of every backend, and the paths of
# the numba gather beside its jitted loop - into the caller's array, fancy indexing for a result compiled code takes
# no values of, and the chunks of the parallel path (the labels behind enough labels in range to reach it)
_GATHERS = [
    pytest.param(lambda group_idx: npg_purepy.unpack(group_idx, _RET), id="purepy"),
    pytest.param(lambda group_idx: npg_numpy.unpack(group_idx, _RET), id="numpy"),
    pytest.param(lambda group_idx: npg_numba.unpack(group_idx, _RET), id="numba"),
    pytest.param(
        lambda group_idx: npg_numba.unpack_into(group_idx, _RET, np.empty(group_idx.shape)), id="numba unpack_into"
    ),
    pytest.param(lambda group_idx: npg_numba.unpack(group_idx, _RET.astype(object)), id="numba object result"),
    pytest.param(
        lambda group_idx: npg_numba.unpack(
            np.r_[np.zeros(4 * mt.GATHER_MT_MIN_VALUES, dtype=group_idx.dtype), group_idx], _RET
        ),
        id="numba parallel path",
        marks=pytest.mark.mt,
    ),
]


@pytest.mark.parametrize("group_idx", _INDICES_OUT_OF_RANGE)
@pytest.mark.parametrize("gather_labels", _GATHERS)
def test_gather_refuses_index_out_of_range(gather_labels, group_idx):
    """Every backend and every path of the numba gather refuses an index that names no group of the result, as
    the check of the package does."""
    assert_refuses_alike(lambda: gather_labels(group_idx), lambda: check_indices_in_range(group_idx, _RET.size))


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
