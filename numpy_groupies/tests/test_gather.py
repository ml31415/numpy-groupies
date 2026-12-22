"""The gather of a result: the answer of every group, back on the input, alike in every backend."""

import numpy as np
import pytest
from numba.core.dispatcher import Dispatcher

from numpy_groupies import npg_numba
from numpy_groupies.npg_numba import gather, mt
from numpy_groupies.npg_numba.gather import _gather_1d
from numpy_groupies.tests.helpers import is_purepy, random_values


@pytest.mark.parametrize(
    ("groups", "byteorder"),
    # labels and a result of another byte order, gathered as the native ones into the native byte order
    [(7, "="), (1000, "="), (7, ">")],
    ids=["few groups", "many groups", "big-endian"],
)
def test_unpack_is_the_same(impl, rng, groups, byteorder):
    """Every backend gathers the same, over labels in shuffled order and groups of equal size."""
    group_idx = np.repeat(np.arange(groups), 20)
    rng.shuffle(group_idx)
    vals = random_values(rng, groups)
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


@pytest.mark.mt
def test_parallel_path_is_the_same(rng):
    """The plain loop and the parallel path of the numba gather answer the same: every
    value writes one position of its own.
    """

    for n in (mt.GATHER_MT_MIN_VALUES - 1, mt.GATHER_MT_MIN_VALUES, 4 * mt.GATHER_MT_MIN_VALUES):
        group_idx = rng.integers(0, 7, size=n)
        vals = random_values(rng, 7)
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
    vals = random_values(rng, 10)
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
