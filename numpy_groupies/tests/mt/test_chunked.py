"""The chunked path of the numba kernels: the reductions that split the values
into chunks, reduce every chunk into a state of its own and fold the states.

The tests say three things about it: it gives the same result as the
sequential path, the result with one thread is the one of the sequential path
bit for bit, and the number of the threads can be steered.  The last of these
was not true for a while and could not be noticed: the number of the threads
was read once, when the wrappers of the kernels were built at the import of
the package, so the tests that steer it were comparing a call with itself.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba import aggregate, mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.ops import averaging, order
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.mt.helpers import (
    CHUNKABLE,
    assert_same,
    is_planned_parallel,
    run_both_ways,
    thread_counts,
)
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt


def test_thread_count_can_be_steered():
    # the number of the threads is the one of the pool of numba - a caller
    # who sets it gets it, and there is no knob of our own.  Only the pool
    # nobody chose, the hardware threads numba starts with, ends at the
    # physical cores of the machine
    start = nb.config.NUMBA_NUM_THREADS
    nb.set_num_threads(2)
    assert mt.mt_thread_count() == 2
    nb.set_num_threads(1)
    assert mt.mt_thread_count() == 1
    nb.set_num_threads(start)
    if mt.is_pool_set_by_hand(start):
        assert mt.mt_thread_count() == start
    else:
        assert mt.mt_thread_count() == min(start, mt.TEAM_LIMIT)


@pytest.mark.parametrize("func", ["sum", "mean", "std", "argmax", "first"])
def test_given_size_plans_as_the_driver_does(func, data):
    # with the size given the threads are planned before the call, without it
    # by the driver: the same plan, so the same chunks and the same bits
    group_idx, values = data
    size = int(group_idx.max()) + 1
    scanned = aggregate(group_idx, values, func=func)
    given = aggregate(group_idx, values, func=func, size=size)
    np.testing.assert_array_equal(given, scanned)


def test_parallel_call_leaves_the_pool_as_it_was(data):
    # the calls narrow the pool to their team while they run, and only then
    group_idx, values = data
    pool = nb.get_num_threads()
    for func in ("sum", "median", "argmax", "first", lambda block: block.sum()):
        aggregate(group_idx, values, func=func)
        aggregate(group_idx, values, func=func, size=int(group_idx.max()) + 1)
        assert nb.get_num_threads() == pool


@pytest.mark.parametrize("func", CHUNKABLE)
def test_parallel_path_gives_result_of_sequential_one(func, data):
    group_idx, values = data
    nb.set_num_threads(2)
    parallel = aggregate(group_idx, values, func=func)
    nb.set_num_threads(1)
    sequential = aggregate(group_idx, values, func=func)
    np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("func", CHUNKABLE)
def test_one_thread_gives_sequential_result(func, data):
    group_idx, values = data
    nb.set_num_threads(1)
    one = aggregate(group_idx, values, func=func)
    nb.set_num_threads(2)
    many = aggregate(group_idx, values, func=func)
    nb.set_num_threads(1)
    sequential = aggregate(group_idx, values, func=func)
    # with one thread the sequential path runs, and it is the one that has
    # always run - bit for bit
    np.testing.assert_allclose(one, sequential, rtol=0, atol=0, equal_nan=True)
    np.testing.assert_allclose(many, sequential, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("func", CHUNKABLE)
def test_number_of_threads_does_not_change_result(func, data):
    group_idx, values = data
    results = []
    for threads in thread_counts():
        nb.set_num_threads(threads)
        results.append(aggregate(group_idx, values, func=func))
    # the chunks are twice as many as the threads and the number of them
    # changes with the number of the threads, so the sums of the floats add up
    # in a different order - the results agree to the last bits, and the
    # extremes, the counts and the logic agree exactly
    for actual in results[1:]:
        np.testing.assert_allclose(actual, results[0], rtol=1e-12, equal_nan=True)


def test_too_few_values_take_sequential_path(rng):
    # below the threshold of the cost model the parallel path is not used, and
    # the result is the one of the sequential path bit for bit
    group_idx = rng.integers(0, 100, 1000)
    values = rng.random(1000)
    nb.set_num_threads(2)
    parallel = aggregate(group_idx, values, func="sum")
    nb.set_num_threads(1)
    sequential = aggregate(group_idx, values, func="sum")
    np.testing.assert_allclose(parallel, sequential, rtol=0, atol=0, equal_nan=True)


def test_nan_variants_give_same_result(rng):
    group_idx = rng.integers(0, 100, 200_000)
    values = rng.random(200_000)
    values[group_idx == 2] = np.nan
    # allnan and anynan are the nan variants themselves - they have no twin
    for func in ("sum", "prod", "len", "all", "any", "max", "min", "mean", "var", "std"):
        nb.set_num_threads(2)
        parallel = aggregate(group_idx, values, func="nan" + func)
        nb.set_num_threads(1)
        sequential = aggregate(group_idx, values, func="nan" + func)
        np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)


def test_complex_input_gives_same_result(rng):
    # the complex input has no order, so the extremes compare the way the
    # kernel compares them - and the fold of the states has to as well
    group_idx = rng.integers(0, 100, 200_000)
    values = rng.random(200_000) + 1j * rng.random(200_000)
    for func in ("sum", "max", "min", "mean", "var", "std"):
        nb.set_num_threads(2)
        parallel = aggregate(group_idx, values, func=func)
        nb.set_num_threads(1)
        sequential = aggregate(group_idx, values, func=func)
        np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("complex_values", [True, False], ids=["complex-values", "real-values-complex-dtype"])
@pytest.mark.parametrize("func", ["prod", "nanprod"])
def test_complex_products_give_same_result(rng, func, complex_values):
    # the product of complex values is numpy's formula in either path, and a
    # chunk without a value of a group leaves it alone - times the 1 the chunk
    # holds, inf+nanj of the group would turn into nan+nanj.  The values have
    # a magnitude of one, so the product of a group neither under- nor
    # overflows; group 100 sits in the first rows alone.  Real values asked
    # for in a complex dtype take the complex product as well
    group_idx = rng.integers(0, 100, 200_000)
    values = np.exp(1j * rng.random(200_000)) if complex_values else np.exp(rng.random(200_000) * 1e-6)
    values[::7] = np.nan
    group_idx[:2] = 100
    values[:2] = [np.inf, np.nan]
    kwargs = {} if complex_values else {"dtype": np.complex128}
    parallel, sequential = run_both_ways(group_idx, values, func, **kwargs)
    np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(parallel[100].real, sequential[100].real)
    np.testing.assert_array_equal(parallel[100].imag, sequential[100].imag)


def test_groups_without_value_keep_fill_value(rng):
    # a group that no chunk received a value for stays untouched - the fold
    # of the states has to keep that, and the custom fill value has to reach
    # such a group
    # only ten of the hundred groups receive a value
    group_idx = rng.integers(0, 10, 200_000)
    values = rng.random(200_000)
    for func in ("sum", "prod", "max", "min", "mean"):
        for fill in (DEFAULT_FILL_VALUE, -1.0):
            nb.set_num_threads(2)
            parallel = aggregate(group_idx, values, func=func, size=100, fill_value=fill)
            nb.set_num_threads(1)
            sequential = aggregate(group_idx, values, func=func, size=100, fill_value=fill)
            np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)


def test_dispersion_honours_ddof(rng):
    # the ddof is the argument of the operation of its own - the parallel
    # driver takes it like the sequential one
    group_idx = rng.integers(0, 100, 200_000)
    values = rng.random(200_000)
    for ddof in (0, 1, 2):
        nb.set_num_threads(2)
        parallel = aggregate(group_idx, values, func="var", ddof=ddof)
        nb.set_num_threads(1)
        sequential = aggregate(group_idx, values, func="var", ddof=ddof)
        np.testing.assert_allclose(parallel, sequential, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("kind", ["small", "far-apart", "bool"])
def test_dispersion_keeps_result_of_integer_input(rng, kind):
    # the integer input is centered on the first value of its group, and
    # every chunk has its own first value - the fold of the two states has
    # to correct for the two anchors, whose distance squared leaves int64
    # beyond 2**31.5; booleans are not centered at all (few groups: their
    # anchors were read unwritten, from memory that held other values)
    group_idx = rng.integers(0, 3, 200_000)
    if kind == "small":
        values = rng.integers(-1000, 1000, 200_000)
    elif kind == "far-apart":
        values = rng.integers(-(10**12), 10**12, 200_000)
    else:
        values = rng.random(200_000) < 0.3
    for func in ("var", "std"):
        nb.set_num_threads(1)
        one = aggregate(group_idx, values, func=func)
        nb.set_num_threads(2)
        many = aggregate(group_idx, values, func=func)
        np.testing.assert_allclose(many, one, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    ("low", "high", "dtype"),
    [(-(2**63), 2**63 - 1, np.int64), (2**64 - 2**40, 2**64 - 1, np.uint64)],
    ids=["across int64", "top of uint64"],
)
def test_integer_mean_folds_exact_sums(rng, low, high, dtype):
    # the chunks fold the exact sums of their groups in two words, so every
    # number of the threads answers the float64 of the exact quotient, bit
    # for bit - for values whose sums wrap int64 up and down, and for the
    # uint64 values that carry a 2**64 of their own (the ticks close to each
    # other fold in test_temporal_ticks)
    group_idx = rng.integers(0, 100, 200_000)
    values = rng.integers(low, high, 200_000, dtype=dtype, endpoint=True)
    f64 = np.dtype(np.float64)
    state_bytes = averaging._mean_state_bytes(StateLayout(f64, f64, values.dtype))
    assert is_planned_parallel(100, 2, len(values), state_bytes=state_bytes)
    desired = aggregate_ref(group_idx, values, func="mean")
    for threads in thread_counts():
        nb.set_num_threads(threads)
        np.testing.assert_array_equal(aggregate(group_idx, values, func="mean"), desired)


def test_fault_of_indices_is_complained_about(rng):
    # the parallel path cannot raise out of its region, so the kernel
    # remembers the fault and the driver raises the very same complaint
    group_idx = rng.integers(0, 100, 200_000)
    values = rng.random(200_000)
    group_idx[17] = -1
    nb.set_num_threads(2)
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(group_idx, values, func="sum")
    # an index beyond the size that was asked for
    group_idx[17] = 100
    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=100))):
        aggregate(group_idx, values, func="sum", size=100)


@pytest.mark.parametrize("func", CHUNKABLE)
def test_fewer_threads_than_pool_has_do_not_lose_chunk(func, data):
    # a call for two threads on a pool of six still hands its chunks to those
    # six, and a state per thread indexed by the id of the thread that took a
    # chunk is then read out of its range - silently, inside the compiled
    # function - and the result is a sum over less than the values of the
    # group.  The state belongs to the chunk, so the test says the result
    # does not depend on the number of the threads.
    group_idx, values = data
    if nb.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("the machine has no second thread to compare against")
    nb.set_num_threads(2)
    few = aggregate(group_idx, values, func=func)
    nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)
    many = aggregate(group_idx, values, func=func)
    np.testing.assert_allclose(many, few, rtol=1e-12, equal_nan=True)


def test_number_of_threads_of_call_reaches_kernel(data):
    # the number of the threads is asked of every call: a number captured when
    # the wrapper of the operation was built would be the number the package
    # was imported with, whatever the caller does with numba.set_num_threads after
    # that - and the sequential path would be unreachable
    group_idx, values = data
    if nb.get_num_threads() < 2:
        pytest.skip("the machine has no second thread to compare against")
    nb.set_num_threads(1)
    one = aggregate(group_idx, values, func="sum")
    # the parallel path adds the values of a group in the order of the chunks
    # and not in the order of the values, which the last bits of a float sum
    # do notice - a result identical to the one of the single thread is a
    # result of the single thread
    for threads in thread_counts()[1:]:  # the ones above one
        nb.set_num_threads(threads)
        many = aggregate(group_idx, values, func="sum")
        assert not np.array_equal(one, many)


def test_python_call_of_kernel_takes_parallel_path(data):
    # a kernel called by its name plans its threads like aggregate() does: the
    # float sum of several threads differs in its last bits from the one of a
    # single thread, and is the very sum aggregate() answers
    group_idx, values = data
    if nb.get_num_threads() < 2:
        pytest.skip("the machine has no second thread to compare against")
    nb.set_num_threads(1)
    one = npg_numba.sum(group_idx, values)
    for threads in thread_counts()[1:]:  # the ones above one
        nb.set_num_threads(threads)
        many = npg_numba.sum(group_idx, values)
        assert not np.array_equal(one, many)
        np.testing.assert_array_equal(many, aggregate(group_idx, values, func="sum"))


@njit_stable
def _sum_in_jitted_code(group_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    return npg_numba.sum(group_idx, values)


def test_jitted_call_of_kernel_stays_sequential(data):
    # compiled code calls the sequential driver whatever the pool holds: a
    # compiled function that calls a parallel one is not cached on disk
    group_idx, values = data
    nb.set_num_threads(1)
    one = npg_numba.sum(group_idx, values)
    for threads in thread_counts():
        nb.set_num_threads(threads)
        np.testing.assert_array_equal(_sum_in_jitted_code(group_idx, values), one)


def test_python_call_of_group_kernel_gives_result_of_aggregate(group_data):
    # the operations that cut the groups into ranges answer the sequential
    # result bit for bit, so no result tells their two paths apart: the kernel
    # has a parallel driver, the call is large enough for it, and the answer
    # is the one of aggregate()
    group_idx, values = group_data
    if mt.mt_thread_count() < 2:
        pytest.skip("the machine has no second thread to compare against")
    handle = order.KERNELS["median"].plain
    assert handle.mt_driver is not None
    assert len(values) >= handle.mt_min_values
    assert_same(npg_numba.median(group_idx, values), aggregate(group_idx, values, func="median"))
