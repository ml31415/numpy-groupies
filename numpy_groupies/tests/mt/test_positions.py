"""The parallel path of the argmax and the argmin: the index of the best value of
every group.
"""

import numba as nb
import numpy as np
import pytest

from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba import aggregate
from numpy_groupies.tests.mt.helpers import N_GROUPS, assert_same, is_planned_parallel, run_both_ways
from numpy_groupies.validation import NEGATIVE_INDICES

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt

# ---------------------------------------------------------------------------
# the argmax and the argmin: the index of the best value of every group
#
# They cannot be reduced in chunks the way the sums are.  Their parallel
# path splits the data into chunks, lets every chunk look for the best value
# of every group, and folds the chunks in the order of their index - the
# chunk with the better value wins, and a tie is won by the chunk that comes
# first, the way the sequential kernel keeps the first of two equal values,
# so the result is the one of the sequential path bit for bit.

ARGUMENTS = ["argmax", "argmin", "nanargmax", "nanargmin"]


def _reference_arg(group_idx: np.ndarray, values: np.ndarray, func: str, n_groups: int) -> np.ndarray:
    """The index of the best value of every group, the long way round.

    The plain variants are poisoned by a nan: a group that has one keeps
    the fill value, and the nan variants leave the nans out.
    """
    out = np.full(n_groups, -1, dtype=np.int64)
    for g in range(n_groups):
        where = np.where(group_idx == g)[0]
        block = values[where]
        if func.startswith("nan"):
            keep = ~np.isnan(block)
            where = where[keep]
            block = block[keep]
        elif np.isnan(block).any():
            # a nan poisons its group
            continue
        if block.size == 0:
            continue
        best = block.max() if "max" in func else block.min()
        # the first of the values that are the best one
        out[g] = where[np.argmax(block == best)]
    return out


def test_arguments_take_parallel_path(data):
    # the tests below compare the two paths with each other, and they would
    # compare the sequential path with itself if the cost model kept the
    # call single threaded
    _group_idx, values = data
    assert is_planned_parallel(N_GROUPS, 2, len(values), 2)


@pytest.mark.parametrize("func", ARGUMENTS)
def test_arguments_give_result_of_sequential_one(func, data):
    group_idx, values = data
    parallel, sequential = run_both_ways(group_idx, values, func)
    assert_same(parallel, sequential, 0)


@pytest.mark.parametrize("func", ARGUMENTS)
def test_arguments_keep_first_of_two_equal_values(func, rng):
    # two equal values in a group: the first of them wins - and that is the
    # delicate part of the fold of the chunks, where a tie is won by the
    # chunk that comes first
    group_idx = rng.integers(0, N_GROUPS, 200_000)
    # a handful of values only, so that the groups hold many equal values
    values = np.round(rng.random(200_000) * 3)
    parallel, sequential = run_both_ways(group_idx, values, func)
    assert_same(parallel, sequential, 0)
    desired = _reference_arg(group_idx, values, func, N_GROUPS)
    assert_same(parallel, desired, 0)


@pytest.mark.parametrize("func", ARGUMENTS)
def test_argument_of_every_group_is_index_of_best_value(func, group_data):
    # the reference is the definition itself: the index of the best value of
    # the group, and the first of them if there are several
    group_idx, values = group_data
    parallel, _ = run_both_ways(group_idx, values, func)
    desired = _reference_arg(group_idx, values, func, N_GROUPS)
    assert_same(parallel, desired, 0)


@pytest.mark.parametrize("func", ARGUMENTS)
def test_one_thread_gives_sequential_result_of_arguments(func, data):
    group_idx, values = data
    nb.set_num_threads(1)
    one = aggregate(group_idx, values, func=func)
    nb.set_num_threads(2)
    many = aggregate(group_idx, values, func=func)
    nb.set_num_threads(1)
    sequential = aggregate(group_idx, values, func=func)
    # with one thread the sequential path runs, and it is the one that has
    # always run - bit for bit
    assert_same(one, sequential, 0)
    assert_same(many, sequential, 0)


@pytest.mark.parametrize("func", ARGUMENTS)
def test_arguments_keep_fill_value_of_empty_groups(func, rng):
    group_idx = rng.integers(0, 10, 200_000)
    values = rng.random(200_000)
    # (the fill of a position is an integer - a float is refused)
    for fill in (DEFAULT_FILL_VALUE, -7):
        parallel, sequential = run_both_ways(group_idx, values, func, size=100, fill_value=fill)
        assert_same(parallel, sequential, 0)
        if fill != DEFAULT_FILL_VALUE:
            assert (parallel[10:] == -7).all()


@pytest.mark.parametrize("func", ARGUMENTS)
def test_arguments_complain_about_fault_of_indices(func, data):
    # the parallel path cannot raise out of its region, so the complaint of
    # the sequential path has to be made after it
    group_idx, values = data
    group_idx = group_idx.copy()
    group_idx[17] = -1
    nb.set_num_threads(2)
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(group_idx, values, func=func)


@pytest.mark.parametrize("kind", ["M8[ns]", "m8[ns]"])
@pytest.mark.parametrize("func", ARGUMENTS)
def test_arguments_of_temporal_values_answer_as_floats(func, kind, group_data):
    # the NaT stands where the nan stood: it poisons the group of the plain
    # forms in every chunk and in the fold of the chunks, and the nan forms
    # leave it out - the answer is the one of the floats (#244)
    group_idx, floats = group_data
    ticks = np.where(np.isnan(floats), np.iinfo(np.int64).min, floats).astype(np.int64)
    temporal = ticks.view(kind)
    parallel, sequential = run_both_ways(group_idx, temporal, func)
    assert_same(parallel, sequential, 0)
    assert_same(parallel, _reference_arg(group_idx, floats, func, N_GROUPS), 0)
