"""The path over the groups: the operations that cut the groups into ranges.

The parallel path of the order statistics does not agree with the sequential
one to the last bits, it gives the very same bytes.  And no shape of the
groups hides a group that no range worked on - which is where a range that is
one group too short, or one too long, would show.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba import aggregate
from numpy_groupies.tests.mt.helpers import (
    GROUP_PARALLEL,
    N_GROUPS,
    N_VALUES,
    assert_same,
    run_both_ways,
    thread_counts,
)
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt

# Every group belongs to exactly one range and is worked on by one thread,
# with the same code the sequential kernel runs - so there is no second order
# in which anything could add up, and the comparisons below are held to the
# very same bytes.


@pytest.mark.parametrize("func", GROUP_PARALLEL)
def test_group_path_gives_result_of_sequential_one(func, group_data):
    group_idx, values = group_data
    parallel, sequential = run_both_ways(group_idx, values, func)
    # not "to the last bits": every group is worked on by the one thread that
    # was given its range, with the same code the sequential kernel runs, so
    # there is no second order in which anything could add up
    assert_same(parallel, sequential, 0)


@pytest.mark.parametrize("func", GROUP_PARALLEL)
def test_number_of_threads_does_not_change_group_result(func, group_data):
    group_idx, values = group_data
    results = []
    # the pool of numba takes the number of the threads it was started with,
    # and no more
    for threads in thread_counts():
        nb.set_num_threads(threads)
        results.append(aggregate(group_idx, values, func=func))
    # the ranges are the units of work and nothing else: every group belongs to
    # exactly one of them whichever number they are cut into, so the result
    # does not depend on the number at all
    for actual in results[1:]:
        assert_same(actual, results[0], 0)


@pytest.mark.parametrize("func", GROUP_PARALLEL)
def test_groups_of_wildly_different_size_give_same_result(func, group_skewed):
    group_idx, values = group_skewed
    # the biggest group of this input holds a fifth of all the values: a range
    # that ends in the middle of it, or a range that is given nothing but
    # empty groups, would show here and only here
    assert np.bincount(group_idx).max() > N_VALUES // 10
    parallel, sequential = run_both_ways(group_idx, values, func)
    assert_same(parallel, sequential, 0)


@pytest.mark.parametrize("func", GROUP_PARALLEL)
def test_untouched_groups_of_group_path_keep_fill_value(func, group_data):
    # the groups beyond the last index of the input and the ones the input
    # leaves empty: the ranges are cut after the counts, so a range can easily
    # hold nothing but groups that are empty
    group_idx, values = group_data
    # the sort writes one value per value and not one per group, so it has no
    # cell a fill value could stand in; the topk writes k values per group, so
    # its answer is a matrix with a row per group
    per_group = func != "sort"
    columns = 5 if func == "topk" else 0
    # (an integer fill, which a count takes as the values do)
    for fill in (DEFAULT_FILL_VALUE, -7):
        parallel, sequential = run_both_ways(group_idx, values, func, size=500, fill_value=fill)
        assert_same(parallel, sequential, 0)
        if per_group:
            assert parallel.shape == ((500, columns) if columns else (500,))
        else:
            assert parallel.shape == values.shape
        if fill != DEFAULT_FILL_VALUE and per_group:
            # the fill value has to reach the groups of both paths alike
            assert (parallel[N_GROUPS:] == -7).all()


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("func", ["quantile", "nanquantile"])
def test_quantile_of_every_q(func, q, group_data):
    group_idx, values = group_data
    parallel, sequential = run_both_ways(group_idx, values, func, q=q)
    assert_same(parallel, sequential, 0)


def test_median_is_quantile_of_half(group_data):
    # two kernels that are built separately and have to agree, one with the
    # middle index and one with the quantile of it
    group_idx, values = group_data
    nb.set_num_threads(2)
    assert_same(aggregate(group_idx, values, func="median"), aggregate(group_idx, values, func="quantile", q=0.5))


@pytest.mark.parametrize("func", ["median", "nanmedian", "quantile", "nanquantile"])
def test_result_of_every_group_is_result_of_group(func, group_clean):
    # every group, and with them the blocks of one and of two values that the
    # ranges run into at their edges: the two values of a group on either side
    # of a boundary of the ranges is the case a range that is one too short
    # cannot survive
    group_idx, values = group_clean
    nb.set_num_threads(2)
    kwargs = {"q": 0.5} if func.endswith("quantile") else {}
    actual = aggregate(group_idx, values, func=func, **kwargs)
    desired = np.array([np.quantile(values[group_idx == g], 0.5) for g in range(N_GROUPS)])
    assert_same(actual, desired, 1e-12)


@pytest.mark.parametrize("func", ["nunique", "nannunique"])
def test_distinct_values_are_counted_once(func, group_data):
    group_idx, values = group_data
    parallel, sequential = run_both_ways(group_idx, values, func)
    assert_same(parallel, sequential, 0)
    keep = ~np.isnan(values) if func.startswith("nan") else np.ones(values.shape, bool)
    desired = np.array([len(np.unique(values[(group_idx == g) & keep])) for g in range(N_GROUPS)])
    assert_same(parallel, desired, 0)


@pytest.mark.parametrize("reverse", [False, True])
def test_sort_is_sorted_within_every_group(reverse, group_clean):
    group_idx, values = group_clean
    parallel, sequential = run_both_ways(group_idx, values, "sort", reverse=reverse)
    assert_same(parallel, sequential, 0)
    for g in (0, 37, 99):
        ordered = np.diff(parallel[group_idx == g])
        # the default is the ascending order, reverse is the descending one
        assert ((ordered <= 0) if reverse else (ordered >= 0)).all()


def test_sort_keeps_values_of_group(group_clean):
    # the same values in every group, only put in order - the ranges of the
    # threads may not move a value across the border of a group
    group_idx, values = group_clean
    nb.set_num_threads(2)
    actual = aggregate(group_idx, values, func="sort")
    for g in (0, 37, 99):
        assert_same(np.sort(actual[group_idx == g]), np.sort(values[group_idx == g]))


@pytest.mark.parametrize("func", GROUP_PARALLEL)
def test_group_path_complains_about_fault_of_indices(func, group_data):
    # the ranges cannot raise out of their region, so the complaint of the
    # sequential path has to be made before a single one of them is cut
    group_idx, values = group_data
    # the labels of the fixture are write protected - the test writes into a
    # copy of them
    group_idx = group_idx.copy()
    group_idx[17] = -1
    nb.set_num_threads(2)
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(group_idx, values, func=func)
    group_idx[17] = N_GROUPS
    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=N_GROUPS))):
        aggregate(group_idx, values, func=func, size=N_GROUPS)
