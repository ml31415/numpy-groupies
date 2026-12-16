"""The parallel path of the first and the last: the values that depend on the
order of the input.
"""

import numpy as np
import pytest

from numpy_groupies.tests.mt.helpers import N_GROUPS, ORDERED, assert_same, is_planned_parallel, run_both_ways

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt

# ---------------------------------------------------------------------------
# the first and the last: the values that depend on the order of the input
#
# They cannot be reduced in chunks the way the sums are.  Their parallel
# path splits the data into chunks, lets every chunk look for the value of
# its own and folds the chunks in the order of their index - the first chunk
# that has a value for a group wins for the first, the last one for the
# last, so the result is the one of the sequential path bit for bit.


def test_ordered_values_take_parallel_path(data):
    # the tests below compare the two paths with each other, and they would
    # compare the sequential path with itself if the cost model kept the
    # call single threaded
    _group_idx, values = data
    assert is_planned_parallel(N_GROUPS, 2, len(values), 1)


@pytest.mark.parametrize("func", ORDERED)
def test_ordered_values_give_result_of_sequential_one(func, data):
    group_idx, values = data
    parallel, sequential = run_both_ways(group_idx, values, func)
    # not "to the last bits": every value of a group is looked for by the
    # one chunk that has it, and the fold picks the chunk that comes first
    # (or last) in the input - the very same value the sequential path
    # finds
    assert_same(parallel, sequential, 0)


@pytest.mark.parametrize("func", ORDERED)
def test_ordered_value_of_every_group_is_value_of_group(func, data):
    # the reference is the definition itself: the first (or the last) value
    # of the group in the order of the input
    group_idx, values = data
    parallel, _ = run_both_ways(group_idx, values, func)
    desired = []
    for g in range(N_GROUPS):
        block = values[group_idx == g]
        if func.startswith("nan"):
            # the nan variants look for the first (the last) value that is
            # not a nan
            block = block[~np.isnan(block)]
        if block.size == 0:
            desired.append(np.nan)
        elif func.endswith("first"):
            desired.append(block[0])
        else:
            desired.append(block[-1])
    assert_same(parallel, np.array(desired), 0)


@pytest.mark.parametrize("func", ORDERED)
def test_ordered_values_with_nans_give_result_of_sequential_one(func, group_data):
    # the nan variants leave the NaNs out, the plain ones do not - and both
    # have to say on the parallel path what the sequential one says
    group_idx, values = group_data
    parallel, sequential = run_both_ways(group_idx, values, func)
    assert_same(parallel, sequential, 0)
