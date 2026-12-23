"""What every parallel path keeps of the sequential one: the answer with one
thread, the answer whatever the number of the threads, the fill of a group
without a value, and the complaint about a fault of the indices.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba import aggregate
from numpy_groupies.tests.mt.helpers import (
    ARGUMENTS,
    CHUNKABLE,
    CUSTOM,
    GROUP_PARALLEL,
    MOMENTS,
    N_GROUPS,
    N_VALUES,
    ORDERED,
    run_both_ways,
    thread_counts,
)
from numpy_groupies.validation import NEGATIVE_INDICES, RESULT_BEYOND_MEMORY, TOO_LARGE_FOR_SIZE, OutOfRangeError

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt


def _assert_close(actual, desired, func):
    """The answers agree as close as the path of ``func`` keeps them: the
    chunked sums add up in another order, the merge of the moments is other
    arithmetic than the accumulation, every other path picks the very same
    values."""
    rtol, atol = (1e-9, 1e-9) if func in MOMENTS else (1e-12, 0) if func in CHUNKABLE else (0, 0)
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("func", CHUNKABLE + MOMENTS + ORDERED + ARGUMENTS)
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
    np.testing.assert_array_equal(one, sequential)
    _assert_close(many, sequential, func)


@pytest.mark.parametrize(
    ("func", "data_name"),
    [(func, "data") for func in CHUNKABLE] + [(func, "group_data") for func in GROUP_PARALLEL + CUSTOM],
)
def test_number_of_threads_does_not_change_result(func, data_name, request):
    # the chunks are twice as many as the threads, so the float sums add up in
    # another order with another number of them; every group of the path over
    # the groups belongs to exactly one range, whichever number they are cut into
    group_idx, values = request.getfixturevalue(data_name)
    results = []
    for threads in thread_counts():
        nb.set_num_threads(threads)
        results.append(aggregate(group_idx, values, func=func))
    for actual in results[1:]:
        _assert_close(actual, results[0], func)


@pytest.mark.parametrize("func", ["sum", "prod", "max", "min", "mean", *MOMENTS, *ORDERED, *ARGUMENTS])
def test_groups_without_value_keep_fill_value(func, rng):
    # only ten of the hundred groups receive a value: the fold of the states
    # keeps the others untouched, and the fill reaches them in both paths
    group_idx = rng.integers(0, 10, N_VALUES)
    values = rng.random(N_VALUES)
    # (an integer fill, which a position takes as the values do)
    for fill in (DEFAULT_FILL_VALUE, -7):
        parallel, sequential = run_both_ways(group_idx, values, func, size=N_GROUPS, fill_value=fill)
        _assert_close(parallel, sequential, func)
        if fill != DEFAULT_FILL_VALUE:
            assert (parallel[10:] == -7).all()


@pytest.mark.parametrize("func", ["sum", *ORDERED, *ARGUMENTS, *GROUP_PARALLEL, *CUSTOM])
def test_fault_of_indices_is_complained_about(func, data):
    # the parallel path cannot raise out of its region, so the complaint of the
    # sequential path is made before or after it, in the same words
    group_idx, values = data
    group_idx = group_idx.copy()
    group_idx[17] = -1
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(group_idx, values, func=func)
    group_idx[17] = N_GROUPS
    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=N_GROUPS))):
        aggregate(group_idx, values, func=func, size=N_GROUPS)
    # a negative label ahead of one beyond the size is refused as negative
    group_idx[16] = -1
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(group_idx, values, func=func, size=N_GROUPS)
    group_idx[16] = 0
    # a label whose answer no memory holds, refused by the count before the parallel region
    group_idx[17] = 2**50
    with pytest.raises(OutOfRangeError, match=re.escape(RESULT_BEYOND_MEMORY)):
        aggregate(group_idx, values, func=func)
