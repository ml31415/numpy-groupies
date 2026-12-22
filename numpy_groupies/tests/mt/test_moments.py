"""The parallel path of the moments: the skewness and the kurtosis."""

import numba as nb
import numpy as np
import pytest

from numpy_groupies.npg_numba import aggregate
from numpy_groupies.npg_numba.ops import averaging
from numpy_groupies.tests.mt.helpers import MOMENTS, N_GROUPS, N_VALUES, is_planned_parallel, run_both_ways
from numpy_groupies.validation import EXACT_FLOAT64_INTEGER_LIMIT, MOMENTS_NOT_FOR_COMPLEX

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt

# the chunk states (Welford) merge by Chan et al., other arithmetic than the
# accumulation: the tests compare with a tolerance


def _reference_moment(group_idx: np.ndarray, values: np.ndarray, func: str, n_groups: int) -> np.ndarray:
    """The moment of every group, computed the long way round.

    The central moments of the group are taken from the deviations of its
    values from their mean - the plain definition, without the recurrence
    that keeps the running mean.
    """
    wanted = 3 if func.endswith("skew") else 4
    out = np.full(n_groups, np.nan)
    for g in range(n_groups):
        block = values[group_idx == g]
        if func.startswith("nan"):
            block = block[~np.isnan(block)]
        n = len(block)
        if n < wanted:
            continue
        deviations = block - block.mean()
        m2 = (deviations**2).sum()
        if m2 == 0:
            # a group whose values are all the same has no spread - and no
            # skewness or kurtosis either, which pandas answers with a zero
            out[g] = 0.0
            continue
        if func.endswith("skew"):
            m3 = (deviations**3).sum()
            out[g] = n * np.sqrt(n - 1) / (n - 2) * m3 / m2**1.5
        else:
            m4 = (deviations**4).sum()
            out[g] = n * (n + 1) * (n - 1) * m4 / ((n - 2) * (n - 3) * m2**2) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return out


def test_moments_take_parallel_path(data):
    # the tests below compare the two paths with each other, and they would
    # compare the sequential path with itself if the cost model kept the
    # call single threaded - the state of the moments is the widest of the
    # package, and the model counts it
    _group_idx, values = data
    assert is_planned_parallel(N_GROUPS, 2, len(values), 5)


@pytest.mark.parametrize("func", MOMENTS)
def test_moments_give_result_of_sequential_one(func, data):
    group_idx, values = data
    parallel, sequential = run_both_ways(group_idx, values, func)
    np.testing.assert_allclose(parallel, sequential, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("func", MOMENTS)
def test_moments_of_every_group_are_moments_of_group(func, group_data):
    # the reference of the moments is the definition itself - the merge of
    # the states of the chunks has to give the moment of the group and not
    # the moment of a chunk of it
    group_idx, values = group_data
    parallel, _ = run_both_ways(group_idx, values, func)
    desired = _reference_moment(group_idx, values, func, N_GROUPS)
    np.testing.assert_allclose(parallel, desired, rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("skip_negative_idx", [False, True], ids=["every row", "half the rows skipped"])
@pytest.mark.parametrize("func", ["skew", "kurt"])
def test_moments_keep_result_of_integer_input(func, skip_negative_idx, rng):
    # the integer input is tracked by the extrema that feed the exactness
    # gate, and the extrema of the chunks have to be folded as well; the gate
    # counts the rows in a group, which the counts of the chunks fold to: the
    # values of the rows kept are as large as the gate lets them be, the
    # skipped rows would push them beyond it
    group_idx = rng.integers(0, N_GROUPS, N_VALUES)
    bound = 1000
    if skip_negative_idx:
        group_idx[::2] = -1
        bound = EXACT_FLOAT64_INTEGER_LIMIT // (N_VALUES // 2)
    values = rng.integers(-bound, bound, N_VALUES, endpoint=True)
    parallel, sequential = run_both_ways(group_idx, values, func, skip_negative_idx=skip_negative_idx)
    np.testing.assert_allclose(parallel, sequential, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_fold_of_moments_takes_over_extrema_of_empty_chunk():
    # A chunk that received no value at all has no extrema: its scratch is
    # never seeded, and it holds whatever the allocator left there.  The
    # fold of two such states has to take the extrema of the one that has
    # values, and it has to leave the ones of the other alone.

    def state(count: int, low: int, high: int) -> np.ndarray:
        return averaging.MomentState(
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.array([count], np.int64),
            np.array([low]),
            np.array([high]),
        )

    # the accumulator has no values: the extrema of the other chunk are
    # taken over as they are, the ones of the allocator left behind are not
    # compared with anything - the garbage is the way round here, so that a
    # comparison of the two would keep it
    acc = state(0, -999, 999)
    averaging._moment_combine(acc, state(5, 7, -7), 0.0, 0)
    assert acc.low[0] == 7
    assert acc.high[0] == -7
    assert acc.counts[0] == 5

    # the other chunk has no values: its extrema are left out of the fold
    acc = state(5, 7, -7)
    averaging._moment_combine(acc, state(0, 999, -999), 0.0, 0)
    assert acc.low[0] == 7
    assert acc.high[0] == -7
    assert acc.counts[0] == 5


@pytest.mark.parametrize("func", MOMENTS)
def test_moments_refuse_complex_input(func, rng):
    # the skewness and the kurtosis are not defined for the complex values,
    # and the complaint has to be the same one whichever path the call takes
    group_idx = rng.integers(0, 10, 1000)
    values = rng.random(1000) + 1j * rng.random(1000)
    for threads in (1, 2):
        nb.set_num_threads(threads)
        with pytest.raises(TypeError, match=MOMENTS_NOT_FOR_COMPLEX):
            aggregate(group_idx, values, func=func)
