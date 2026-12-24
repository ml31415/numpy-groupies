"""The parallel path of the moments: the skewness and the kurtosis."""

import numba as nb
import numpy as np
import pytest

from numpy_groupies.npg_numba import aggregate
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.ops import moments
from numpy_groupies.tests.mt.helpers import MOMENTS, N_GROUPS, N_VALUES, is_planned_parallel, run_both_ways
from numpy_groupies.validation import MOMENTS_NOT_FOR_COMPLEX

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


# the bytes of the state per group of the drivers of floats and of integers
_FLOAT64_LAYOUT = StateLayout(np.dtype(np.float64), np.dtype(np.float64), np.dtype(np.float64))
_INT64_LAYOUT = StateLayout(np.dtype(np.float64), np.dtype(np.float64), np.dtype(np.int64))
_STATE_BYTES = {
    "floats": moments.skew_k.plain.state_bytes_per_group_of(_FLOAT64_LAYOUT),
    "integers": moments.skew_k.plain.integer_drivers.state_bytes(_INT64_LAYOUT),
}


@pytest.mark.parametrize("state_bytes", list(_STATE_BYTES.values()), ids=list(_STATE_BYTES))
def test_moments_take_parallel_path(data, state_bytes):
    # the tests below compare the two paths with each other, and they would
    # compare the sequential path with itself if the cost model kept the
    # call single threaded - the state of the moments is the widest of the
    # package, and the model counts it
    _group_idx, values = data
    assert is_planned_parallel(N_GROUPS, 2, len(values), state_bytes=state_bytes)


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


_INT64 = np.iinfo(np.int64)
_UINT64 = np.iinfo(np.uint64)
# integers whose ``n * x - S`` int64 holds, the ones of every size of int64 and uint64, which it holds only within
# the bounds of their group, and integers of 32 bits
_INTEGER_VALUES = {
    "small int64": lambda rng: rng.integers(-1000, 1000, N_VALUES, endpoint=True),
    "int64 of every size": lambda rng: rng.integers(_INT64.min, _INT64.max, N_VALUES, endpoint=True),
    "uint64 of every size": lambda rng: rng.integers(0, _UINT64.max, N_VALUES, dtype=np.uint64, endpoint=True),
    "int32": lambda rng: rng.integers(-(2**31), 2**31, N_VALUES).astype(np.int32),
}


@pytest.mark.parametrize("values_of", list(_INTEGER_VALUES.values()), ids=list(_INTEGER_VALUES))
@pytest.mark.parametrize("skip_negative_idx", [False, True], ids=["every row", "half the rows skipped"])
@pytest.mark.parametrize("func", ["skew", "kurt"])
def test_moments_keep_result_of_integer_input(func, skip_negative_idx, values_of, rng):
    # the chunks of integer input sum their groups exactly and fold the sums,
    # and add up the powers of the exact deviations from the mean of the
    # whole group; a skipped row is in no sum
    group_idx = rng.integers(0, N_GROUPS, N_VALUES)
    if skip_negative_idx:
        group_idx[::2] = -1
    values = values_of(rng)
    parallel, sequential = run_both_ways(group_idx, values, func, skip_negative_idx=skip_negative_idx)
    np.testing.assert_allclose(parallel, sequential, rtol=1e-10, atol=0, equal_nan=True)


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
