"""What the tests of the parallel paths share: the functions of each path, the
size of the data, the comparison of two results.
"""

import numba as nb
import numpy as np

from numpy_groupies.npg_numba import aggregate, mt

# the operations that can be reduced in chunks - the others need the values
# of a group together (the order statistics) or one output per value (the
# cumulatives)
CHUNKABLE = [
    "sum",
    "prod",
    "len",
    "all",
    "any",
    "allnan",
    "anynan",
    "max",
    "min",
    "mean",
    "sumofsquares",
    "var",
    "std",
]

# the operations that parallelize over the groups and not over the values
GROUP_PARALLEL = [
    "median",
    "nanmedian",
    "quantile",
    "nanquantile",
    "sort",
    "nunique",
    "nannunique",
    "topk",
    "mode",
]

# the operations whose chunks fold in the order of their index: the first and
# the last value, and the position of the best one
ORDERED = ["first", "last", "nanfirst", "nanlast"]
ARGUMENTS = ["argmax", "argmin", "nanargmax", "nanargmin"]

# the moments, whose chunks merge their running central moments
MOMENTS = ["skew", "kurt", "nanskew", "nankurt"]

# callables of the caller, which take the path over the groups
CUSTOM = [
    lambda x: x.sum(),
    lambda x: float(np.sort(x)[len(x) // 2]),
    lambda x: x.max() - x.min(),
]

N_GROUPS = 100
N_VALUES = 200_000


def thread_counts() -> list[int]:
    """The numbers of the threads the tests try: one, two and the pool.

    Two threads are enough for every test here, and the pool of the machine
    is as many as numba was started with - a machine with two of them (a
    notebook, a container) runs the tests as well.
    """
    counts = [1, 2]
    pool = nb.config.NUMBA_NUM_THREADS
    if pool > 2:
        counts.append(pool)
    return counts


def assert_same(actual: np.ndarray, desired: np.ndarray, rtol: float = 0) -> None:
    """The two results have to be the same, nan cells included.

    ``assert_allclose`` and not ``assert_array_equal``: the fill value of the
    order statistics is a nan, and a nan compares unequal to itself - the
    comparison that is about two results of the same operation has to call
    them equal.  ``rtol`` of zero is the bit for bit comparison, the one the
    parallel path of these operations is held to.
    """
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=0, equal_nan=True)


def run_both_ways(group_idx: np.ndarray, values: np.ndarray, func: str, **kwargs: object) -> tuple:
    """The result of the operation with two threads and the one with one of
    them - the two paths side by side."""
    nb.set_num_threads(2)
    parallel = aggregate(group_idx, values, func=func, **kwargs)
    nb.set_num_threads(1)
    sequential = aggregate(group_idx, values, func=func, **kwargs)
    return parallel, sequential


def is_planned_parallel(
    n_groups: int,
    n_threads: int,
    n_values: int,
    state_size: int = 1,
    state_bytes: int = 8,
    cache_size: int = mt.DEFAULT_CACHE_SIZE,
) -> bool:
    """Whether the chunked path is planned with more than one thread, on a
    machine of ``n_threads`` cores and a cache of ``cache_size`` bytes.

    ``state_bytes`` is the bytes the state of the kernel holds per group - a
    caller that does not name them is taken for ``state_size`` arrays of
    eight bytes.
    """
    weight = max(state_bytes, state_size * 8)
    machine = mt.MachineLimits(cache_size, n_threads, 0)
    return bool(mt.mt_thread_plan(n_groups, n_threads, n_values, state_size, weight, machine) > 1)
