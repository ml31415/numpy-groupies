"""What the cost model of the threads decides for a call, asked the way the
tests need it: of a machine that is named, and not of the one they run on."""

from numpy_groupies.npg_numba import mt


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
