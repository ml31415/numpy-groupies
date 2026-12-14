"""Calibration benchmark of the multithreaded kernels.

This module is a tool of its own, not a participant of the benchmark suite:
it measures the parallel paths of the kernels against the sequential ones
and holds the measurements against the cost models of the package that
decide between them.

Run it on every machine whose numbers should go into the models:

    python -m numpy_groupies.benchmarks.mt

It measures over a grid of data sizes, group counts and thread counts and
prints what the machine did next to what the package expected of it, the
crossovers, and the decisions of the package the measurements disagree
with.  No file is written - the output is the result.

What is measured:

  the chunked path   the reductions (the sum, the count, the minimum, the
                     mean and the std): the values are split into chunks,
                     every thread reduces a chunk into a state of its own,
                     and the states are folded.  Every case is called
                     sequentially, with every thread count forced, and the
                     way the package calls it by itself.

  the group path     the median, the sort, the topk, the mode and the number
                     of the distinct values: the sequential kernel of the
                     package against its parallel one, which cuts the groups
                     into ranges and lets the threads work on the ranges.

  the gather         the gather of ``unpack_into`` against its parallel twin.

  the overhead       the fixed cost of entering a parallel region - warm
                     (the threads of the pool spinning) and cold (the pool
                     asleep, which is what a program that calls a kernel once
                     and waits pays).

  the scaling        how the parallel path scales with the number of the
                     threads, one process per thread count (--scaling).  The
                     threads of the pool spin after a region and disturb the
                     measurement of the next one in the same process.

The threads of the pool spin for a moment after a region and sleep
afterwards - about ten milliseconds - and waking them up costs many times
what the region itself costs.  A workload that is called in a loop finds the
threads awake, a program that calls a kernel once finds them asleep.  The
models of the package describe the warm call; the cold one is measured
beside it and reported with the crossovers.

The chunked path has no model of this tool: the one that is checked is the
one of the package, ``npg_numba.mt.estimate_thread_ratio``, with the cache
and the cores of the machine at hand.  It says what a call with T threads
takes as a multiple of the sequential one, and ``mt_thread_plan`` picks the
fewest threads that come close to the best of it.  The report holds the two
against the measurements:

  the regimes    the measured ratio beside the one of the model, by thread
                 count and by the regime the constants of the model stand
                 for - the values in the caches or beyond them (the share of
                 a thread, the bandwidth of the memory), the states of the
                 threads small, in the cache or beyond it (the traffic of
                 the states).  A regime the model is off in names the
                 constant to look at.

  the plan       what the package took by itself against the sequential
                 path and against the best of the forced thread counts, with
                 the size of the output given and without it.

The constants of the package are set by hand, on the cautious side of what
several machines measured (see the comments of ``npg_numba.mt``): the tool
shows where a machine disagrees with them, it does not fit them anew.

The model of the group path is of another shape: the values of a group have
to be together where they are worked on, so the groups are cut into ranges
and the threads work on the ranges - nothing is folded afterwards, and the
result is the one of the sequential kernel bit for bit.

    kernel_seq(n, g)     = n * NS_PER_VALUE + g * NS_PER_GROUP
    kernel_mt(n, g, T)   = kernel_seq(n, g) * (SHARE + (1 - SHARE) / PARTS(T))
                           + OVERHEAD(T) + FIXED
    PARTS(T)             = 1 + (T - 1) * PER_THREAD

``NS_PER_VALUE`` is what one value of the operation costs, ``SHARE`` the part
of it that stays single threaded (at most the counting sort that places the
values before the groups can be worked on) and ``PER_THREAD`` what a thread
beyond the first brings.  The tool fits these to its measurements and prints
them beside the ones the package carries.

The script needs numpy, numba and numpy_groupies.  It checks that the
parallel result equals the sequential one before it reports a timing - a
wrong result is worse than no result.

The machine has to be idle, and a team of all its hardware threads is held
up by whatever else runs: the report says how far the fastest call and the
median of the calls are apart.

Typical runtime: a few minutes with the default grid.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import statistics
import subprocess
import sys
import time

import numba as nb
import numpy as np

from numpy_groupies import npg_numba
from numpy_groupies.benchmarks import _release_numba_resources, read_cpu_model
from numpy_groupies.functions import func_extras
from numpy_groupies.npg_numba import mt as package_mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.mt import logical_core_count, physical_core_count
from numpy_groupies.npg_numba.ops import averaging, distinct, order, reductions, sorting

BYTES_PER_ELEMENT = 16.0  # a float64 value and an int64 index

# the thresholds of the decision, as the package carries them
MT_MIN_VALUES = 100_000
MT_MAX_RATIO = 0.8

# the chunked reductions that are measured.  The cheap ones decide - their
# state weighs most against the pass over the values - and the mean and the
# std carry the larger states
CHUNKED_OPS = ("sum", "len", "min", "mean", "std")

# the thread counts that are measured up to the physical cores of the machine
THREAD_LADDER = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)

# a case of the chunked path needs so many values per group: below that the
# states of the threads are as large as the values, which no call is spread for
MIN_VALUES_PER_GROUP = 5

# the regimes the measurements of the chunked path are reported in.  Values
# count as cached up to twice the last-level cache - the caches of a machine
# are more than that one - and states up to half of it, as the model of the
# package takes them; states below a fiftieth of the values are small
CACHED_DATA = 2.0
STATE_CACHE_SHARE = 0.5
SMALL_STATE_SHARE = 0.02

# the rounds of a case of the chunked path: enough that one disturbance of
# the machine does not decide it, and no more than a fast case needs
MIN_ROUNDS = 5
MAX_ROUNDS = 200

# what the plan of the package may lose against the sequential path before a
# case counts as one it is slower in, and how far the model may be above a
# measurement before it is called the cautious one
PLAN_TOLERANCE = 0.05
MODEL_TOLERANCE = 0.2

# the number of cases a list of the report names
PLAN_LISTED = 5

# the pause that lets the threads of the pool go to sleep - it has to be
# longer than the time they spin after a region (about ten milliseconds on
# the machine of the fit)
COLD_PAUSE_S = 0.02

# the number of the calls of a cold measurement - enough that one disturbance
# of the machine does not decide it: the fastest of them is the one that was
# left alone, and one disturbance among four is not the fastest one
COLD_REPEAT = 4

# the operations that parallelize over the groups
#
# the quantile is the median with another index, and the model carries the
# two as one (one ns-per-value constant of the package) - the measurements of
# the two came out the same, so only the median is fitted and reported
GROUP_OPS = ("median", "sort", "nunique", "topk", "mode")

# the cost of a value of the group operations, as the package carries it -
# the tool measures its own and compares the two
_PACKAGE_NS_PER_VALUE: dict[str, float] = {}


def _package_ns_per_value() -> dict[str, float]:
    """The cost of a value of the group operations, as the package carries it."""
    global _PACKAGE_NS_PER_VALUE
    if _PACKAGE_NS_PER_VALUE:
        return _PACKAGE_NS_PER_VALUE
    _PACKAGE_NS_PER_VALUE = {
        "median": order.NS_PER_VALUE_SELECT,
        "quantile": order.NS_PER_VALUE_SELECT,
        "sort": sorting.NS_PER_VALUE_SORT,
        "nunique": distinct.NS_PER_VALUE_NUNIQUE,
        "topk": sorting.NS_PER_VALUE_TOPK,
        "mode": distinct.NS_PER_VALUE_MODE,
    }
    return _PACKAGE_NS_PER_VALUE


# ---------------------------------------------------------------------------
# the region


@njit_stable(parallel=True)
def empty_parallel(group_idx):
    """An empty parallel loop - it measures the fixed cost of the parallel path."""
    total = 0.0
    for i in nb.prange(group_idx.size):
        total += i
    return total


# ---------------------------------------------------------------------------
# the machine


def _l3_bytes() -> int:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10, check=False).stdout
        for line in out.splitlines():
            if "L3 cache" in line:
                parts = line.split(":", 1)[1].strip().split()
                number, unit = parts[0], parts[1]
                factor = {"KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[unit]
                return int(number) * factor
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, IndexError):
        pass
    return 0


def _cgroup_quota() -> str:
    """The cpu quota of the container, if the process runs in one.

    A container whose quota is below the cores it sees answers the scaling
    question with numbers that no model can use - the quota has to be in the
    report for the numbers to be readable at all.
    """
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open(path) as handle:
                return handle.read().strip()
        except OSError:
            continue
    return "-"


def machine_info() -> dict:
    return {
        "cpu_model": read_cpu_model(),
        "physical_cores": physical_core_count(),
        "hardware_threads": logical_core_count(),
        "cgroup_quota": _cgroup_quota(),
        "l3_bytes": _l3_bytes(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": nb.__version__,
        "numba_threads": nb.get_num_threads(),
        "numba_threading_layer": nb.threading_layer(),
    }


# ---------------------------------------------------------------------------
# the measurement


def measure(fn, repeat: int) -> tuple[float, float]:
    """The fastest and the median of the calls, in microseconds.

    The calls follow each other, so the threads of the pool are awake: this
    is the state of a workload that is called in a loop.

    The two numbers are the quality of the measurement: on a machine that is
    shared the fastest call is the one that was left alone, and the median
    is what the calls cost when the machine has something else to do.  A
    spread between them is the load of the machine, and a spread of a factor
    of two and more makes the numbers below worthless.
    """
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    times.sort()
    return times[0] * 1e6, times[len(times) // 2] * 1e6


def measure_pair(seq_fn, mt_fn, repeat: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """The times of two calls that are measured one after the other.

    The two calls are measured in the same round, one after the other: a
    hitch of the machine then hits both of them and not only one of them,
    and the fastest round is the one that counts.
    """
    seq_times = []
    mt_times = []
    for _ in range(repeat):
        start = time.perf_counter()
        seq_fn()
        seq_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        mt_fn()
        mt_times.append(time.perf_counter() - start)
    seq_times.sort()
    mt_times.sort()
    middle = len(seq_times) // 2
    return (seq_times[0] * 1e6, seq_times[middle] * 1e6), (mt_times[0] * 1e6, mt_times[middle] * 1e6)


def measure_cold(fn, repeat: int, pause: float = COLD_PAUSE_S) -> tuple[float, float]:
    """The times of a call whose threads of the pool are asleep.

    Every call is preceded by a pause, so that the threads have gone to sleep
    - the case of a program that calls the kernel once and waits.  The pause
    has to be longer than the time the threads spin after a region.

    The *fastest* of the calls and not the median one: a call that follows a
    pause is the noisy one - what the machine did in the pause (the cache of
    the data, the pages of the kernel, the load of the other processes) is
    out of the caller's hands, and on a shared machine a call can be delayed
    by milliseconds.  The fastest of them is the one that was left alone,
    and it is the one the decision is about: a parallel path that does not
    pay in the calmest of the cold calls does not pay at all.

    The number of calls has to be big enough that one disturbance does not
    decide the measurement - a disturbance of ten milliseconds is nothing
    beside a call of half a millisecond, and it is gone after one call.
    """
    times = []
    for _ in range(repeat):
        time.sleep(pause)
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    times.sort()
    middle = len(times) // 2
    return times[0] * 1e6, times[middle] * 1e6


def repeat_for(n_values: int) -> int:
    """Enough calls per measurement to get out of the noise, but not too many."""
    return int(min(100, max(3, 2e6 / max(n_values, 1))))


def _group_handles():
    """The handles of the operations that parallelize over the groups."""
    kernels = {**order.KERNELS, **sorting.KERNELS, **distinct.KERNELS}
    handles = {}
    for name in GROUP_OPS:
        kernel = kernels.get(name)
        if kernel is not None:
            handles[name] = kernel.plain
    return handles


def _group_callers(handle, group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, n_threads):
    """The sequential and the parallel call of one group kernel, both asking
    for ``n_groups_requested`` groups as the ``size`` of a call does.

    The two take the argument of their variant: the quantile its ``q``, the
    sort its ``reverse`` flag, the topk its ``k`` and its ``largest``, the
    others nothing.
    """
    # the arguments of the operation at their defaults, as the table of the
    # package names them: one by one for the sequential driver, in its one
    # slot for the parallel one - with the limits of the machine and the bytes
    # of the state behind it, as ``kernel.call`` hands them
    extra = tuple(default for _name, _annotation, default in func_extras(handle.name))
    packed = 0 if not extra else extra[0] if len(extra) == 1 else extra
    machine = package_mt.machine_limits()
    state_bytes = handle.state_bytes_per_group_of(StateLayout(out_dtype, aux_dtype, a.dtype))
    seq = lambda: handle.driver(group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, False, *extra)
    par = lambda: handle.mt_driver(
        n_threads,
        group_idx,
        a,
        n_groups_requested,
        out_dtype,
        aux_dtype,
        fill_value,
        False,
        packed,
        machine,
        state_bytes,
    )
    return seq, par


def state_bytes_of(op: str) -> int:
    """The bytes the state of a chunked operation holds per group, for
    float64 values - what the cost model of the package is handed."""
    handle = _chunked_handles()[op]
    measure_state = handle.state_bytes_per_group_of
    float64 = np.dtype(np.float64)
    return int(measure_state(StateLayout(float64, float64, float64))) if measure_state is not None else 8


def _chunked_handles() -> dict:
    """The handles of the operations whose values are reduced in chunks."""
    kernels = {**reductions.KERNELS, **averaging.KERNELS}
    return {name: kernels[name].plain for name in CHUNKED_OPS if name in kernels}


def default_thread_counts(pool: int, cores: int) -> list[int]:
    """The thread counts of a run: one, the counts up to the physical cores,
    and the pool.

    The plan of the package picks among the counts up to the cores, so those
    are the ones its model has to be right about - every one of them on a
    small machine, a ladder of them on a large one.  The pool is the count
    beyond the cores, where a hardware thread shares its core.
    """
    cores = max(1, min(cores, pool))
    counts = {1, cores, pool}
    counts.update(t for t in THREAD_LADDER if t <= cores)
    return sorted(counts)


def regime_of(n_values: int, n_groups: int, n_threads: int, state_bytes: int, cache_size: int) -> str:
    """The regime of a measurement, in the terms the model of the package is
    built on: whether the values come out of the caches, and what the states
    of the threads weigh beside them.
    """
    data_bytes = n_values * BYTES_PER_ELEMENT
    states_bytes = n_threads * n_groups * state_bytes
    values = "in the cache" if data_bytes <= CACHED_DATA * cache_size else "beyond the cache"
    if states_bytes <= SMALL_STATE_SHARE * data_bytes:
        states = "small"
    elif states_bytes <= STATE_CACHE_SHARE * cache_size:
        states = "in the cache"
    else:
        states = "beyond the cache"
    return f"the values {values}, the states {states}"


def time_call(call) -> float:
    """The seconds of one call that finds the threads of the pool awake: the
    call before it woke them."""
    call()
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def measure_turns(turns: dict, budget: float) -> dict:
    """The fastest and the median call of every turn, in microseconds.

    A turn is a callable that answers the seconds of one call.  The turns
    take turns, round after round: a hitch of the machine then hits one
    round of all of them and not all the rounds of one, and the fastest
    round is the one that counts.  ``budget`` is the seconds a turn may take
    in all, measured by the first one.
    """
    first = next(iter(turns.values()))()
    rounds = int(max(MIN_ROUNDS, min(MAX_ROUNDS, budget / max(first, 1e-5))))
    times: dict = {key: [] for key in turns}
    for _ in range(rounds):
        for key, turn in turns.items():
            times[key].append(turn())
    return {key: (min(values) * 1e6, statistics.median(values) * 1e6) for key, values in times.items()}


def _forced_turn(call, n_threads: int, pool: int):
    """The turn of a call with exactly so many threads - one is the
    sequential path, more are forced upon the plan of the package."""

    def turn() -> float:
        if n_threads < 2:
            nb.set_num_threads(1)
            try:
                return time_call(call)
            finally:
                nb.set_num_threads(pool)
        with package_mt.forced_threads(n_threads):
            return time_call(call)

    return turn


def _cold_us(call, n_threads: int, pool: int) -> float:
    """The fastest cold call with so many threads forced - zero leaves the
    count to the package."""
    if n_threads == 1:
        nb.set_num_threads(1)
        try:
            return measure_cold(call, COLD_REPEAT)[0]
        finally:
            nb.set_num_threads(pool)
    if n_threads >= 2:
        with package_mt.forced_threads(n_threads):
            return measure_cold(call, COLD_REPEAT)[0]
    return measure_cold(call, COLD_REPEAT)[0]


# ---------------------------------------------------------------------------
# the grids


def run_chunked_grid(sizes, group_counts, thread_counts, ops, budget: float, cold: bool) -> tuple[list, list]:
    """The measurements of the chunked path: the reductions of the package.

    Every case - an operation, a number of values, a number of groups - is
    called sequentially and with every thread count forced, in turns, and
    then the way the package calls it by itself: with the size of the output
    given, where the threads are planned before the call, and without it,
    where the driver plans them after its scan of the indices.

    The first list holds a row per case and forced thread count, the second
    a row per case with what the package took by itself.
    """
    rng = np.random.default_rng(100)
    rows: list = []
    plan_rows: list = []
    pool = nb.get_num_threads()
    counts = [t for t in thread_counts if 2 <= t <= pool]
    cases = [(n, g) for n in sizes for g in group_counts if g * MIN_VALUES_PER_GROUP <= n]
    print(
        f"--- the chunked path, {len(ops)} operations: {len(ops) * len(cases)} cases, "
        f"{len(counts) + 1} thread counts each ---",
        flush=True,
    )
    print("warming up the kernels ...", flush=True)
    warm = rng.integers(0, 10, 1000)
    warm_a = rng.random(1000)
    for op in ops:
        npg_numba.aggregate(warm, warm_a, func=op, size=10)
        with package_mt.forced_threads(2):
            npg_numba.aggregate(np.resize(warm, MT_MIN_VALUES), np.resize(warm_a, MT_MIN_VALUES), func=op, size=10)
    print("         compiled, measuring", flush=True)

    for n_values, n_groups in cases:
        group_idx = rng.integers(0, n_groups, n_values)
        a = rng.random(n_values)
        for op in ops:
            state_bytes = state_bytes_of(op)

            def call(group_idx=group_idx, a=a, op=op, n_groups=n_groups):
                return npg_numba.aggregate(group_idx, a, func=op, size=n_groups)

            def call_unsized(group_idx=group_idx, a=a, op=op):
                return npg_numba.aggregate(group_idx, a, func=op)

            # the result of the parallel path must be the one of the
            # sequential one - the order of the additions differs, so the
            # comparison is a close one, not an exact one
            if counts:
                nb.set_num_threads(1)
                want = call()
                nb.set_num_threads(pool)
                with package_mt.forced_threads(counts[-1]):
                    got = call()
                if not np.allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True):
                    raise SystemExit(
                        f"the parallel {op} differs from the sequential one at "
                        f"n_values={n_values}, n_groups={n_groups}, n_threads={counts[-1]}"
                    )

            turns = {t: _forced_turn(call, t, pool) for t in [1, *counts]}
            turns["own"] = lambda call=call: time_call(call)
            turns["unsized"] = lambda call_unsized=call_unsized: time_call(call_unsized)
            times = measure_turns(turns, budget)
            seq_us, seq_median = times[1]
            for n_threads in counts:
                mt_us, mt_median = times[n_threads]
                rows.append(
                    {
                        "path": "chunked",
                        "op": op,
                        "n_values": n_values,
                        "n_groups": n_groups,
                        "n_threads": n_threads,
                        "state_bytes": state_bytes,
                        "seq_us": seq_us,
                        "mt_us": mt_us,
                        "seq_median_us": seq_median,
                        "mt_median_us": mt_median,
                    }
                )
            best_threads = min([1, *counts], key=lambda t: times[t][0])
            picked = int(
                package_mt.mt_thread_plan(
                    n_groups, package_mt.mt_thread_count(), n_values, 1, state_bytes, package_mt.machine_limits()
                )
            )
            plan_row = {
                "path": "plan",
                "op": op,
                "n_values": n_values,
                "n_groups": n_groups,
                "picked": picked,
                "best_threads": best_threads,
                "seq_us": seq_us,
                "best_us": times[best_threads][0],
                "own_us": times["own"][0],
                "unsized_us": times["unsized"][0],
                "seq_median_us": seq_median,
                "mt_median_us": times["own"][1],
            }
            if cold:
                # the same calls with the threads of the pool asleep: the
                # state of a program that calls the kernel once
                plan_row["seq_cold_us"] = _cold_us(call, 1, pool)
                plan_row["own_cold_us"] = _cold_us(call, 0, pool)
            plan_rows.append(plan_row)
            cells = "  ".join(f"T{t}={times[t][0] / seq_us:.2f}" for t in counts)
            print(
                f"    {op:<6} values={n_values:>10} groups={n_groups:>8}  seq={seq_us:10.1f} us  {cells}"
                f"  the package: T{picked}={times['own'][0] / seq_us:.2f}",
                flush=True,
            )
    return rows, plan_rows


def run_group_grid(sizes, group_counts, thread_counts, rounds: int, cold: bool):
    """The measurements of the group path: the order statistics."""
    handles = _group_handles()
    rng = np.random.default_rng(100)
    rows = []
    pool = nb.get_num_threads()
    out_dtype = np.dtype(np.float64)
    aux_dtype = np.dtype(np.float64)

    points = len(sizes) * len(group_counts) * sum(1 for t in thread_counts if t <= pool)
    print(f"--- the group path, {len(handles)} operations: {len(handles) * points} points ---", flush=True)
    print(f"warming up the group kernels ({len(handles)} operations, sequential and parallel each) ...", flush=True)
    warm = rng.integers(0, 10, 1000)
    warm_a = rng.random(1000)
    for name, handle in handles.items():
        seq, par = _group_callers(handle, warm, warm_a, 10, out_dtype, aux_dtype, np.nan, 2)
        seq()
        par()
    print("         compiled, measuring", flush=True)

    for name, handle in handles.items():
        for n_values in sizes:
            repeat = repeat_for(n_values)
            for n_groups in group_counts:
                group_idx = rng.integers(0, n_groups, n_values)
                a = rng.random(n_values)
                for n_threads in thread_counts:
                    if n_threads > pool:
                        continue
                    seq, par = _group_callers(handle, group_idx, a, n_groups, out_dtype, aux_dtype, np.nan, n_threads)
                    # the parallel path gives the result of the sequential one
                    # bit for bit - every group is worked on by one thread
                    want = seq()
                    got = par()
                    if not np.array_equal(want, got, equal_nan=True):
                        raise SystemExit(
                            f"the parallel {name} differs from the sequential one at "
                            f"n_values={n_values}, n_groups={n_groups}, n_threads={n_threads}"
                        )

                    nb.set_num_threads(n_threads)
                    seq_us = mt_us = float("inf")
                    seq_median = mt_median = 0.0
                    for _ in range(rounds):
                        (seq_us, seq_median), (mt_us, mt_median) = measure_pair(seq, par, repeat)
                    nb.set_num_threads(pool)

                    row = {
                        "path": "group",
                        "op": name,
                        "n_values": n_values,
                        "n_groups": n_groups,
                        "n_threads": n_threads,
                        "seq_us": seq_us,
                        "mt_us": mt_us,
                        "seq_median_us": seq_median,
                        "mt_median_us": mt_median,
                    }
                    if cold:
                        row["seq_cold_us"], _ = measure_cold(seq, COLD_REPEAT)
                        row["mt_cold_us"], _ = measure_cold(par, COLD_REPEAT)
                    rows.append(row)
                    print(
                        f"    {name:<8} groups={n_groups:>8} threads={n_threads:>3}  "
                        f"seq={seq_us:10.1f} us  mt={mt_us:10.1f} us  ratio={mt_us / seq_us:.2f}",
                        flush=True,
                    )
    return rows


def run_gather_grid(sizes, thread_counts, rounds: int, cold: bool):
    """The measurements of the gather: one value per value."""
    rng = np.random.default_rng(100)
    rows = []
    pool = nb.get_num_threads()

    points = len(sizes) * sum(1 for t in thread_counts if t <= pool)
    print(f"--- the gather: {points} points ---", flush=True)
    print("warming up the gather ...", flush=True)
    warm = rng.integers(0, 10, 1000)
    npg_numba.gather._gather_1d(rng.random(10), warm, np.empty(1000))
    npg_numba.gather._gather_1d_mt(rng.random(10), warm, np.empty(1000), 2)
    print("         compiled, measuring", flush=True)

    for n_values in sizes:
        repeat = repeat_for(n_values)
        group_idx = rng.integers(0, 100, n_values)
        ret = rng.random(100)
        out = np.empty(n_values)

        def seq_call(group_idx=group_idx, ret=ret, out=out):
            return npg_numba.gather._gather_1d(ret, group_idx, out)

        for n_threads in thread_counts:
            if n_threads > pool:
                continue

            def mt_call(group_idx=group_idx, ret=ret, out=out, n_threads=n_threads):
                return npg_numba.gather._gather_1d_mt(ret, group_idx, out, n_threads)

            want = seq_call()
            got = mt_call()
            if not np.array_equal(want, got):
                raise SystemExit(f"the parallel gather differs from the sequential one at {n_values} values")

            nb.set_num_threads(n_threads)
            seq_us = mt_us = float("inf")
            seq_median = mt_median = 0.0
            for _ in range(rounds):
                (seq_us, seq_median), (mt_us, mt_median) = measure_pair(seq_call, mt_call, repeat)
            nb.set_num_threads(pool)

            row = {
                "path": "gather",
                "n_values": n_values,
                "n_groups": 1,
                "n_threads": n_threads,
                "seq_us": seq_us,
                "mt_us": mt_us,
                "seq_median_us": seq_median,
                "mt_median_us": mt_median,
            }
            if cold:
                row["seq_cold_us"], _ = measure_cold(seq_call, COLD_REPEAT)
                row["mt_cold_us"], _ = measure_cold(mt_call, COLD_REPEAT)
            rows.append(row)
            print(
                f"    gather  threads={n_threads:>3}  seq={seq_us:10.1f} us  "
                f"mt={mt_us:10.1f} us  ratio={mt_us / seq_us:.2f}",
                flush=True,
            )
    return rows


def run_overhead(thread_counts, rounds: int) -> list:
    """The fixed cost of a parallel region, warm and cold."""
    rng = np.random.default_rng(100)
    warm = rng.integers(0, 10, 1000)
    pool = nb.get_num_threads()
    rows = []
    print(f"--- the cost of the region: {len(thread_counts)} thread counts ---", flush=True)
    for n_threads in thread_counts:
        if n_threads > pool:
            continue
        nb.set_num_threads(n_threads)
        warm_us = cold_us = float("inf")
        warm_median = cold_median = 0.0
        for _ in range(rounds):
            warm_us, warm_median = measure(lambda: empty_parallel(warm), 200)
            cold_us, cold_median = measure_cold(lambda: empty_parallel(warm), COLD_REPEAT)
        nb.set_num_threads(pool)
        rows.append(
            {
                "n_threads": n_threads,
                "warm_us": warm_us,
                "cold_us": cold_us,
                "warm_median_us": warm_median,
                "cold_median_us": cold_median,
            }
        )
        print(f"    the region of {n_threads} threads: warm {warm_us:.2f} us  cold {cold_us:.2f} us", flush=True)
    return rows


def run_scaling(sizes, thread_counts) -> None:
    """How the parallel path scales with the number of the threads.

    Every thread count gets a process of its own: the threads of the pool
    spin after a parallel region, and they disturb the measurement of the
    next one in the same process - the question of how many threads are
    worth it is therefore not asked inside the grids above, where the
    thread counts follow one another.  The subprocess imports the package
    and finds its kernels in the on-disk cache, so a process of its own
    costs the interpreter start and little more.
    """
    script = (
        "import sys, timeit, numpy as np\n"
        "from numpy_groupies import npg_numba\n"
        "n = int(sys.argv[1])\n"
        "rng = np.random.default_rng(0)\n"
        "gi = rng.integers(0, 1000, n); a = rng.random(n)\n"
        "call = lambda: npg_numba.aggregate(gi, a, func=np.sum)\n"
        "for _ in range(3): call()\n"
        "times = sorted(timeit.Timer(call).repeat(repeat=20, number=10))\n"
        "print(min(times) * 1000 / 10, times[len(times) // 2] * 1000 / 10)\n"
    )
    pool = nb.get_num_threads()
    print(f"--- the scaling of the threads: {len(thread_counts)} thread counts x {len(sizes)} sizes ---", flush=True)
    print("    one process per thread count - the pool spins after a region and would disturb the next one", flush=True)
    for n_values in sizes:
        print(f"  n_values = {n_values:,}", flush=True)
        base = None
        for n_threads in thread_counts:
            if n_threads > pool:
                continue
            try:
                result = subprocess.run(
                    [sys.executable, "-c", script, str(n_values)],
                    capture_output=True,
                    text=True,
                    check=True,
                    env={**os.environ, "NUMBA_NUM_THREADS": str(n_threads)},
                )
            except subprocess.CalledProcessError as exc:
                tail = exc.stderr.strip().splitlines()[-1] if exc.stderr else "failed"
                print(f"    {n_threads:>2} threads: {tail}", flush=True)
                continue
            numbers = result.stdout.strip().splitlines()[-1].split()
            ms, median = float(numbers[0]), float(numbers[1])
            if base is None:
                base = ms
            bandwidth = n_values * BYTES_PER_ELEMENT / ms / 1e6
            print(
                f"    {n_threads:>2} threads: {ms:8.3f} ms   speedup {base / ms:5.2f}x   "
                f"{bandwidth:6.1f} GB/s   (median {median:8.3f} ms)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# the model


class GroupModel:
    """The cost model of the path that cuts the groups into ranges.

    The cost of a value and the cost of a group are two different things:
    the counting sort that places the values walks over the values, and the
    selection of the middle of a block walks over the groups - and with many
    groups and few values the second is the larger of the two (a hundred
    nanoseconds a group against eighteen a value).

    The parallel path has a fixed cost of its own: the region of the pool,
    and with it the setting up of the ranges - the buffers they work on.  It
    does not grow with the data, and at the small sizes it is what decides
    whether the parallel path pays at all.
    """

    def __init__(
        self,
        ns_per_value: float,
        ns_per_group: float,
        share: float,
        per_thread: float,
        fixed_us: float,
    ):
        self.ns_per_value = ns_per_value
        self.ns_per_group = ns_per_group
        self.share = share
        self.per_thread = per_thread
        self.fixed_us = fixed_us

    def parts(self, n_threads: int) -> float:
        return 1.0 + (n_threads - 1) * self.per_thread

    def kernel_seq_us(self, n_values: int, n_groups: int) -> float:
        return (n_values * self.ns_per_value + n_groups * self.ns_per_group) / 1e3

    def kernel_mt_us(self, n_values: int, n_groups: int, n_threads: int, overhead: float) -> float:
        seq_us = self.kernel_seq_us(n_values, n_groups)
        par_us = seq_us * (self.share + (1.0 - self.share) / self.parts(n_threads))
        # the fixed cost of the region and of the setting up of the ranges
        return par_us + overhead + self.fixed_us


def fit_group(observations, overhead_us_by_threads: dict) -> tuple[GroupModel, float]:
    """The constants of the group path: the cost of a value, the cost of a
    group, the share that stays single threaded and what a thread beyond the
    first brings.

    The loss is the squared logarithmic error of the times, the same measure
    the fit of the chunked path uses.
    """

    def bounded(p):
        return [
            max(0.05, p[0]),  # NS_PER_VALUE
            max(0.0, p[1]),  # NS_PER_GROUP
            min(0.99, max(0.01, p[2])),  # SHARE
            min(1.0, max(0.01, p[3])),  # PER_THREAD
            max(0.0, p[4]),  # FIXED_US
        ]

    def loss(p):
        p = bounded(p)
        model = GroupModel(*p)
        total = 0.0
        for obs in observations:
            seq = model.kernel_seq_us(obs["n_values"], obs["n_groups"])
            mt = model.kernel_mt_us(
                obs["n_values"], obs["n_groups"], obs["n_threads"], overhead_us_by_threads[obs["n_threads"]]
            )
            if seq <= 0 or mt <= 0:
                return float("inf")
            total += (math.log(mt) - math.log(obs["mt_us"])) ** 2
            total += (math.log(seq) - math.log(obs["seq_us"])) ** 2
        return total

    # the start of the search: the cost of a value and the cost of a group
    # are taken from the sequential times, the other two from the share of
    # the work that the threads can share
    starts = [
        [18.0, 100.0, 0.33, 0.4, 20.0],
        [18.0, 20.0, 0.1, 0.8, 50.0],
        [5.0, 50.0, 0.5, 0.2, 5.0],
    ]
    best = None
    for start in starts:
        params = bounded(start)
        step = [8.0, 40.0, 0.15, 0.2, 20.0]
        value = loss(params)
        for _ in range(3000):
            improved = False
            for i in range(len(params)):
                for sign in (1, -1):
                    candidate = params.copy()
                    candidate[i] = params[i] + sign * step[i]
                    trial = loss(candidate)
                    if trial < value - 1e-12:
                        value, params, improved = trial, candidate, True
            if not improved:
                step = [s * 0.5 for s in step]
                if step[0] < 1e-4:
                    break
        if best is None or value < best[0]:
            best = (value, bounded(params))
    value, params = best
    return GroupModel(*params), value


# ---------------------------------------------------------------------------
# the crossovers


def _values(number: float) -> str:
    """A number of values, or the word for a crossover the grid does not reach."""
    if number == float("inf"):
        return "beyond the grid"
    return f"{number:,.0f} values"


def crossover(rows: list, key_seq: str, key_mt: str, margin: float) -> tuple[float, float]:
    """The size from which the parallel path is faster, and the one before.

    The first number is the size from which the measured ratio of the
    parallel path to the sequential one is below the margin - interpolated
    between the two sizes that straddle it.  The second is the size below
    which it is not: the floor of the model has to be at the first one, and
    a workload below the second one never uses the parallel path.

    The ratio of a size is the median of the measurements of that size: the
    threads and the groups are a few measurements of the same thing, and the
    median of them is the one that is not an outlier.
    """
    by_size: dict[int, list] = {}
    for row in rows:
        if row.get(key_seq) is None or row.get(key_mt) is None:
            continue
        ratio = row[key_mt] / row[key_seq]
        by_size.setdefault(row["n_values"], []).append(ratio)
    medians = {size: statistics.median(ratios) for size, ratios in by_size.items()}
    sizes = sorted(medians)
    first = None
    below = 0
    for size in sizes:
        if medians[size] <= margin:
            first = size
            break
        below = size
    if first is None:
        return float("inf"), float(sizes[-1]) if sizes else 0.0
    if below == 0 or below == first:
        return float(first), float(below)
    # the ratio between the two sizes is interpolated linearly - the grid is
    # coarse, and the crossover is where the model turns over
    ratio_below = medians[below]
    ratio_above = medians[first]
    if ratio_below == ratio_above:
        return float(first), float(below)
    fraction = (ratio_below - margin) / (ratio_below - ratio_above)
    return below + fraction * (first - below), float(below)


# ---------------------------------------------------------------------------
# the report


def _spread(rows: list) -> tuple[float, float]:
    """The spread of the measurements: the fastest against the median.

    The fastest call of a measurement is the one that was left alone by the
    machine, the median is what the calls cost when the machine has something
    else to do.  A spread of a factor of two and more means that the machine
    was busy and that the numbers below are worth nothing - the tool says so
    instead of reporting them as if they were good.
    """
    spreads = []
    for row in rows:
        fastest = row.get("seq_median_us")
        if not fastest:
            continue
        medians = row.get("mt_median_us") or 0.0
        for value in (row.get("seq_us"), row.get("mt_us")):
            if value:
                spreads.append(medians / value if value else 1.0)
        if row.get("seq_median_us"):
            spreads.append(row["seq_median_us"] / row["seq_us"] if row.get("seq_us") else 1.0)
    if not spreads:
        return 1.0, 1.0
    spreads.sort()
    return spreads[len(spreads) // 2], spreads[-1]


def geometric_mean(values) -> float:
    """The geometric mean - the mean of ratios."""
    values = list(values)
    if not values:
        return float("nan")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def modelled_ratio(row: dict, machine) -> float:
    """What the model of the package says about a measurement of the chunked
    path: the time with the threads of the row as a multiple of the
    sequential one, on the machine at hand.

    The model has no answer for more threads than the machine has physical
    cores - the plan picks among the counts up to them, and a thread that
    shares its core is none of the model - so such a row gets a nan.
    """
    if row["n_threads"] > machine.physical_cores:
        return float("nan")
    return float(
        package_mt.estimate_thread_ratio(
            row["n_groups"],
            row["n_threads"],
            row["n_values"],
            row.get("state_bytes", 8),
            machine.cache_size,
            machine.physical_cores,
        )
    )


def summarize_regimes(rows: list, machine) -> list:
    """The measurements of the chunked path against the model of the
    package, regime by regime and thread count by thread count.

    Every entry is ``(regime, threads, cases, measured, modelled)``: the
    median of the measured ratios and the median of what the model says
    about the same cases.  The regimes are the ones the constants of the
    model stand for, so a regime the model is off in names the constant.
    """
    cells: dict = {}
    for row in rows:
        regime = regime_of(
            row["n_values"], row["n_groups"], row["n_threads"], row.get("state_bytes", 8), machine.cache_size
        )
        measured = row["mt_us"] / row["seq_us"]
        cells.setdefault((regime, row["n_threads"]), []).append((measured, modelled_ratio(row, machine)))
    summary = []
    for (regime, n_threads), pairs in sorted(cells.items()):
        measured = statistics.median(pair[0] for pair in pairs)
        # a nan throughout where the threads are beyond the cores
        modelled = statistics.median(pair[1] for pair in pairs)
        summary.append((regime, n_threads, len(pairs), measured, modelled))
    return summary


def summarize_plan(plan_rows: list, key: str) -> dict:
    """What the package took by itself, against the sequential path and
    against the best of the forced thread counts.

    ``key`` names the time of the package - with the size of the output
    given, or without it.  The regret is what the best thread count would
    have saved: one where the plan picked it.
    """
    against_seq = [row[key] / row["seq_us"] for row in plan_rows]
    regrets = [row[key] / row["best_us"] for row in plan_rows]
    return {
        "against_seq": geometric_mean(against_seq),
        "worst_against_seq": max(against_seq, default=float("nan")),
        "slower": sum(1 for ratio in against_seq if ratio > 1.0 + PLAN_TOLERANCE),
        "regret": geometric_mean(regrets),
        "worst_regret": max(regrets, default=float("nan")),
    }


def _case(row: dict) -> str:
    return f"{row['op']:<6} {row['n_values']:>10,} values {row['n_groups']:>9,} groups"


def report_chunked(rows: list, plan_rows: list, verbose: bool) -> None:
    """The chunked path: the measurements against the model of the package,
    and the plan of the package against the best thread count."""
    machine = package_mt.machine_limits()
    print("\n=== the chunked path (the reductions) ===")
    print(
        f"    {len(plan_rows)} cases, the model of the package on this machine: a cache of "
        f"{machine.cache_size / 2**20:.0f} MB, {machine.physical_cores} physical cores"
    )
    print("\n    the parallel path as a multiple of the sequential one - the median of the")
    print("    cases of a regime, measured and as the model of the package says it:")
    regime = None
    for name, n_threads, cases, measured, modelled in summarize_regimes(rows, machine):
        if name != regime:
            regime = name
            print(f"\n      {name}")
            print(f"      {'threads':>9} {'cases':>6} {'measured':>9} {'model':>7}")
        mark = ""
        if modelled <= MT_MAX_RATIO < measured:
            mark = "  the model promises more than was measured"
        elif measured <= MT_MAX_RATIO < modelled and measured < modelled * (1.0 - MODEL_TOLERANCE):
            mark = "  the model is the cautious one"
        if modelled != modelled:
            print(f"      {n_threads:>9} {cases:>6} {measured:>9.2f} {'-':>7}  beyond the cores, not planned")
            continue
        print(f"      {n_threads:>9} {cases:>6} {measured:>9.2f} {modelled:>7.2f}{mark}")

    print("\n    what the package takes by itself - the plan of the threads:")
    for key, what in (("own_us", "the size given"), ("unsized_us", "the size scanned for")):
        summary = summarize_plan(plan_rows, key)
        print(
            f"      {what + ':':<22} {summary['against_seq']:.2f} of the sequential time (the worst case "
            f"{summary['worst_against_seq']:.2f}, {summary['slower']} slower than it by more than "
            f"{PLAN_TOLERANCE:.0%}), {summary['regret']:.2f} of the best thread count (the worst {summary['worst_regret']:.2f})"
        )
    slowest = sorted(plan_rows, key=lambda row: -row["own_us"] / row["seq_us"])[:PLAN_LISTED]
    print("      the cases the plan gains least in, or loses:")
    for row in slowest:
        print(
            f"        {_case(row)}  {row['own_us'] / row['seq_us']:.2f} of the sequential time,"
            f" took {row['picked']} threads, the best were {row['best_threads']}"
        )
    regretted = sorted(plan_rows, key=lambda row: -row["own_us"] / row["best_us"])[:PLAN_LISTED]
    print("      the cases the plan leaves most in:")
    for row in regretted:
        print(
            f"        {_case(row)}  {row['own_us'] / row['best_us']:.2f} of the best thread count,"
            f" took {row['picked']} threads, the best were {row['best_threads']}"
        )

    warm_cross, warm_below = crossover(plan_rows, "seq_us", "own_us", MT_MAX_RATIO)
    cold_cross, cold_below = crossover(plan_rows, "seq_cold_us", "own_cold_us", MT_MAX_RATIO)
    print(f"\n    the crossover: warm at {_values(warm_cross)} (below {_values(warm_below)} it does not pay)")
    print(f"                   cold at {_values(cold_cross)} (below {_values(cold_below)} it does not pay)")
    print(f"    the floor of the package: {package_mt.MT_MIN_VALUES:,} values")

    if verbose:
        print("\n    every case: the measured ratio and the one of the model, per thread count")
        threads = sorted({row["n_threads"] for row in rows})
        print("    " + " " * 44 + "".join(f"{'T=' + str(t):>13}" for t in threads))
        by_case: dict = {}
        for row in rows:
            by_case.setdefault((row["op"], row["n_values"], row["n_groups"]), {})[row["n_threads"]] = row
        for cells in by_case.values():
            line = ""
            for t in threads:
                row = cells.get(t)
                line += (
                    f"{'-':>13}"
                    if row is None
                    else f"{row['mt_us'] / row['seq_us']:>7.2f}/{modelled_ratio(row, machine):<5.2f}"
                )
            print(f"    {_case(next(iter(cells.values()))):<44}{line}")


def report(rows: list, plan_rows: list, overhead_rows: list, verbose: bool) -> None:
    chunked = [r for r in rows if r["path"] == "chunked"]
    group = [r for r in rows if r["path"] == "group"]
    gather = [r for r in rows if r["path"] == "gather"]
    # the cost of the region, warm and cold
    warm_overhead = {r["n_threads"]: r["warm_us"] for r in overhead_rows}
    cold_overhead = {r["n_threads"]: r["cold_us"] for r in overhead_rows}
    print("\n=== the cost of the region (an empty parallel loop) ===")
    print(f"    {'threads':>8} {'warm us':>10} {'cold us':>10}")
    for r in overhead_rows:
        print(f"    {r['n_threads']:>8} {r['warm_us']:>10.2f} {r['cold_us']:>10.2f}")
    if cold_overhead:
        print(
            f"    the waking of the threads costs {max(cold_overhead.values()) / max(warm_overhead.values()):.0f} times"
            f" the region itself - the layer of OpenMP keeps them spinning for about ten milliseconds"
        )

    # the quality of the measurements: the fastest against the median
    print("\n=== the quality of the measurements ===")
    print("    the fastest call against the median of the calls - a spread of two and more")
    print("    means that the machine was busy and that the numbers below are worth little")
    for name, part in (
        ("the chunked path", chunked),
        ("the group path", [r for r in rows if r["path"] == "group"]),
        ("the gather", [r for r in rows if r["path"] == "gather"]),
    ):
        if not part:
            continue
        median, worst = _spread(part)
        mark = "  the machine was busy" if median > 2.0 else ""
        print(f"    {name:<18} the median of the spreads {median:5.2f}, the worst {worst:6.2f}{mark}")

    # the chunked path
    if chunked:
        report_chunked(chunked, plan_rows, verbose)

    # the group path
    if group:
        print("\n=== the group path (the order statistics) ===")
        by_op: dict[str, list] = {}
        for row in group:
            by_op.setdefault(row["op"], []).append(row)
        for op, observations in by_op.items():
            group_model, loss_value = fit_group(observations, warm_overhead)
            warm_cross, warm_below = crossover(observations, "seq_us", "mt_us", MT_MAX_RATIO)
            cold_cross, cold_below = crossover(observations, "seq_cold_us", "mt_cold_us", MT_MAX_RATIO)
            package_ns = _package_ns_per_value().get(op)
            print(f"    {op}:")
            print(f"      NS_PER_VALUE = {group_model.ns_per_value:<12.6g} # ns a value costs")
            print(f"      NS_PER_GROUP = {group_model.ns_per_group:<12.6g} # ns a group costs")
            if package_ns is not None:
                print(f"      the package carries {package_ns:.1f} ns a value")
            print(f"      SHARE        = {group_model.share:<12.6g} # the part that stays single threaded")
            print(f"      PER_THREAD   = {group_model.per_thread:<12.6g} # what a thread beyond the first brings")
            print(f"      FIXED_US     = {group_model.fixed_us:<12.6g} # the fixed cost of the parallel path")
            print(f"      residual error (log RMS) = {math.sqrt(loss_value / (2 * len(observations))):.4f}")
            print(f"      the crossover: warm at {_values(warm_cross)} (below {_values(warm_below)} it does not pay)")
            print(f"                     cold at {_values(cold_cross)} (below {_values(cold_below)} it does not pay)")
        print(f"    the floor of the package: {package_mt.GROUP_MT_MIN_VALUES:,} values")

    # the gather
    if gather:
        print("\n=== the gather ===")
        warm_cross, warm_below = crossover(gather, "seq_us", "mt_us", MT_MAX_RATIO)
        cold_cross, cold_below = crossover(gather, "seq_cold_us", "mt_cold_us", MT_MAX_RATIO)
        print("    the gather follows the bandwidth model of the chunked path - it moves the")
        print("    values and holds no state, so it needs no constants of its own")
        print(f"    the crossover: warm at {_values(warm_cross)} (below {_values(warm_below)} it does not pay)")
        print(f"                   cold at {_values(cold_cross)} (below {_values(cold_below)} it does not pay)")
        print(f"    the floor of the package: {package_mt.GATHER_MT_MIN_VALUES:,} values")

    # the decisions of the package: what it takes against what the
    # measurement says
    print("\n=== the decisions of the package ===")
    disagreements = []
    for row in rows:
        if row["n_threads"] < 2:
            continue
        decision, modelled = _package_decision(row)
        if decision is None:
            continue
        for tag, seq_key, mt_key in (("warm", "seq_us", "mt_us"), ("cold", "seq_cold_us", "mt_cold_us")):
            if row.get(seq_key) is None or row.get(mt_key) is None:
                continue
            ratio = row[mt_key] / row[seq_key]
            measured_better = ratio <= MT_MAX_RATIO
            if decision != measured_better:
                disagreements.append((row, tag, ratio, decision, modelled))
    if disagreements:
        print(f"    {len(disagreements)} measurements disagree with the decision of the package:")
        print(
            f"    {'path':<8} {'op':<8} {'values':>10} {'groups':>8} {'T':>3} {'warm/cold':>10}"
            f" {'ratio':>6} {'the package':>11}"
        )
        for row, tag, ratio, decision, modelled in disagreements[:40]:
            print(
                f"    {row['path']:<8} {row.get('op', ''):<8} {row['n_values']:>10} {row['n_groups']:>8}"
                f" {row['n_threads']:>3} {tag:>10} {ratio:>6.2f} {('MT' if decision else 'seq'):>11}"
            )
        if len(disagreements) > 40:
            print(f"    ... and {len(disagreements) - 40} more")
    else:
        print("    every measurement agrees with the decision of the package")


def _package_decision(row: dict) -> tuple[bool | None, float]:
    """What the package decides for one measurement, and what its model says.

    The decision is the one of the cost model of the package, with the
    constants it carries now - the tool does not change them, it says what
    they do.
    """
    n, g, t = row["n_values"], row["n_groups"], row["n_threads"]
    if row["path"] == "chunked":
        # the threads of the row on the machine at hand: whether the model
        # takes that many for worth it, which is what the measurement of
        # that many answers
        modelled = modelled_ratio(row, package_mt.machine_limits())
        if modelled != modelled:
            # more threads than cores: nothing the plan decides about
            return None, modelled
        decision = bool(n >= package_mt.MT_MIN_VALUES and modelled <= package_mt.MT_MAX_RATIO)
    elif row["path"] == "gather":
        decision = bool(
            n >= package_mt.GATHER_MT_MIN_VALUES and package_mt.estimate_mt_ratio(0, t, n, 0) <= package_mt.MT_MAX_RATIO
        )
        modelled = package_mt.estimate_mt_ratio(0, t, n, 0)
    else:
        ns = _PACKAGE_NS_PER_VALUE.get(row.get("op"))
        if ns is None:
            return None, float("nan")
        decision = bool(package_mt.should_use_group_mt(g, t, n, ns))
        modelled = package_mt.estimate_group_mt_ratio(g, t, n, ns)
    return decision, modelled


# the calibration of the machine is a run of minutes, and an interrupt has
# to end it cleanly - the mechanism for that lives in the ``__main__`` block
# at the end of this module, where the run is started.


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--sizes",
        default="100000,500000,2000000,10000000",
        help="comma-separated numbers of values to measure (the chunked path)",
    )
    parser.add_argument(
        "--chunked-groups",
        default="10,1000,100000,1000000",
        help="comma-separated numbers of groups to measure (the chunked path)",
    )
    parser.add_argument(
        "--funcs",
        default=",".join(CHUNKED_OPS),
        help=f"comma-separated operations of the chunked path to measure, of: {', '.join(CHUNKED_OPS)}",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=0.25,
        help="seconds of measuring one thread count of one case of the chunked path (default: 0.25)",
    )
    parser.add_argument("--no-chunked", action="store_true", help="skip the chunked path measurements")
    parser.add_argument(
        "--group-sizes",
        default="20000,100000,500000",
        help="comma-separated numbers of values to measure (the group path)",
    )
    parser.add_argument(
        "--gather-sizes",
        default="20000,200000,2000000",
        help="comma-separated numbers of values to measure (the gather)",
    )
    parser.add_argument(
        "--groups",
        default="1000,100000",
        help="comma-separated numbers of groups to measure (the group path)",
    )
    parser.add_argument(
        "--threads",
        default="",
        help="comma-separated thread counts to measure (default: one, the counts up to the physical cores, the pool)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="measurement rounds of the group path and of the gather, the fastest counts (default: 3)",
    )
    parser.add_argument("--no-cold", action="store_true", help="skip the measurements with the threads asleep")
    parser.add_argument("--no-gather", action="store_true", help="skip the gather measurements")
    parser.add_argument("--no-group", action="store_true", help="skip the group path measurements")
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="also measure how the parallel path scales with the threads, one process per thread count",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="print the times of the model against the measurements in the report"
    )
    parser.add_argument("--seed", type=int, default=100, help="the seed of the data (default: 100)")
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    pool = nb.get_num_threads()
    if args.threads:
        thread_counts = [int(t) for t in args.threads.split(",")]
    else:
        thread_counts = default_thread_counts(pool, physical_core_count())
    # measured from the pool downwards: a pool that grows launches workers of
    # the openmp layer, and a launch ignores the interrupt for the whole
    # process - one that happened while a grid runs would swallow it until
    # the next measurement arms the handler again
    thread_counts.reverse()
    sizes = [int(s) for s in args.sizes.split(",")]
    group_sizes = [int(s) for s in args.group_sizes.split(",")]
    gather_sizes = [int(s) for s in args.gather_sizes.split(",")]
    group_counts = [int(g) for g in args.groups.split(",")]
    chunked_groups = [int(g) for g in args.chunked_groups.split(",")]
    ops = [op for op in args.funcs.split(",") if op]
    unknown = [op for op in ops if op not in CHUNKED_OPS]
    if unknown:
        parser.error(f"no operation of the chunked path: {', '.join(unknown)} (known: {', '.join(CHUNKED_OPS)})")

    info = machine_info()
    print("=== the machine ===")
    for key, value in info.items():
        print(f"  {key:<24} {value}")
    print(f"  measured thread counts      {thread_counts}")
    print()

    package_ns = _package_ns_per_value()
    if package_ns:
        print("the cost of a value, as the package carries it:")
        for op, ns in package_ns.items():
            print(f"  {op:<10} {ns:6.1f} ns")
        print()

    cold = not args.no_cold
    rows: list = []
    plan_rows: list = []
    if not args.no_chunked:
        rows, plan_rows = run_chunked_grid(sizes, chunked_groups, thread_counts, ops, args.budget, cold)
    if not args.no_group:
        rows += run_group_grid(group_sizes, group_counts, thread_counts, args.rounds, cold)
    if not args.no_gather:
        rows += run_gather_grid(gather_sizes, thread_counts, args.rounds, cold)
    overhead_rows = run_overhead(thread_counts, args.rounds)
    if args.scaling:
        run_scaling(sizes, thread_counts)
    report(rows, plan_rows, overhead_rows, args.verbose)
    return 0


if __name__ == "__main__":
    if hasattr(signal, "SIGPIPE"):
        # a reader that went away (``| head``) ends the run quietly, as it
        # does for any other command line filter; left alone, python prints
        # a traceback of the broken pipe on the way out
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    def _on_interrupt(signum: int, frame: object) -> None:
        """End the run at once, on an interrupt.

        A KeyboardInterrupt raised from the handler would not arrive: the
        interrupt reaches the compiled kernels, and the ctypes callbacks of
        numba swallow the exceptions raised inside them - the run would go
        on, and llvmlite would print a complaint about it.  Leaving the
        process is the only way out that works from within such a callback,
        and the exit code says what happened.

        The semaphore of the threading-layer initialization of numba is
        released before that, so that the resource tracker of
        multiprocessing has nothing to complain about on the way out.
        """
        with contextlib.suppress(Exception):
            _release_numba_resources()
        os._exit(130)

    signal.signal(signal.SIGINT, _on_interrupt)
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        pass
    except KeyboardInterrupt:
        # an interrupt that arrives outside of a compiled kernel
        pass
