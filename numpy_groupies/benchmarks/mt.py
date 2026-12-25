"""Calibration of the parallel paths of the numba kernels: python -m numpy_groupies.benchmarks.mt

Measures the parallel paths against the sequential ones over a grid of data
sizes, group counts and thread counts, checks that both give the same result,
and prints the measurements beside the cost models of the package, the
crossovers and the decisions of the package the measurements disagree with.
Nothing is written. The machine has to be idle; the report says how far the
fastest and the median call are apart.

  the chunked path   sum, len, min, mean and std: every thread reduces a chunk
                     of the values, and the states are folded.  Checked
                     against ``npg_numba.mt.estimate_thread_ratio`` and the
                     thread plan of ``mt_thread_plan``.
  the group path     median, sort, topk, mode and nunique: the groups are cut
                     into ranges, one thread per range.  The tool fits

                       kernel_seq(n, g)   = n * NS_PER_VALUE + g * NS_PER_GROUP
                       kernel_mt(n, g, T) = kernel_seq(n, g) * (SHARE + (1 - SHARE) / PARTS(T))
                                            + OVERHEAD(T) + FIXED
                       PARTS(T)           = 1 + (T - 1) * PER_THREAD

                     and prints the constants beside the ones of the package.
  the gather         the gather of ``unpack_into`` against its parallel form.
  the overhead       an empty parallel region, warm (the pool spinning) and
                     cold (the pool asleep after about ten milliseconds).
  the scaling        one process per thread count (--scaling).

Typical runtime: a few minutes with the default grid.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import statistics
import subprocess
import sys
import textwrap
import time

import numba as nb
import numpy as np

from numpy_groupies import npg_numba
from numpy_groupies.benchmarks import read_cpu_model, run_command_line
from numpy_groupies.functions import func_extras
from numpy_groupies.machine import LOGICAL_CORES, PHYSICAL_CORES
from numpy_groupies.npg_numba import mt as package_mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.mt import MT_MAX_RATIO, MT_MIN_VALUES
from numpy_groupies.npg_numba.ops import averaging, distinct, order, reductions, sorting

BYTES_PER_ELEMENT = 16.0  # a float64 value and an int64 index

# the cheap reductions decide (their state weighs most against the values);
# the mean and the std carry the larger states
CHUNKED_OPS = ("sum", "len", "min", "mean", "std")

# the thread counts measured up to the physical cores
THREAD_LADDER = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)

# fewer values per group make the states of the threads as large as the values
MIN_VALUES_PER_GROUP = 5

# the regimes of the report: values are cached up to twice the last-level
# cache, states up to half of it (as the model of the package takes them),
# and small below a fiftieth of the values
CACHED_DATA = 2.0
STATE_CACHE_SHARE = 0.5
SMALL_STATE_SHARE = 0.02

# the rounds of a case of the chunked path
MIN_ROUNDS = 5
MAX_ROUNDS = 200

# what the plan may lose against the sequential path before a case counts as
# slower, and how far the model may be above a measurement before it is the
# cautious one
PLAN_TOLERANCE = 0.05
MODEL_TOLERANCE = 0.2

# the number of cases a list of the report names
PLAN_LISTED = 5

# longer than the ~10 ms the threads of the pool spin after a region
COLD_PAUSE_S = 0.02
# the fastest of four cold calls is one that nobody disturbed
COLD_REPEAT = 4

# the operations that parallelize over the groups; the quantile is the median
# with another index and shares its constant, so only the median is fitted
GROUP_OPS = ("median", "sort", "nunique", "topk", "mode")

# the cost of a value of the group operations, as the package carries it -
# the tool measures its own and compares the two
PACKAGE_NS_PER_VALUE: dict[str, float] = {
    "median": order.NS_PER_VALUE_SELECT,
    "quantile": order.NS_PER_VALUE_SELECT,
    "sort": sorting.NS_PER_VALUE_SORT,
    "nunique": distinct.NS_PER_VALUE_NUNIQUE,
    "topk": sorting.NS_PER_VALUE_TOPK,
    "mode": distinct.NS_PER_VALUE_MODE,
}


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
    """The cpu quota of the container the process runs in, or "-"; a quota
    below the cores makes the scaling numbers unreadable without it."""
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
        "physical_cores": PHYSICAL_CORES,
        "hardware_threads": LOGICAL_CORES,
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
    """The fastest and the median of ``repeat`` calls in a row, in
    microseconds; the threads of the pool are awake.

    The fastest call is the one the machine left alone, the median what a
    call costs while the machine does other work: their spread is the load.
    """
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    times.sort()
    return times[0] * 1e6, times[len(times) // 2] * 1e6


def measure_pair(seq_fn, mt_fn, repeat: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """``measure`` of two calls, taken in the same rounds so that a hitch of
    the machine hits both."""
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
    """``measure`` with a pause before every call, so that the threads of
    the pool are asleep: a program that calls a kernel once.  The fastest
    call counts - a parallel path that does not pay in the calmest cold
    call does not pay at all."""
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
    """The sequential and the parallel call of one group kernel with
    ``n_groups_requested`` groups and the arguments of the operation at their
    defaults."""
    # one by one for the sequential driver, in one slot for the parallel one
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
    """The bytes of state per group of a chunked operation on float64 values."""
    handle = _chunked_handles()[op]
    measure_state = handle.state_bytes_per_group_of
    float64 = np.dtype(np.float64)
    return int(measure_state(StateLayout(float64, float64, float64))) if measure_state is not None else 8


def _chunked_handles() -> dict:
    """The handles of the operations whose values are reduced in chunks."""
    kernels = {**reductions.KERNELS, **averaging.KERNELS}
    return {name: kernels[name].plain for name in CHUNKED_OPS if name in kernels}


def default_thread_counts(pool: int, cores: int) -> list[int]:
    """The thread counts of a run: one, the ``THREAD_LADDER`` up to the
    physical cores (where the plan of the package picks), and the pool."""
    cores = max(1, min(cores, pool))
    counts = {1, cores, pool}
    counts.update(t for t in THREAD_LADDER if t <= cores)
    return sorted(counts)


def regime_of(n_values: int, n_groups: int, n_threads: int, state_bytes: int, cache_size: int) -> str:
    """The regime of a measurement: whether the values are in the cache, and
    whether the states of the threads are small, in the cache or beyond it."""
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
    """The seconds of a call made right after another, with the pool awake."""
    call()
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def measure_turns(turns: dict, budget: float) -> dict:
    """The fastest and the median call of every turn, in microseconds.

    A turn answers the seconds of one call.  The turns alternate round after
    round, so a hitch hits one round of all of them; ``budget`` is the
    seconds a turn may take in all, estimated from the first one.
    """
    first = next(iter(turns.values()))()
    rounds = int(max(MIN_ROUNDS, min(MAX_ROUNDS, budget / max(first, 1e-5))))
    times: dict = {key: [] for key in turns}
    for _ in range(rounds):
        for key, turn in turns.items():
            times[key].append(turn())
    return {key: (min(values) * 1e6, statistics.median(values) * 1e6) for key, values in times.items()}


@contextlib.contextmanager
def _sequential(pool: int):
    """A pool of one thread inside, the pool of ``pool`` threads after."""
    nb.set_num_threads(1)
    try:
        yield
    finally:
        nb.set_num_threads(pool)


def _forced_turn(call, n_threads: int, pool: int):
    """The turn of a call with exactly so many threads - one is the
    sequential path, more are forced upon the plan of the package."""

    def turn() -> float:
        with _sequential(pool) if n_threads < 2 else package_mt.forced_threads(n_threads):
            return time_call(call)

    return turn


def _cold_us(call, n_threads: int, pool: int) -> float:
    """The fastest cold call: one thread for ``n_threads=1``, the count of
    the package for 0."""
    with _sequential(pool) if n_threads == 1 else contextlib.nullcontext():
        return measure_cold(call, COLD_REPEAT)[0]


# ---------------------------------------------------------------------------
# the grids


def run_chunked_grid(sizes, group_counts, thread_counts, ops, budget: float, cold: bool) -> tuple[list, list]:
    """The rows of the chunked path, one per case and forced thread count,
    and the plan rows, one per case with what the package took by itself
    (with ``size`` given and without it)."""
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

            # close, not equal: the order of the additions differs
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
                    n_groups, package_mt.mt_thread_count(), n_values, state_bytes, package_mt.machine_limits()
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
    """The measurements of the group path: the operations of ``GROUP_OPS``."""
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
                    # bit for bit: every group is worked on by one thread
                    want = seq()
                    got = par()
                    if not np.array_equal(want, got, equal_nan=True):
                        raise SystemExit(
                            f"the parallel {name} differs from the sequential one at "
                            f"n_values={n_values}, n_groups={n_groups}, n_threads={n_threads}"
                        )

                    nb.set_num_threads(n_threads)
                    pairs = [measure_pair(seq, par, repeat) for _ in range(rounds)]
                    nb.set_num_threads(pool)
                    seq_us, seq_median = min(pair[0] for pair in pairs)
                    mt_us, mt_median = min(pair[1] for pair in pairs)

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
    # the fill of a row in no group, which the labels below have none of
    fill = np.full(1, np.nan)
    npg_numba.gather._gather_1d(rng.random(10), warm, np.empty(1000), fill, True)
    npg_numba.gather._gather_1d_mt(rng.random(10), warm, np.empty(1000), fill, True, 2)
    print("         compiled, measuring", flush=True)

    for n_values in sizes:
        repeat = repeat_for(n_values)
        group_idx = rng.integers(0, 100, n_values)
        ret = rng.random(100)
        out = np.empty(n_values)

        def seq_call(group_idx=group_idx, ret=ret, out=out):
            return npg_numba.gather._gather_1d(ret, group_idx, out, fill, True)

        for n_threads in thread_counts:
            if n_threads > pool:
                continue

            def mt_call(group_idx=group_idx, ret=ret, out=out, n_threads=n_threads):
                return npg_numba.gather._gather_1d_mt(ret, group_idx, out, fill, True, n_threads)

            want = seq_call()
            got = mt_call()
            if not np.array_equal(want, got):
                raise SystemExit(f"the parallel gather differs from the sequential one at {n_values} values")

            nb.set_num_threads(n_threads)
            pairs = [measure_pair(seq_call, mt_call, repeat) for _ in range(rounds)]
            nb.set_num_threads(pool)
            seq_us, seq_median = min(pair[0] for pair in pairs)
            mt_us, mt_median = min(pair[1] for pair in pairs)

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
        warm_rounds = []
        cold_rounds = []
        for _ in range(rounds):
            warm_rounds.append(measure(lambda: empty_parallel(warm), 200))
            cold_rounds.append(measure_cold(lambda: empty_parallel(warm), COLD_REPEAT))
        nb.set_num_threads(pool)
        warm_us, warm_median = min(warm_rounds)
        cold_us, cold_median = min(cold_rounds)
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
    """Print the time of a sum per thread count, one process each: the
    spinning pool of a finished region would disturb the next count in the
    same process."""
    script = textwrap.dedent("""\
        import sys, timeit, numpy as np
        from numpy_groupies import npg_numba
        n = int(sys.argv[1])
        rng = np.random.default_rng(0)
        gi = rng.integers(0, 1000, n); a = rng.random(n)
        call = lambda: npg_numba.aggregate(gi, a, func=np.sum)
        for _ in range(3): call()
        times = sorted(timeit.Timer(call).repeat(repeat=20, number=10))
        print(min(times) * 1000 / 10, times[len(times) // 2] * 1000 / 10)
        """)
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
    """The cost model of the group path, as in the module docstring."""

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
        return par_us + overhead + self.fixed_us


def fit_group(observations, overhead_us_by_threads: dict) -> tuple[GroupModel, float]:
    """The ``GroupModel`` that fits the observations best, and its loss: the
    squared logarithmic error of the times."""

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

    # the coordinate search starts from three guesses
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


def compose_crossover(kind: str, cross: float, below: float) -> str:
    """The crossover of the ``kind`` of call: where the parallel path pays, and the largest measured size
    below it where it does not - or that it pays at every measured size, where none is below it."""
    if below == 0 and cross != float("inf"):
        return f"{kind} at {_values(cross)} (it pays at every measured size)"
    return f"{kind} at {_values(cross)} (below {_values(below)} it does not pay)"


def crossover(rows: list, key_seq: str, key_mt: str, margin: float) -> tuple[float, float]:
    """The size from which the median ratio of parallel to sequential time
    is at most ``margin`` (interpolated between the sizes that straddle it),
    and the largest size below it; ``inf`` where the grid does not reach it."""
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
    ratio_below = medians[below]
    ratio_above = medians[first]
    if ratio_below == ratio_above:
        return float(first), float(below)
    fraction = (ratio_below - margin) / (ratio_below - ratio_above)
    return below + fraction * (first - below), float(below)


# ---------------------------------------------------------------------------
# the report


def _spread(rows: list) -> tuple[float, float]:
    """The median and the worst spread of the rows: each median over its own
    fastest call; two and more means the machine was busy."""
    spreads = [
        row[median_key] / row[fastest_key]
        for row in rows
        for fastest_key, median_key in (("seq_us", "seq_median_us"), ("mt_us", "mt_median_us"))
        if row.get(fastest_key) and row.get(median_key)
    ]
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
    """The time the package's model expects for a chunked row, as a multiple
    of the sequential one; nan beyond the physical cores, where it plans nothing."""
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
    """``(regime, threads, cases, measured, modelled)`` per regime and thread
    count: the medians of the measured and of the modelled ratios."""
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
        modelled = statistics.median(pair[1] for pair in pairs)
        summary.append((regime, n_threads, len(pairs), measured, modelled))
    return summary


def summarize_plan(plan_rows: list, key: str) -> dict:
    """The plan's time (``key``) against the sequential one and against the
    best forced thread count (the regret, 1 where the plan picked it)."""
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
        if math.isnan(modelled):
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
    print(f"\n    the crossover: {compose_crossover('warm', warm_cross, warm_below)}")
    print(f"                   {compose_crossover('cold', cold_cross, cold_below)}")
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
            package_ns = PACKAGE_NS_PER_VALUE.get(op)
            print(f"    {op}:")
            print(f"      NS_PER_VALUE = {group_model.ns_per_value:<12.6g} # ns a value costs")
            print(f"      NS_PER_GROUP = {group_model.ns_per_group:<12.6g} # ns a group costs")
            if package_ns is not None:
                print(f"      the package carries {package_ns:.1f} ns a value")
            print(f"      SHARE        = {group_model.share:<12.6g} # the part that stays single threaded")
            print(f"      PER_THREAD   = {group_model.per_thread:<12.6g} # what a thread beyond the first brings")
            print(f"      FIXED_US     = {group_model.fixed_us:<12.6g} # the fixed cost of the parallel path")
            print(f"      residual error (log RMS) = {math.sqrt(loss_value / (2 * len(observations))):.4f}")
            print(f"      the crossover: {compose_crossover('warm', warm_cross, warm_below)}")
            print(f"                     {compose_crossover('cold', cold_cross, cold_below)}")
        print(f"    the floor of the package: {package_mt.GROUP_MT_MIN_VALUES:,} values")

    # the gather
    if gather:
        print("\n=== the gather ===")
        warm_cross, warm_below = crossover(gather, "seq_us", "mt_us", MT_MAX_RATIO)
        cold_cross, cold_below = crossover(gather, "seq_cold_us", "mt_cold_us", MT_MAX_RATIO)
        print("    the gather follows the bandwidth model of the chunked path - it moves the")
        print("    values and holds no state, so it needs no constants of its own")
        print(f"    the crossover: {compose_crossover('warm', warm_cross, warm_below)}")
        print(f"                   {compose_crossover('cold', cold_cross, cold_below)}")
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
    """Whether the package takes the parallel path for a row, and the ratio
    its model expects; ``(None, nan)`` where it decides nothing."""
    n, g, t = row["n_values"], row["n_groups"], row["n_threads"]
    if row["path"] == "chunked":
        modelled = modelled_ratio(row, package_mt.machine_limits())
        if math.isnan(modelled):
            # more threads than cores: nothing the plan decides about
            return None, modelled
        decision = bool(n >= package_mt.MT_MIN_VALUES and modelled <= package_mt.MT_MAX_RATIO)
    elif row["path"] == "gather":
        decision = bool(
            n >= package_mt.GATHER_MT_MIN_VALUES and package_mt.estimate_mt_ratio(0, t, n, 0) <= package_mt.MT_MAX_RATIO
        )
        modelled = package_mt.estimate_mt_ratio(0, t, n, 0)
    else:
        ns = PACKAGE_NS_PER_VALUE.get(row.get("op"))
        if ns is None:
            return None, float("nan")
        decision = bool(package_mt.should_use_group_mt(g, t, n, ns))
        modelled = package_mt.estimate_group_mt_ratio(g, t, n, ns)
    return decision, modelled


def _parse_ints(text: str) -> list[int]:
    """The numbers of a comma-separated list."""
    return [int(number) for number in text.split(",")]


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
        thread_counts = _parse_ints(args.threads)
    else:
        thread_counts = default_thread_counts(pool, PHYSICAL_CORES)
    # from the pool downwards: a growing pool launches openmp workers, and a
    # launch ignores the interrupt for the whole process
    thread_counts.reverse()
    sizes = _parse_ints(args.sizes)
    group_sizes = _parse_ints(args.group_sizes)
    gather_sizes = _parse_ints(args.gather_sizes)
    group_counts = _parse_ints(args.groups)
    chunked_groups = _parse_ints(args.chunked_groups)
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

    print("the cost of a value, as the package carries it:")
    for op, ns in PACKAGE_NS_PER_VALUE.items():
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
    run_command_line(main)
