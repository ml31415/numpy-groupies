"""The decision whether a kernel runs multithreaded, and with how many threads.

The chunked reductions give every thread a chunk of the values and a state of
its own - one cell a group - and fold the states afterwards.  Two things pull
against each other: the threads share out the pass over the values, and every
thread brings a state that has to be filled, folded and kept in the cache.
The model says what the parallel path takes as a multiple of the sequential
one, for a number of threads::

    ratio(T) = 1 / parallelism(T)
               + traffic * T * state bytes / data bytes
               + fixed cost / sequential time

``mt_thread_plan`` asks it of every thread count up to the physical cores
and takes the fewest threads that come close to the best - a thread costs
memory and bandwidth, and a core that is busy elsewhere costs a small team
less than a large one.  The constants are fitted to measurements of two
machines with six cores (see below) and sit on the cautious side, and the
``MT_MAX_RATIO`` margin adds to that: where the model is unsure, the call
stays sequential.  Nothing is measured at run time.

The other parallel paths have gates of their own further down: the operations
that cut the groups into ranges (``should_use_group_mt``), the gather and the
labelling.  All of them take their threads from ``mt_thread_count`` and run
in a team of that size (``team_limit``, ``run_in_team``).
"""

import contextlib
import os
from collections.abc import Callable, Collection, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import numba as nb

from numpy_groupies.npg_numba.jit import njit_stable

TResult = TypeVar("TResult")

# --- the model of the chunked path ---
#
# Fitted on forced thread counts (1 to 12 threads, eight operations, 100 000
# to 100 million values in 10 to 10 million groups) on two machines of six
# cores (12 and 32 MB last-level cache) and checked on a three-core EPYC.  The
# cheap operations (sum, len, min) decide: their state weighs most against
# the pass over the values.
_BYTES_PER_ELEMENT = 16.0  # a float64 value and an int64 index

# what a thread beyond the first adds to the pass over the values, as a share
# of a thread (measured 0.85 to 1.0 where the state is small)
_PER_THREAD = 0.8

# the bandwidth of the memory, in cores: values beyond the caches arrive no
# faster than the memory delivers them.  Six cores on two channels reached 1.5
# to 2.6 times the sequential speed, sixteen EPYC cores on twelve channels 7
# to 8 times; so a third of a core per core, no less than two.  The limit sets
# in past ``_CACHED_DATA`` times the cache the model is handed, and falls to
# the bandwidth with the square of the excess.
_PEAK_CORES = 2.0
_PEAK_CORES_PER_CORE = 1.0 / 3.0
_CACHED_DATA = 2.0

# what a byte of state costs against a byte of data, per thread: its cells are
# set, scattered into and folded (measured 1.0 to 1.6 where the states fit the
# cache together)
_STATE_TRAFFIC = 1.5

# the share of the cache the states of the threads may take and still count as
# cached: the values and whatever else runs pass through the same cache
_STATE_CACHE_SHARE = 0.5

# past the cache every scatter misses it: three threads were never better than
# two and six worse than one, so the parallelism ends at two, and the traffic
# keeps ten values a group sequential and lets a hundred through
_UNCACHED_PARALLELISM = 1.6
_UNCACHED_STATE_TRAFFIC = 2.0

# the sequential cost of a value of the cheapest operation, in nanoseconds: the
# fixed cost of the region is weighed against it
_NS_PER_VALUE = 0.6

# a thread count within this share of the best one is as good as the best: the
# fewest threads that reach it are taken
_THREAD_SLACK = 0.07

# the fixed cost of a chunked region and what every thread adds, in
# microseconds, warm (measured 13 to 16 with 2 to 6 threads).  The constants
# and floors of this module are fitted on the warm cost of a workload called
# in a loop; a cold region (the pool asleep) costs many times that, once.
_REGION_US = 10.0
_REGION_US_PER_THREAD = 2.0

# below this many values the parallel path is not tried: its fixed cost alone
# is a quarter to a third of the sequential time of the cheapest operation
MT_MIN_VALUES = 100_000

# the parallel path must be this much faster before it is used: the margin
# absorbs the error of model and measurement
MT_MAX_RATIO = 0.8

# the chunks of the gather per thread; the reductions take one chunk and one
# state per thread of their plan
MT_CHUNKS_PER_THREAD = 2


# --- the operations that parallelize over the GROUPS instead of the values ---
#
# The order statistics, the sort, the topk, the distinct count and the mode
# need the values of a group together: the counting sort places them
# (``grouped.place``), and the group loop is cut into ranges of groups, every
# group in one of them - nothing folded, the sequential result bit for bit.

# what a thread beyond the first brings and the share the parallel path cannot
# take: two, three and four threads took 0.59, 0.45 and 0.37 of the sequential
# time; the constants are the cautious side of that (0.62, 0.48, 0.40)
_GROUP_PER_THREAD = 0.8
_GROUP_SERIAL_SHARE = 0.15

# the fixed cost of the path in microseconds, warm: two parallel regions, the
# placement and the group loop (measured 41, 23 to 66 between the quartiles)
_GROUP_OVERHEAD_US = 50.0

# below this many values a group loop is not worth a parallel region; these
# operations cost ten to a hundred times the sum per value, so the floor sits
# below ``MT_MIN_VALUES``
GROUP_MT_MIN_VALUES = 20_000

# the ranges of the groups per thread, see ``group_chunk_count``
GROUP_MT_CHUNKS_PER_THREAD = 2


# --- the gather: one value copied per value, no state ---
#
# Memory bound, so the model of the chunked path fits it; the region pays from
# about the size of the warm chunked reductions.
GATHER_MT_MIN_VALUES = MT_MIN_VALUES


# --- the labelling: one table per chunk, the distinct values merged after ---
#
# The number of the groups is not known before the labelling, so the floor
# names the rows.  Warm, three and six threads pay from 30 000 to 50 000 rows,
# two reach the ``MT_MAX_RATIO`` margin from 75 000 to 100 000; the floor is
# the one of the reductions.
LABEL_MT_MIN_VALUES = MT_MIN_VALUES

# a chunk gives up where more than one in so many of its rows is a new value:
# the merge is sequential and costs what the distinct values cost.  With 8 the
# path won wherever it ran through, and a chunk that gave up cost 2% to 8%; 4
# lets the merge grow to the cost of the pass, 16 gives up on columns the
# threads would have halved.
LABEL_MT_NEW_VALUE_SHARE = 8


@njit_stable
def _parallel_parts(n_threads: int) -> float:
    """The number of the threads worth of work the parallel path gets done in."""
    return 1.0 + (n_threads - 1) * _GROUP_PER_THREAD


@njit_stable
def group_chunk_count(n_threads: int, n_groups: int) -> int:
    """The number of the ranges the groups are cut into.

    More than the threads: the ranges are the unit the balance is struck in,
    cut by the number of the values and not of the groups.  Never more than
    there are groups, and a single thread is not split at all.
    """
    if n_threads < 2:
        return 1
    return min(n_threads * GROUP_MT_CHUNKS_PER_THREAD, n_groups)


@njit_stable
def estimate_group_mt_ratio(n_groups: int, n_threads: int, n_values: int, ns_per_value: float) -> float:
    """The group-parallel path's estimated time as a multiple of the sequential one.

    ``ns_per_value`` is the *total* sequential cost per value, counting sort of
    the placement included - which is why bandwidth and groups do not enter the
    estimate again.  The parallel time keeps the unshareable share and divides
    the rest by the threads' worth of work; the fixed cost of the path is the *warm*
    one - the estimate is what the path is worth in a loop, the floors what a
    single call is worth.
    """
    seq_us = n_values * ns_per_value / 1e3
    par_us = seq_us * (_GROUP_SERIAL_SHARE + (1.0 - _GROUP_SERIAL_SHARE) / _parallel_parts(n_threads))
    return (par_us + _GROUP_OVERHEAD_US) / seq_us


@njit_stable
def should_use_group_mt(n_groups: int, n_threads: int, n_values: int, ns_per_value: float) -> bool:
    """Whether the loop over the groups of an operation is worth spreading.

    ``n_groups`` is not in the estimate (no per-group cost of its own) but
    gates the call.
    """
    if n_threads < 2:
        return False
    if n_values < GROUP_MT_MIN_VALUES or n_groups < 2:
        return False
    return estimate_group_mt_ratio(n_groups, n_threads, n_values, ns_per_value) <= MT_MAX_RATIO


@njit_stable
def chunk_count(n_threads: int, n_values: int) -> int:
    """The number of the chunks the data is split into.

    Several per thread (see ``MT_CHUNKS_PER_THREAD``).  Never more than there
    are values, and a single thread is not split at all - the result is the
    sequential kernel's, bit for bit.
    """
    if n_threads < 2:
        return 1
    chunks = n_threads * MT_CHUNKS_PER_THREAD
    return min(chunks, n_values)


@njit_stable
def estimate_thread_ratio(
    n_groups: int,
    threads: int,
    n_values: int,
    state_bytes: int,
    cache_size: int,
    cores: int,
) -> float:
    """The estimated time of the chunked path with ``threads`` threads, as a
    multiple of the sequential one.  Below 1 the parallel path is faster.

    ``state_bytes`` is the bytes of the state per group, ``cache_size`` the
    last-level cache and ``cores`` the physical cores.  The sequential path is
    not charged for its own state, and the estimate steps up where the states
    stop fitting the cache, as the measurements did.
    """
    data_bytes = max(n_values * _BYTES_PER_ELEMENT, 1.0)
    cores = max(1, cores)
    # the pass over the values: a share of a thread per thread, never more
    # than the cores - and no more than the memory delivers where the values
    # do not come out of the cache
    parallelism = min(1.0 + (max(threads, 1) - 1) * _PER_THREAD, float(cores))
    cached_bytes = _CACHED_DATA * cache_size
    if data_bytes > cached_bytes:
        peak = max(_PEAK_CORES, cores * _PEAK_CORES_PER_CORE)
        excess = cached_bytes / data_bytes
        parallelism = min(parallelism, max(peak, cores * excess * excess))
    # the states: one per thread
    states_bytes = float(threads) * n_groups * state_bytes
    if states_bytes <= _STATE_CACHE_SHARE * cache_size:
        ratio = 1.0 / parallelism + _STATE_TRAFFIC * states_bytes / data_bytes
    else:
        ratio = 1.0 / min(parallelism, _UNCACHED_PARALLELISM) + _UNCACHED_STATE_TRAFFIC * states_bytes / data_bytes
    sequential_us = max(n_values * _NS_PER_VALUE / 1e3, 1e-3)
    return ratio + (_REGION_US + _REGION_US_PER_THREAD * threads) / sequential_us


# the size of the last-level cache of a machine that does not name its
# caches, and of a caller that does not name the machine: 8 MiB, below the
# caches of the machines the model was fitted on (12 and 16 MiB).  A larger
# cache keeps more states in the cheap regime and lets more values count as
# cached, so the small guess is the cautious one - fewer threads, not more.
DEFAULT_CACHE_SIZE = 8 << 20


def cache_size_bytes() -> int:
    """The size of the last-level cache of the machine, in bytes.

    Read from the sysfs of the processor: the largest cache of level 3, the
    one the states of a kernel are measured against.  A machine that names
    none there is taken for ``DEFAULT_CACHE_SIZE``.
    """
    try:
        base = Path("/sys/devices/system/cpu/cpu0/cache")
        largest = 0
        for index in sorted(base.glob("index*")):
            try:
                level = int((index / "level").read_text().strip())
                size = (index / "size").read_text().strip()
            except (OSError, ValueError):
                continue
            if level != 3:
                continue
            # the size is named in kilobytes, or in megabytes on the bigger
            # ones ("32768K", "128M")
            unit = size[-1].upper()
            value = int(size[:-1]) if len(size) > 1 and unit in "KM" else int(size)
            if unit == "M":
                value *= 1024 * 1024
            elif unit == "K":
                value *= 1024
            largest = max(largest, value)
        if largest:
            return largest
    except OSError:
        pass
    return DEFAULT_CACHE_SIZE


class MachineLimits(NamedTuple):
    """What the cost model needs to know about the machine it runs on: the
    size of its last-level cache and the number of its physical cores.

    Both are handed into the call rather than baked into the compiled
    artifact - the cache of the compiles is the user-wide one, and a home
    shared between machines would serve the artifacts of the other.
    """

    cache_size: int
    physical_cores: int
    # the number of threads the parallel path uses, when it is not the model
    # that decides - zero leaves the decision to the model
    forced_threads: int = 0


@njit_stable
def mt_thread_plan(
    n_groups: int,
    n_threads: int,
    n_values: int,
    state_size: int,
    state_bytes: int,
    machine: MachineLimits,
) -> int:
    """The number of threads the parallel path should use; one means the
    sequential path, bit for bit.

    The candidates end at the physical cores (a thread sharing a core brought
    the cheap operations nothing).  The fewest threads within
    ``_THREAD_SLACK`` of the best ``estimate_thread_ratio`` are taken, and
    none that does not promise ``MT_MAX_RATIO`` itself.  ``state_size`` is
    not read: the bytes of the state say what it weighs.
    """
    if n_threads < 2:
        return 1
    if n_values < MT_MIN_VALUES:
        return 1
    if machine.forced_threads >= 2:
        # the caller asks for exactly so many threads - the benchmark of the
        # thread counts measures what a count does, and not what the model
        # decides about it
        return min(machine.forced_threads, n_threads)
    top = min(n_threads, machine.physical_cores)
    if top < 2:
        return 1
    best_ratio = 1.0
    for threads in range(2, top + 1):
        ratio = estimate_thread_ratio(
            n_groups, threads, n_values, state_bytes, machine.cache_size, machine.physical_cores
        )
        best_ratio = min(best_ratio, ratio)
    if best_ratio > MT_MAX_RATIO:
        return 1
    for threads in range(2, top + 1):
        ratio = estimate_thread_ratio(
            n_groups, threads, n_values, state_bytes, machine.cache_size, machine.physical_cores
        )
        # close to the best, and within the margin by itself
        if ratio <= min(best_ratio * (1.0 + _THREAD_SLACK), MT_MAX_RATIO):
            return threads
    return 1


@njit_stable
def estimate_mt_ratio(n_groups: int, n_threads: int, n_values: int, state_size: int = 1) -> float:
    """The estimated time of the parallel path with ``n_threads`` threads as a
    multiple of the sequential one, for a caller that knows neither the bytes
    of its state nor the machine: ``state_size`` counts the state arrays of
    eight bytes a group, the cache is the default one, and the threads are
    taken for cores.  The gather asks it without a state at all."""
    return estimate_thread_ratio(n_groups, n_threads, n_values, state_size * 8, DEFAULT_CACHE_SIZE, n_threads)


# --- the machine, for the number of threads ---

_physical_cores: int | None = None


def mt_thread_count() -> int:
    """The most threads a parallel path may use: the pool of numba, capped
    to ``TEAM_LIMIT`` unless the caller set the pool by hand
    (``is_pool_set_by_hand``) or forced a count (``forced_threads``).

    The pool is read per call (``NUMBA_NUM_THREADS`` at start,
    ``numba.set_num_threads`` later).  A region runs with every thread of its
    pool, and a team of all the hardware threads waits for whatever else runs
    (measured up to 160 times the sequential time with one busy process, a
    team of the cores 0.4 to 0.9 times), so every parallel call narrows the
    pool to its threads (``run_in_team``).  One thread means the sequential
    path, bit for bit.
    """
    pool = int(nb.get_num_threads())
    if MACHINE.forced_threads >= 2:
        return max(1, min(pool, MACHINE.forced_threads))
    if is_pool_set_by_hand(pool):
        return max(1, pool)
    return max(1, min(pool, TEAM_LIMIT))


def team_limit(cores: int, hardware_threads: int) -> int:
    """The most threads a parallel call takes by itself: the cores, minus a
    quarter of the hardware threads, one at least.

    A region waits for its slowest thread and hands its chunks out once; what
    gets a thread past a busy cpu is the scheduler, where a cpu is free (on
    six cpus with one busy, a region of 0.4 ms took 6 ms in one call of ten
    with a team of six, and was not held up with four).
    """
    spare = (hardware_threads + 3) // 4  # the quarter, rounded up
    return max(1, min(cores, hardware_threads - spare))


def is_pool_set_by_hand(pool: int) -> bool:
    """Whether the size of the pool of numba is a choice of the caller, and
    not the hardware threads of the machine numba starts with.

    A pool that ``numba.set_num_threads`` made smaller than the one of the
    start is one, and so is a pool whose size ``NUMBA_NUM_THREADS`` names in
    the environment.  A pool set to exactly the size of the start cannot be
    told from one nobody set - the variable says it where that is meant.
    """
    # the pool numba starts with: the name is set when its configuration is read
    start = int(getattr(nb.config, "NUMBA_NUM_THREADS", pool))
    return pool != start or "NUMBA_NUM_THREADS" in os.environ


def machine_limits() -> MachineLimits:
    """The limits of the machine for the call at hand: a pool set by hand
    that is wider than the physical cores counts as the cores."""
    machine = MACHINE
    if machine.forced_threads >= 2:
        return machine
    pool = int(nb.get_num_threads())
    if pool > machine.physical_cores and is_pool_set_by_hand(pool):
        return machine._replace(physical_cores=pool)
    return machine


def run_in_team(threads: int, call: Callable[..., TResult], *args: Any) -> TResult:
    """The answer of a parallel kernel called with the pool of numba narrowed
    to ``threads``, and widened again after it, also where it raises.  Done
    here and not in the kernels: the pool setting in compiled code is a
    dynamic global, which keeps it out of the on-disk cache.
    """
    pool = nb.get_num_threads()
    if threads >= pool:
        return call(*args)
    nb.set_num_threads(max(threads, 1))
    try:
        return call(*args)
    finally:
        nb.set_num_threads(pool)


def count_cores(cpuinfo: Iterable[str], allowed: Collection[int]) -> int:
    """The physical cores among the processors the process may run on, as the
    lines of ``/proc/cpuinfo`` name them - zero where they name none.

    A processor is a hardware thread; the ones that share a core share its
    ``physical id`` and ``core id``.  The processors outside ``allowed`` are
    left out with all the lines that belong to them.
    """
    cores: set[tuple[str, str]] = set()
    physical_id = ""
    is_allowed = False
    for line in cpuinfo:
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "processor":
            physical_id = ""
            try:
                is_allowed = int(value) in allowed
            except ValueError:
                is_allowed = False
        elif not is_allowed:
            continue
        elif key == "physical id":
            physical_id = value
        elif key == "core id":
            cores.add((physical_id, value))
    return len(cores)


def guess_cores(hardware_threads: int) -> int:
    """The physical cores of a machine that names its hardware threads only:
    half of them.  Where every core has two threads that is the number, and
    where the cores have one it is the cautious guess - fewer threads, not
    more."""
    return max(1, hardware_threads // 2)


def physical_core_count() -> int:
    """The number of physical cores the process may run on, read once from
    ``/proc/cpuinfo``; ``guess_cores`` where it names none.  Hardware threads
    sharing a core count once: they brought between nothing and a third of a
    core.
    """
    global _physical_cores
    if _physical_cores is not None:
        return _physical_cores

    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:  # not on linux
        _physical_cores = guess_cores(os.cpu_count() or 1)
        return _physical_cores

    try:
        with open("/proc/cpuinfo") as info:
            cores = count_cores(info, allowed)
    except OSError:
        cores = 0

    _physical_cores = cores or guess_cores(len(allowed))
    return _physical_cores


# the properties of the machine the process runs on, as the model needs them
MACHINE = MachineLimits(cache_size_bytes(), physical_core_count(), 0)


@contextlib.contextmanager
def forced_threads(threads: int) -> Iterator[None]:
    """Make the parallel path use exactly so many threads instead of the
    model's count, for the benchmark of the thread counts."""
    global MACHINE
    before = MACHINE
    MACHINE = before._replace(forced_threads=threads)
    try:
        yield
    finally:
        MACHINE = before


def logical_core_count() -> int:
    """The number of hardware threads the process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on linux
        return os.cpu_count() or 1


# the most threads a call takes of a pool nobody chose - see ``team_limit``
TEAM_LIMIT = team_limit(physical_core_count(), logical_core_count())
