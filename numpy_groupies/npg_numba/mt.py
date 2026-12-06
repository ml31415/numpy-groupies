"""The decision whether a kernel runs multithreaded.

The cost model is fitted to measurements of the sum kernel on the machine of
``docs/benchmarks.md`` (AMD EPYC, OpenMP); the constants are deliberately on
the pessimistic side - scaled down (the bandwidth) and up (the group costs) -
so the model errs towards the sequential path, and the ``MT_MAX_RATIO`` margin
adds to that.  The times are in microseconds, the constants in nanoseconds or
bytes per second::

    sequential:  n_values * bytes / BW(n_values, 1)  +  n_groups * cg_seq
    parallel:    n_values * bytes / BW(n_values, n_threads)
                 +  n_groups * cg_mt  +  n_threads * n_groups * c_part
                 +  overhead

The bandwidth saturates at the machine, not at the number of threads: a core
delivers its share and the machine about twice that - the model divides by the
bandwidth the threads use together, not by the thread count.  The parallel path
pays twice for the groups (the partial matrix and its fold), which is why the
group count enters the decision at all.  Nothing is measured at run time.
"""

import contextlib
import os
from pathlib import Path
from typing import Any, NamedTuple

import numba as nb

from numpy_groupies.npg_numba.jit import njit_stable

# --- the fitted constants, on the pessimistic side ---
_BYTES_PER_ELEMENT = 16.0  # a float64 value and an int64 index
_CORE_BYTES_PER_S = 2.003e10  # what one core delivers at a working set of 1 MB
_CORE_BYTES_PER_DECADE = -0.04499  # and how that depends on the working set
_PEAK_CORES = 2  # the peak of the machine, in cores
_CG_SEQ = 1.2286  # nanoseconds per group, sequential
_CG_MT = 7.8473  # nanoseconds per group, parallel
_C_PART = 0.16679  # nanoseconds per element of the partial matrix

# the fixed cost of the parallel path, measured directly (an empty prange
# loop costs a few microseconds)
#
# The cost of the region is the cost of waking the pool's threads up - the
# threading layer of numba (OpenMP by default) spins them for a moment after a
# region and sleeps them afterwards (the pause in the milliseconds): an empty
# region costs a few microseconds with the threads awake and orders of
# magnitude more with them asleep.  That cost decides whether a parallel path
# is worth it at all - the reason the thresholds of this module are measured
# and not guessed.  The floors below are fitted on the *warm* cost of a
# workload called in a loop; the cold cost (first call, pool asleep) is many
# times the warm one and paid once - a floor fitted on it would keep such
# workloads out of the parallel path for good.
_OVERHEAD_US = 5.0

# below this many values the parallel path cannot pay for itself, whatever the
# number of groups: its fixed cost alone is a few percent of the sequential time
MT_MIN_VALUES = 100_000

# the parallel path must be this much faster before it is used - the margin
# absorbs the error of model and measurement, in the conservative direction
MT_MAX_RATIO = 0.8

# several chunks per thread: the pool's threads take the chunks from a queue,
# so a busy core delays its own chunk and not the whole call - one chunk per
# thread would wait for the slowest core (measured: one slow chunk held up a
# call by more than all its other chunks together were worth).  The states are
# one per thread, written by that thread alone - no lock needed, and that is
# the memory ``should_use_mt`` counts as the partial matrix.  A pool thread's
# own id is bounded by the thread count of the pool.
MT_CHUNKS_PER_THREAD = 2


# --- the operations that parallelize over the GROUPS instead of the values ---
#
# The order statistics (median, quantile, sort, distinct count) cannot be
# reduced in chunks: a group's values have to be together where they are
# worked on.  The counting sort that places the values runs over the threads
# where a counter per group and thread is small beside the values (see
# ``specials._place_values_mt``) and single threaded otherwise, and the group
# loop - the expensive part - is cut into ranges of one thread per group:
# nothing folded, no partial matrix, the sequential result bit for bit.  That shape is not the one the constants above were fitted on, so it is
# not described by ``should_use_mt`` but by ``should_use_group_mt`` below.

# what one thread beyond the first brings to these operations and the share of
# them the parallel path cannot take, measured on the benchmarks machine with
# two, three and four threads (median, quantile, topk, sort, nunique and mode
# over half a million and two million values): the parallel path took 0.59,
# 0.45 and 0.37 of the sequential time, which a share of 0.14 and 0.92 of a
# thread describe.  The constants are the cautious side of that - 0.62, 0.48
# and 0.40 - so the gate keeps a call sequential rather too long than too
# short.  The loops do arithmetic on the values, not memory work, so they do
# not run into the bandwidth the model above is built around.
#
# The share is small because the counting sort of the placement runs over the
# threads as well (``specials._place_values_mt``).  Where it does not - more
# groups than a counter per group and thread is worth, and the callable of
# the caller - the placement is a larger share than the constant says, and
# the group loop behind it costs enough for the path to pay all the same.
_GROUP_PER_THREAD = 0.8
_GROUP_SERIAL_SHARE = 0.15

# the fixed cost of the path in microseconds, warm: two parallel regions - the
# placement and the group loop - and the counters and the ranges they are
# handed.  The calls of 20 000 and 50 000 values lay 41 microseconds above
# what their size alone would cost (23 to 66 between the quartiles).
_GROUP_OVERHEAD_US = 50.0

# below this many values a group loop is not worth a parallel region.  These
# operations cost orders of magnitude more per value than the sum kernel, so
# the same overhead of a few microseconds is a far smaller share of their time:
# the measured break even sits far below ``MT_MIN_VALUES``, which would keep
# them single threaded long past the point where the region pays handsomely.
# Fitted on the *warm* cost of the path (see ``_GROUP_OVERHEAD_US``); the cold one
# puts the break even higher, and the floor is the conservative side of both.
GROUP_MT_MIN_VALUES = 20_000


GROUP_MT_CHUNKS_PER_THREAD = 2


# --- the gather, which copies one value per value and holds no state ---
#
# The gather has no groups and no state: every value writes its own position,
# the value loop is cut into chunks and the threads copy into their own - the
# sequential result bit for bit.  Memory bound, so the model above fits it
# (bandwidth plus the fixed cost of the region; the partial matrix drops out).
# Measured with ``python -m numpy_groupies.benchmarks.mt``, threads asleep (a
# single call) and awake (a workload in a loop): the region pays for itself
# from about the size of the warm chunked reductions, a few times above it
# cold - hence the same floor, whose one-off waking price a looping workload
# pays back after a few calls.
GATHER_MT_MIN_VALUES = MT_MIN_VALUES


# --- the labelling, which hashes every value and merges the distinct ones ---
#
# The labelling cuts the rows into one chunk per thread; every chunk is
# labelled with a table of its own, the distinct values of the chunks are
# merged sequentially and the labels renumbered in the chunks again - the
# labels of the sequential pass bit for bit.  Neither the bandwidth model nor
# the group loop describes that: the number of the groups is not known before
# the values are labelled, so the floor names the rows and the chunks find out
# about the groups themselves.
#
# Measured warm on the machine of ``docs/benchmarks.md`` - six threads on three
# cores - with int64 keys, parallel against sequential: three and six threads
# pay from 30 000 to 50 000 rows (0.55 and 0.44 of the sequential time at
# 50 000), two threads reach the ``MT_MAX_RATIO`` margin from 75 000 to 100 000
# (0.72 at 100 000).  The floor is the conservative side of that, and the floor
# of the reductions.  Cold - the pool asleep - the region costs milliseconds
# and breaks even at half a million rows, which a floor fitted on it would
# hold against every workload that calls in a loop (see ``_OVERHEAD_US``).
LABEL_MT_MIN_VALUES = MT_MIN_VALUES

# a chunk gives up where more than one in so many of its rows is a new value.
# The merge of the chunks is sequential and costs what their distinct values
# cost, so the parallel path pays while those are few: with a share of 8 it
# won wherever it ran through (0.26 to 0.58 of the sequential time with three
# and six threads) and the chunks that gave up cost 2% to 8% on top of the
# sequential pass they left the work to - up to 30% with two threads, whose
# chunks are half of the rows.  A share of 4 lets the merge grow to the cost
# of the pass, a share of 16 gives up on columns the threads would have halved
# (500 000 rows in 10 000 groups).
LABEL_MT_NEW_VALUE_SHARE = 8


@njit_stable
def _parallel_parts(n_threads: int) -> float:
    """The number of the threads worth of work the parallel path gets done in."""
    return 1.0 + (n_threads - 1) * _GROUP_PER_THREAD


@njit_stable
def group_chunk_count(n_threads: int, n_groups: int) -> int:
    """The number of the ranges the groups are cut into.

    More than the threads, for the same two reasons the reduction chunks have:
    a busy core delays its own range and not the whole call, and the ranges are
    the unit the balance is struck in.  Never more than there are groups, and
    a single thread is not split at all.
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

    The arguments of ``should_use_mt`` plus ``ns_per_value``; ``n_groups`` is
    not in the estimate (no per-group cost of its own) but gates the call.
    """
    if n_threads < 2:
        return False
    if n_values < GROUP_MT_MIN_VALUES or n_groups < 2:
        return False
    return estimate_group_mt_ratio(n_groups, n_threads, n_values, ns_per_value) <= MT_MAX_RATIO


@njit_stable
def chunk_count(n_threads: int, n_values: int) -> int:
    """The number of the chunks the data is split into.

    Several per thread, so a busy core delays its own chunk and not the whole
    call.  Never more than there are values, and a single thread is not split
    at all - the result is the sequential kernel's, bit for bit.
    """
    if n_threads < 2:
        return 1
    chunks = n_threads * MT_CHUNKS_PER_THREAD
    return min(chunks, n_values)


@njit_stable
def _bandwidth_bytes_per_s(n_values: int, n_threads: int) -> float:
    """The bandwidth the threads use together for a working set of the given size:
    a core delivers its share, the machine about twice that, and the threads
    beyond the second bring little."""
    megabytes: float = max(n_values * _BYTES_PER_ELEMENT / 1024 / 1024, 1e-6)
    core: float = max(0.5e9, _CORE_BYTES_PER_S * megabytes**_CORE_BYTES_PER_DECADE)
    return core * min(n_threads, _PEAK_CORES)


@njit_stable
def estimate_seq_time_us(n_groups: int, n_values: int) -> float:
    """The estimated time of the sequential path, in microseconds."""
    data_us = n_values * _BYTES_PER_ELEMENT / _bandwidth_bytes_per_s(n_values, 1) * 1e6
    return data_us + n_groups * _CG_SEQ / 1e3


@njit_stable
def estimate_mt_time_us(n_groups: int, n_threads: int, n_values: int, state_size: int = 1) -> float:
    """The estimated time of the parallel path, in microseconds.

    The data arrives at the threads' joint bandwidth; the per-group cost of
    filling and folding the states scales with ``state_size``, the number of
    the state arrays against the two of the sum kernel.
    """
    data_us = n_values * _BYTES_PER_ELEMENT / _bandwidth_bytes_per_s(n_values, n_threads) * 1e6
    # the states are one per thread, and the threads are the ones of the pool
    partials_us = n_threads * n_groups * _C_PART * state_size / 1e3
    return data_us + n_groups * _CG_MT * state_size / 1e3 + partials_us + _OVERHEAD_US


@njit_stable
def estimate_mt_ratio(n_groups: int, n_threads: int, n_values: int, state_size: int = 1) -> float:
    """The estimated time of the parallel path as a multiple of the sequential
    one.  Below 1 means the parallel path is faster; 1 means they are equal."""
    return estimate_mt_time_us(n_groups, n_threads, n_values, state_size) / estimate_seq_time_us(n_groups, n_values)


# the size of the last-level cache of a machine that does not name its
# caches: 32 MiB, the size of the machine the model was fitted on - a state
# that fits into it is treated as resident, so the parallel path is refused
# where the machine might have the room for it
DEFAULT_CACHE_SIZE = 32 << 20


def cache_size_bytes() -> int:
    """The size of the last-level cache of the machine, in bytes.

    Read from the sysfs of the processor - the cache levels are named there,
    and the last-level one is the cache the state of a kernel lives in.  The
    limit of the model depends on it, so it is read from the machine rather
    than assumed: the number the model was fitted with belongs to the machine
    of the fit, while the state of a kernel is measured against the cache of
    the machine it runs on - a machine with a large cache holds the state
    where another one does not.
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


# the size of the last-level cache of the machine the process runs on - the
# model measures the state of a kernel against it
CACHE_SIZE = cache_size_bytes()


@njit_stable
def is_dram_bound(n_groups: int, n_threads: int, n_values: int, state_bytes: int, cache_limit: int) -> bool:
    """Whether the sequential state of a kernel misses the last-level cache
    itself, so the cache-residency argument against the parallel path is
    gone.  The count is the sequential state, not the duplicated one of the
    parallel path - the two regimes meet where the state outgrows the cache
    for one thread already.

    Past the cache the duplicated states of the parallel path add no cache
    pressure of their own, the fold is a streaming pass, and the threads hide
    the latency of the scatter the sequential loop waits on alone (measured
    on the sum, a hundred million values in ten million groups: the parallel
    path one and a half times the sequential speed - while at a tenth of the
    groups, where the sequential state still fits the cache, the parallel
    path measured half again slower).  Below the limit the ratio decides,
    above it the cache no longer does.

    ``state_bytes`` is the bytes the state of the kernel holds per group,
    measured from the state itself: the count of the arrays of the state
    would say nothing about the size of it - a float32 state is half the
    size of a float64 one, a complex one twice, and the row of four numbers
    of the dispersion four times the array of its own.

    ``cache_limit`` is the size of the last-level cache of the machine, in
    bytes, handed in by the caller: it is a property of the machine, and a
    value that differs from one machine to the next must not be baked into
    the compiled artifact - the cache of the compiles is the user-wide one,
    and a home shared between machines would serve the artifacts of the
    other."""
    if n_threads < 2:
        return False
    if n_values < MT_MIN_VALUES:
        return False
    return n_groups * state_bytes > cache_limit


@njit_stable
def threads_that_fit(n_groups: int, state_bytes: int, cache_size: int) -> int:
    """The number of threads whose states fit in the cache of the machine.

    Every thread of the parallel path holds a state of its own, so the
    states of the threads together are as many times the state of a kernel
    as there are threads.
    """
    if n_groups <= 0 or state_bytes <= 0:
        return 1
    per_thread = n_groups * state_bytes
    return max(1, cache_size // per_thread)


@njit_stable
def mt_thread_plan(
    n_groups: int,
    n_threads: int,
    n_values: int,
    state_size: int,
    state_bytes: int,
    machine: MachineLimits,
) -> int:
    """The number of threads the parallel path should use - one means the
    sequential path, whose result is the parallel one's bit for bit.

    The candidates are the physical cores of the machine: the threads of the
    pool beyond them share a core with another thread, and such a thread
    brings no bandwidth of its own - the caches and the bus of the core are
    shared with the thread beside it - but it holds a state of its own and
    the traffic of it.  Measured on the sum: at ten million values in a
    million groups two threads at 17ms against six at 40ms, at a hundred
    million values in a million groups two at 131ms against six at 159ms.

    Over the candidates the model of the per-group costs decides: the
    bandwidth grows with the threads, the traffic of the states and of their
    fold with them as well, and the best of them is the one that wins.

    Where the state of the kernel does not fit the cache of the machine, not
    even for two threads, the arithmetic turns around: the duplicated states
    add no cache pressure of their own any more, the fold is a streaming
    pass, and the threads hide the latency of the scatter the sequential
    loop waits on alone.  There the cores of the machine are used.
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
    if threads_that_fit(n_groups, state_bytes, machine.cache_size) < 2:
        # the state does not fit the cache: past it the arithmetic turns
        # around, and the cores of the machine are used
        return top
    best = 1
    best_ratio = 1.0
    for threads in range(2, top + 1):
        ratio = estimate_mt_ratio(n_groups, threads, n_values, state_size)
        if ratio < best_ratio:
            best_ratio = ratio
            best = threads
    if best_ratio <= MT_MAX_RATIO:
        return best
    return 1


@njit_stable
def should_use_mt(
    n_groups: int,
    n_threads: int,
    n_values: int,
    state_size: int = 1,
    state_bytes: int = 8,
    cache_limit: int = DEFAULT_CACHE_SIZE,
) -> bool:
    """Whether the multithreaded variant of a kernel is worth using.

    ``n_values`` is the input length, not the ``size`` argument of ``aggregate``
    (that one is the number of groups); ``state_size`` counts the state arrays
    against the two of the sum kernel.  False whenever the parallel path could
    be slower - too few values, or no clear gain promised.

    ``state_bytes`` is the bytes the state of the kernel holds per group,
    ``cache_limit`` the size of the last-level cache of the machine - see
    ``is_dram_bound``.
    """
    if n_threads < 2:
        return False
    if n_values < MT_MIN_VALUES:
        return False
    if is_dram_bound(n_groups, n_threads, n_values, state_bytes, cache_limit):
        # the state of even the sequential path sits in the DRAM: the cache
        # economics the ratio below is built on do not apply, and the
        # duplicated states cost the streaming fold alone
        return True
    return estimate_mt_ratio(n_groups, n_threads, n_values, state_size) <= MT_MAX_RATIO


# --- the machine, for the number of threads ---

_physical_cores: int | None = None


def mt_thread_count() -> int:
    """The number of the threads the parallel path uses.

    The pool size of numba - ``NUMBA_NUM_THREADS`` at process start,
    ``numba.set_num_threads`` at any time - read per call, since a number
    captured at the import would go stale.  One thread means the sequential
    path, with its result bit for bit.
    """
    return nb.get_num_threads()


def physical_core_count() -> int:
    """The number of physical cores the process may run on.

    Hardware threads sharing a core are counted once - measured, they brought
    between nothing and a third of a core, and where they brought nothing they
    cost up to 40% of the bandwidth.  A wrong VM topology yields a guess, but
    in the safe direction: fewer threads, not more.  Read once and kept; the
    file behind it does not change while the process runs.
    """
    global _physical_cores
    if _physical_cores is not None:
        return _physical_cores

    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:  # not on linux
        _physical_cores = os.cpu_count() or 1
        return _physical_cores

    cores: set[tuple[str, str]] = set()
    physical_id = core_id = ""
    try:
        with open("/proc/cpuinfo") as info:
            for line in info:
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                if key == "processor":
                    if int(value) not in allowed:
                        physical_id = core_id = ""
                        continue
                elif key == "physical id":
                    physical_id = value
                elif key == "core id":
                    core_id = value
                    cores.add((physical_id, core_id))
    except OSError:
        cores = set()

    _physical_cores = len(cores) or len(allowed)
    return _physical_cores


# the properties of the machine the process runs on, as the model needs them
MACHINE = MachineLimits(cache_size_bytes(), physical_core_count(), 0)


@contextlib.contextmanager
def forced_threads(threads: int) -> Any:
    """Make the parallel path use exactly so many threads, and not what the
    model decides about it.

    The benchmark of the thread counts measures what a number of threads does
    - and not the number the model would pick for the case at hand.  The
    decision of the model is the subject of another table.
    """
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
