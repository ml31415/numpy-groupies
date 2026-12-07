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
"""

import contextlib
import os
from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import numba as nb

from numpy_groupies.npg_numba.jit import njit_stable

TResult = TypeVar("TResult")

# --- the model of the chunked path ---
#
# Fitted on forced thread counts - 1, 2, 3, 4, 6, 8 and 12 threads in turns,
# eight operations, 100 000 to 100 million values in 10 to 10 million groups -
# on an AMD Ryzen 5 3600X (6 cores, 12 threads, 2 x 16 MB last-level cache)
# and an Intel Core i7-8700 (6 cores, 12 threads, 12 MB), and checked against
# an AMD EPYC with three cores.  The cheap operations (sum, len, min) decide:
# for them the state weighs most against the pass over the values, so what
# pays for them pays for the others.
_BYTES_PER_ELEMENT = 16.0  # a float64 value and an int64 index

# what a thread beyond the first adds to the pass over the values, as a share
# of a thread.  Where the state is small 2, 3, 4 and 6 threads took 0.50, 0.35,
# 0.27 and 0.19 of the sequential time - a share of 0.85 to 1.0; the constant
# is below that.
_PER_THREAD = 0.8

# the bandwidth of the memory, in cores: values that do not fit the caches of
# the machine arrive no faster than the memory delivers them.  On the two
# machines of six cores and two memory channels ten million values of a cheap
# operation reached 1.5 to 2.6 times the sequential speed (the sum 1.5, the
# min 2.4, the len 2.6) with three or four threads, and no more with six or
# twelve.  A machine of many cores has more channels: sixteen cores of an AMD
# EPYC 9655P (twelve channels, the machine shared with others) reached 7 to 8
# times with sixteen threads, 5 with eight and 3.7 with four.  So the
# bandwidth is taken to grow with the cores, a third of a core per core -
# the six cores at their two, the sixteen below what they reached - and no
# less than two.  Beyond sixteen cores that share is not measured.
#
# The caches of the machine are more than the one the model is handed (a
# last-level cache per group of cores, the caches of the cores themselves),
# so the limit sets in past ``_CACHED_DATA`` times that one and falls to the
# bandwidth with the square of what the values exceed it by: two million
# values on 32 MB of cache still scaled with the cores, ten million did not.
_PEAK_CORES = 2.0
_PEAK_CORES_PER_CORE = 1.0 / 3.0
_CACHED_DATA = 2.0

# what a byte of state costs against a byte of data, for every thread: its
# cells are set, scattered into and folded.  Measured at 1.0 to 1.6 where the
# states of the threads fit the cache together (100 000 groups, 2 to 12
# threads); most of the cases lay below the constant.
_STATE_TRAFFIC = 1.5

# the share of the cache the states of the threads may take and still count as
# cached: the values pass through the same cache, and so does whatever else
# runs.  States of 27 MB in a cache of 32 MB took 0.58 to 0.79 of the
# sequential time on a quiet machine and 1.44 with a core of it busy.
_STATE_CACHE_SHARE = 0.5

# past the cache every scatter of every thread misses it, as the scatter of
# the sequential path does already when its one state is that large: the
# threads then gain what the memory lets them, and each state costs its
# passes.  Three threads were never better than two there and six worse than
# one alone, so the parallelism ends at two.  And two are worth it only where
# the values are many times the states: with ten values a group they took
# 0.62 to 0.93 of the sequential time on a quiet machine and 1.2 to 1.4 with
# a core of it busy, with a hundred values a group 0.53 to 0.98.  The traffic
# is set so that the first stays sequential and the second does not.
_UNCACHED_PARALLELISM = 1.6
_UNCACHED_STATE_TRAFFIC = 2.0

# what a value of the cheapest operation costs sequentially, in nanoseconds -
# the fixed cost of the region is weighed against it, so a small call of any
# operation is kept sequential at least as long as the cheapest would be
_NS_PER_VALUE = 0.6

# a thread count within this share of the best one is as good as the best:
# the fewest threads that reach it are taken
_THREAD_SLACK = 0.07


# the fixed cost of a chunked region and what every thread of it adds, warm:
# 100 000 values in ten groups lay 13 to 16 microseconds above their share of
# the sequential time with 2 to 6 threads, 27 with 12.
#
# The cost of a region is the cost of waking the threads of the pool up - the
# threading layer of numba (OpenMP by default) spins them for a moment after a
# region and sleeps them afterwards (the pause in the milliseconds): a region
# costs microseconds with the threads awake and orders of magnitude more with
# them asleep.  The constants and the floors of this module are fitted on the
# *warm* cost of a workload called in a loop; the cold cost (first call, pool
# asleep) is many times the warm one and paid once - a floor fitted on it
# would keep such workloads out of the parallel path for good.
_REGION_US = 10.0
_REGION_US_PER_THREAD = 2.0

# below this many values the parallel path cannot pay for itself, whatever the
# number of groups: its fixed cost alone is a few percent of the sequential time
MT_MIN_VALUES = 100_000

# the parallel path must be this much faster before it is used - the margin
# absorbs the error of model and measurement, in the conservative direction
MT_MAX_RATIO = 0.8

# the chunks of the gather per thread.  The reductions take one chunk and one
# state per thread of their plan.  More chunks than threads were meant to let
# the threads that are done take the chunks of a core that is busy elsewhere -
# the threading layer of numba hands the chunks of a region out once, each
# thread its share, and none takes over another's (measured with OpenMP, with
# two to thirty-two chunks a thread, and with ``numba.set_parallel_chunksize``
# as well).  What keeps a call from waiting for a busy core is a team that
# does not need every cpu, see ``team_limit``; the two here are kept as they
# were, they cost the gather nothing.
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
# hold against every workload that calls in a loop (see ``_REGION_US``).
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

    More than the threads: the ranges are the unit the balance is struck in,
    cut by the number of the values and not of the groups.  They do not
    protect the call from a core that is busy elsewhere - every thread keeps
    the ranges it was handed, see ``team_limit`` for what does.  Never more
    than there are groups, and a single thread is not split at all.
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

    ``state_bytes`` is the bytes the state of the kernel holds per group,
    ``cache_size`` the last-level cache of the machine and ``cores`` the
    number of its physical cores - see the constants of the module for what
    the three terms are and where they were measured.

    The sequential path is not charged for its own state: where that one
    misses the cache already, the parallel path looks worse here than it is.
    And the states either fit the cache or do not - the estimate steps up
    where they stop fitting, as the measurements did.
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

    The candidates end at the physical cores of the machine.  A thread beyond
    them shares a core with another one: it brought the cheap operations
    nothing (12 threads against 6 on six cores: between 0.85 and 1.4 times
    the time), and a team of all the hardware threads has no core left for
    anything else that runs - with one other process busy on the machine such
    a team took up to 160 times the *sequential* time, where a team of the
    physical cores was not held up.

    Over the candidates ``estimate_thread_ratio`` decides, and the fewest
    threads within ``_THREAD_SLACK`` of the best estimate are taken: a thread
    that brings little is memory, bandwidth and a core that are better left
    alone.  No count is taken that does not promise ``MT_MAX_RATIO`` itself,
    and where none does the call stays sequential.

    ``state_size`` is not asked - the bytes of the state say what it weighs -
    and stays in the signature of the callers.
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


@njit_stable
def should_use_mt(
    n_groups: int,
    n_threads: int,
    n_values: int,
    state_size: int = 1,
    state_bytes: int = 8,
    cache_limit: int = DEFAULT_CACHE_SIZE,
) -> bool:
    """Whether the multithreaded variant of a kernel is worth using with up
    to ``n_threads`` threads on as many cores.

    ``n_values`` is the input length, not the ``size`` argument of ``aggregate``
    (that one is the number of groups).  False whenever the parallel path could
    be slower - too few values, or no clear gain promised.  ``state_bytes`` is
    the bytes the state of the kernel holds per group - a caller that does not
    name them is taken for ``state_size`` arrays of eight bytes - and
    ``cache_limit`` the size of the last-level cache of the machine.
    """
    weight = max(state_bytes, state_size * 8)
    return (
        mt_thread_plan(n_groups, n_threads, n_values, state_size, weight, MachineLimits(cache_limit, n_threads, 0)) > 1
    )


# --- the machine, for the number of threads ---

_physical_cores: int | None = None


def mt_thread_count() -> int:
    """The most threads a parallel path may use: the threads of the pool of
    numba, and no more than the physical cores of the machine.

    The pool - ``NUMBA_NUM_THREADS`` at process start,
    ``numba.set_num_threads`` at any time - is read per call, since a number
    captured at the import would go stale.  One thread means the sequential
    path, with its result bit for bit.

    The pool of numba is as large as the hardware threads of the machine, and
    a parallel region runs with all the threads of its pool, whether the
    region has work for them or not: the ones without work wait in a spin
    for the others.  A team of all the hardware threads leaves no core for
    anything else, and whatever else runs takes one away from a thread the
    team waits for - measured with one other busy process on a machine of
    six cores and twelve threads, a team of twelve took up to 160 times the
    sequential time over 100 000 values and still 1.7 times over ten million,
    whether two of its threads had work or six; a team of six took 0.4 to 0.9
    times.  So no path asks for more than the physical
    cores by itself, and every parallel call of the package narrows the pool to the
    threads it asks for, for as long as it runs (``run_in_team``).

    The limit is for the pool nobody chose.  A caller who sets the size of the
    pool by hand (``is_pool_set_by_hand``) gets the threads asked for, the
    hardware threads beyond the cores included - within them the plan still
    takes the fewest that come close to the best.  ``forced_threads`` goes
    further and sets the count itself: its caller measures what a number of
    threads does.

    Not every call is narrowed to the threads that work.  The chunked path
    plans its threads from the number of the groups; where the caller names
    the size of the output, that is known before the call and the team is the
    plan.  Where the indices have to be scanned for it, the team is the
    threads the driver may plan with, and the ones it does not use wait.
    """
    pool = int(nb.get_num_threads())
    if MACHINE.forced_threads >= 2:
        return max(1, min(pool, MACHINE.forced_threads))
    if is_pool_set_by_hand(pool):
        return max(1, pool)
    return max(1, min(pool, TEAM_LIMIT))


def team_limit(cores: int, hardware_threads: int) -> int:
    """The most threads a parallel call takes by itself on a machine of so
    many physical cores and hardware threads: the cores, and never all the
    hardware threads - a quarter of them stays free, one at least.

    A parallel region waits for its slowest thread, and the chunks of a region
    are handed out once: no thread takes over the chunk of one that another
    process keeps from its cpu (measured - not with more chunks than threads
    either, and not with ``numba.set_parallel_chunksize``).  What gets a
    thread past a busy cpu is the scheduler, which moves it to a free one -
    where there is one.  A team that needs every cpu stalls for a time slice
    whenever something else runs: on six cpus with one of them busy a region
    of 0.4 ms took 6 ms in one call of ten with a team of six, 3.4 ms in one
    of a hundred with five, and was not held up with four; with two cpus busy
    five stalled in one call of ten and four in one of a hundred.

    Where every core has a second hardware thread the cores leave half of the
    cpus free already.  The quarter is for the machines where the cores are
    all the cpus there are: ``hardware_threads - ceil(hardware_threads / 4)`` -
    on a large machine more than one cpu is busy more often, and a single
    free one of thirty-two would be none.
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
    """The limits of the machine for the call at hand.

    A pool the caller set by hand is taken at its word: where it is wider
    than the physical cores, its threads are the cores the model plans with.
    Nothing was measured that would say such a team is a good one - the
    caller who asks for it knows the machine, or finds out.
    """
    machine = MACHINE
    if machine.forced_threads >= 2:
        return machine
    pool = int(nb.get_num_threads())
    if pool > machine.physical_cores and is_pool_set_by_hand(pool):
        return machine._replace(physical_cores=pool)
    return machine


def run_in_team(threads: int, call: Callable[..., TResult], *args: Any) -> TResult:
    """Call a parallel kernel with the pool of numba narrowed to ``threads``.

    The team of a parallel region is the pool, whatever the region has work
    for - see ``mt_thread_count``.  The pool is narrowed for the call and
    widened again behind it, also where the call raises; the setting is the
    one of the calling thread alone.  Done here and not in the kernels: the
    pool setting inside a compiled function is a dynamic global, which keeps
    the function out of the on-disk cache.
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
    """The number of physical cores the process may run on.

    Hardware threads sharing a core are counted once - measured, they brought
    between nothing and a third of a core, and where they brought nothing they
    cost up to 40% of the bandwidth.  Read from ``/proc/cpuinfo``; a machine
    that does not name its cores there - another system, a processor without
    the entries - is taken for ``guess_cores`` of its hardware threads.  Read
    once and kept; the file behind it does not change while the process runs.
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


# the most threads a call takes of a pool nobody chose - see ``team_limit``
TEAM_LIMIT = team_limit(physical_core_count(), logical_core_count())
