"""The decision whether a kernel runs multithreaded."""

import itertools
import threading

import numba as nb
import numpy as np
import pytest

from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.ops import averaging, order, reductions
from numpy_groupies.tests.thread_plan import is_planned_parallel

# The machine the cases below are built for: a last-level cache of sixteen
# megabytes and six physical cores with twelve hardware threads - one of the
# machines the model was fitted on.  The tests name the machine explicitly,
# because the decision of the model depends on the machine - the one of the
# run is not the one the model was fitted on, and a test that reads the cache
# of the machine it runs on fails on every other one.
_CACHE = 16 << 20
_CORES = 6
_POOL = 12
# the bytes of the state of a group of the sum
_BYTES_PER_GROUP = 9
_MACHINE = mt.MachineLimits(_CACHE, _CORES)


def plan(n_groups, n_values, state_bytes=_BYTES_PER_GROUP, pool=_POOL, machine=_MACHINE):
    return int(mt.mt_thread_plan(n_groups, pool, n_values, 1, state_bytes, machine))


# the plan of the chunked path against what was measured on the machine: the
# groups, the values and the bytes of the state, the fewest and the most
# threads the plan may answer, and what the measurement was
_PLAN_CASES = [
    # a small state and values out of the cache: every core, 0.19 of the sequential time with six
    pytest.param(1000, 500_000, 9, 5, 6, id="small-state"),
    pytest.param(10, 2_000_000, 9, 5, 6, id="few-groups"),
    # values far beyond the caches: the memory delivers no more to six threads than to three (0.62 to 0.66)
    pytest.param(1000, 10**7, 9, 2, 3, id="bandwidth-bound"),
    # a state of a megabyte a thread: four to six threads at 0.32, twelve at 0.48
    pytest.param(100_000, 2_000_000, 9, 2, 6, id="medium-state"),
    # five values a group: the states cost what the threads save (0.75 at best, 1.13 for the min)
    pytest.param(100_000, 500_000, 9, 1, 1, id="few-values-a-group"),
    # the states of two threads beyond the cache and a hundred values a group: two threads at 0.53 to 0.98
    pytest.param(10**6, 10**8, 9, 2, 2, id="state-beyond-cache"),
    # the same with ten values a group: 0.62 to 0.93 on a quiet machine, 1.2 to 1.4 with a busy core
    pytest.param(10**6, 10**7, 9, 1, 1, id="state-beyond-cache-few-values"),
    pytest.param(10**7, 10**8, 9, 1, 1, id="state-far-beyond-cache-few-values"),
    # and with a heavy state (0.83)
    pytest.param(10**6, 10**7, 32, 1, 1, id="heavy-state-beyond-cache"),
]


@pytest.mark.parametrize(("n_groups", "n_values", "state_bytes", "fewest", "most"), _PLAN_CASES)
def test_plan_follows_measurement(n_groups, n_values, state_bytes, fewest, most):
    assert fewest <= plan(n_groups, n_values, state_bytes) <= most


_GRID_VALUES = (10**5, 675_000, 10**6, 10**7, 5 * 10**7, 10**8)
_GRID_GROUPS = (10, 10**3, 10**5, 160_000, 10**6, 7 * 10**6, 10**7)
_GRID_STATES = (8, 9, 10, 16, 32, 64)
_GRID_CACHES = (2 << 20, 8 << 20, 12 << 20, 16 << 20, 32 << 20, 256 << 20)


@pytest.mark.parametrize("cores", [1, 2, 3, 4, 6, 8, 16, 64])
def test_plan_never_leaves_the_cores(cores):
    """No machine gets a team beyond its physical cores, and none a team that does not promise the margin
    itself, however close to the best it is."""
    for cache in _GRID_CACHES:
        machine = mt.MachineLimits(cache, cores)
        for n_values in _GRID_VALUES:
            for n_groups in _GRID_GROUPS:
                for state_bytes in _GRID_STATES:
                    threads = plan(n_groups, n_values, state_bytes, pool=2 * cores, machine=machine)
                    assert 1 <= threads <= cores
                    if threads > 1:
                        ratio = mt.estimate_thread_ratio(n_groups, threads, n_values, state_bytes, cache, cores)
                        assert ratio <= mt.MT_MAX_RATIO


@pytest.mark.parametrize(
    ("n_groups", "n_values", "state_bytes", "machine"),
    [
        # three threads promise the margin and two are within the slack of them, but not within the margin
        pytest.param(160_000, 10**6, 8, mt.MachineLimits(16 << 20, 6), id="six-cores"),
        pytest.param(100_000, 675_000, 9, mt.MachineLimits(16 << 20, 6), id="six-cores-sum"),
        pytest.param(7 * 10**6, 5 * 10**7, 10, mt.MachineLimits(256 << 20, 64), id="many-cores"),
    ],
)
def test_plan_takes_no_count_outside_the_margin(n_groups, n_values, state_bytes, machine):
    threads = plan(n_groups, n_values, state_bytes, pool=128, machine=machine)
    assert threads == 1 or (
        mt.estimate_thread_ratio(n_groups, threads, n_values, state_bytes, machine.cache_size, machine.physical_cores)
        <= mt.MT_MAX_RATIO
    )
    assert threads != 2


@pytest.mark.parametrize("cores", [24, 48, 64])
def test_plan_of_many_cores(cores):
    """A machine of many cores uses them where the values come out of its caches, and where they do not as
    many as its memory is taken to feed: more than the two of a small machine, far fewer than the cores."""
    machine = mt.MachineLimits(32 << 20, cores)
    # two million values: 32 MB, out of the caches - more threads than a small machine has cores, and
    # no more than are worth their fixed cost
    assert 8 < plan(1000, 2 * 10**6, pool=2 * cores, machine=machine) <= cores
    # a hundred million values: the memory
    memory_bound = plan(1000, 10**8, pool=2 * cores, machine=machine)
    assert 2 < memory_bound <= cores // 2


@pytest.mark.parametrize("cores", [2, 6, 64])
def test_plan_never_grows_with_the_state_or_with_a_smaller_cache(cores):
    for n_values in _GRID_VALUES:
        for n_groups in _GRID_GROUPS:
            by_cache = []
            for cache in _GRID_CACHES:
                machine = mt.MachineLimits(cache, cores)
                by_state = [plan(n_groups, n_values, state, pool=2 * cores, machine=machine) for state in _GRID_STATES]
                # a heavier state: never more threads
                assert by_state == sorted(by_state, reverse=True)
                by_cache.append(by_state)
            # a larger cache: never fewer threads
            for smaller, larger in itertools.pairwise(by_cache):
                assert all(few <= many for few, many in zip(smaller, larger))


def test_plan_takes_no_thread_that_brings_little():
    """Past the bandwidth of the memory more threads do not help: the plan stays with the few that reach it."""
    machine = mt.MachineLimits(_CACHE, 8)
    assert plan(1000, 10**8, pool=16, machine=machine) <= 4
    # where the values come out of the cache, the cores are used
    assert plan(1000, 10**6, pool=16, machine=machine) > 4


def test_plan_takes_fewer_threads_for_a_heavier_state():
    for n_groups, n_values in [(1000, 10**6), (100_000, 2 * 10**6), (10**6, 10**7), (10**5, 10**7)]:
        assert plan(n_groups, n_values, 64) <= plan(n_groups, n_values, 8)


def test_plan_takes_fewer_threads_on_a_smaller_cache():
    small = mt.MachineLimits(2 << 20, _CORES)
    for n_groups, n_values in [(100_000, 2 * 10**6), (10**5, 10**7)]:
        assert plan(n_groups, n_values, machine=small) <= plan(n_groups, n_values)


def test_plan_falls_back_to_the_sequential_path():
    """Where the model sees no gain, the sequential path runs - its result is
    the parallel one's bit for bit."""
    # too few values: the region costs more than the work it does
    assert plan(1000, mt.MT_MIN_VALUES - 1) == 1
    # one thread only: a parallel region would be pure overhead
    assert plan(1000, 10**7, pool=1) == 1
    # one core only: the same
    assert plan(1000, 10**7, machine=mt.MachineLimits(_CACHE, 1)) == 1


def test_forced_threads_are_the_plan():
    forced = mt.MachineLimits(_CACHE, _CORES, 5)
    assert plan(10**6, 10**7, machine=forced) == 5
    # and never more than the pool has
    assert plan(10**6, 10**7, pool=3, machine=forced) == 3


# the gate of a caller that knows the threads it has and nothing of the machine
_CHUNKED_CASES = [
    # one thread: nothing is shared, and the region costs more than the work
    pytest.param(1000, 1, 10**9, False, id="one-thread"),
    # too few values: the region costs more than the work it does
    pytest.param(1000, 4, mt.MT_MIN_VALUES - 1, False, id="too-few-values"),
    # many values and few groups: the work pays for the region
    pytest.param(1000, 4, 10**7, True, id="many-values-few-groups"),
    # as many groups as a fifth of the values: the states cost what the threads save
    pytest.param(2 * 10**6, 4, 10**7, False, id="many-groups"),
]


@pytest.mark.parametrize(("n_groups", "n_threads", "n_values", "expected"), _CHUNKED_CASES)
def test_chunked_path_is_decided_by_model(n_groups, n_threads, n_values, expected):
    assert is_planned_parallel(n_groups, n_threads, n_values, 1, _BYTES_PER_GROUP, _CACHE) is expected


def test_pool_is_narrowed_for_the_call_and_widened_again():
    pool = nb.get_num_threads()
    seen = []

    def call(value):
        seen.append(nb.get_num_threads())
        return value

    assert mt.run_in_team(1, call, "answer") == "answer"
    assert seen == [1]
    assert nb.get_num_threads() == pool
    # a team as large as the pool or larger is the pool
    mt.run_in_team(pool + 5, call, None)
    assert seen[-1] == pool


def test_pool_is_widened_again_where_the_call_raises():
    pool = nb.get_num_threads()

    def call():
        raise ValueError("refused")

    with pytest.raises(ValueError, match="refused"):
        mt.run_in_team(1, call)
    assert nb.get_num_threads() == pool


def test_pool_of_another_thread_is_not_narrowed():
    """The pool is narrowed for the thread that calls, and for no other one."""
    pool = nb.get_num_threads()
    if pool < 2:
        pytest.skip("a pool of one thread cannot be narrowed")
    seen = {}
    inside = threading.Event()
    done = threading.Event()

    def narrowed():
        seen["caller"] = nb.get_num_threads()
        inside.set()
        assert done.wait(timeout=30)

    def other():
        assert inside.wait(timeout=30)
        seen["other"] = nb.get_num_threads()
        # and a team of its own beside the first one
        mt.run_in_team(1, lambda: seen.update(nested=nb.get_num_threads()))
        seen["other afterwards"] = nb.get_num_threads()
        done.set()

    threads = [threading.Thread(target=mt.run_in_team, args=(1, narrowed)), threading.Thread(target=other)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert seen == {"caller": 1, "other": pool, "nested": 1, "other afterwards": pool}
    assert nb.get_num_threads() == pool


def test_team_inside_a_team_is_the_smaller_one():
    pool = nb.get_num_threads()
    seen = []
    mt.run_in_team(1, lambda: mt.run_in_team(pool, lambda: seen.append(nb.get_num_threads())))
    assert seen == [1]
    assert nb.get_num_threads() == pool


def test_thread_count_ends_at_the_physical_cores():
    """The pool nobody chose is the hardware threads of the machine, and no call takes more of it than the cores."""
    start = nb.config.NUMBA_NUM_THREADS
    if mt.is_pool_set_by_hand(start):
        pytest.skip("the size of the pool is named in the environment")
    assert nb.get_num_threads() == start
    assert mt.mt_thread_count() == min(start, mt.TEAM_LIMIT)
    assert mt.TEAM_LIMIT <= mt.physical_core_count()
    assert mt.machine_limits() == mt.MACHINE
    # the benchmark of the thread counts asks for what it asks for, of every path
    with mt.forced_threads(2):
        assert mt.mt_thread_count() == min(2, start)


@pytest.mark.parametrize(
    ("cores", "hardware_threads", "expected"),
    [
        # every core with a second hardware thread: the cores, half of the cpus stay free anyway
        (6, 12, 6),
        (16, 32, 16),
        (2, 4, 2),
        # the cores are all the cpus there are: a quarter of them stays free, one at least
        (6, 6, 4),
        (4, 4, 3),
        (3, 3, 2),
        (5, 5, 3),
        (8, 8, 6),
        (16, 16, 12),
        (32, 32, 24),
        (2, 2, 1),
        (1, 1, 1),
        # a machine that reports fewer cores than it has: the cores it reports
        (3, 6, 3),
    ],
)
def test_team_never_needs_every_cpu(cores, hardware_threads, expected):
    assert mt.team_limit(cores, hardware_threads) == expected
    assert mt.team_limit(cores, hardware_threads) < hardware_threads or hardware_threads == 1


def test_pool_set_by_hand_is_taken_at_its_word():
    """A caller who narrows the pool to more threads than the machine has cores gets them, and the plan
    counts them as its cores - within them it still takes the fewest that come close to the best."""
    start = nb.config.NUMBA_NUM_THREADS
    cores = mt.physical_core_count()
    by_hand = cores + 1
    assert mt.TEAM_LIMIT <= cores
    if by_hand >= start:
        pytest.skip("no pool between the cores and the hardware threads of this machine")
    nb.set_num_threads(by_hand)
    try:
        assert mt.is_pool_set_by_hand(by_hand)
        assert mt.mt_thread_count() == by_hand
        assert mt.machine_limits().physical_cores == by_hand
        assert mt.machine_limits().cache_size == mt.MACHINE.cache_size
        # a pool below the cores is the threads, and the machine as it is
        nb.set_num_threads(1)
        assert mt.mt_thread_count() == 1
        assert mt.machine_limits() == mt.MACHINE
    finally:
        nb.set_num_threads(start)


def test_pool_of_the_start_is_nobodys_choice(monkeypatch):
    start = nb.config.NUMBA_NUM_THREADS
    monkeypatch.delenv("NUMBA_NUM_THREADS", raising=False)
    assert not mt.is_pool_set_by_hand(start)
    if start > 1:
        assert mt.is_pool_set_by_hand(start - 1)
    # the environment names the size: a choice, whatever the size
    monkeypatch.setenv("NUMBA_NUM_THREADS", str(start))
    assert mt.is_pool_set_by_hand(start)


_CPUINFO = """
processor\t: 0
physical id\t: 0
core id\t\t: 0

processor\t: 1
physical id\t: 0
core id\t\t: 1

processor\t: 2
physical id\t: 0
core id\t\t: 0

processor\t: 3
physical id\t: 0
core id\t\t: 1

processor\t: 4
physical id\t: 1
core id\t\t: 0
""".splitlines()


def test_cores_are_counted_once_and_only_where_the_process_may_run():
    # five hardware threads: two cores of two threads on one socket, a core of another socket
    assert mt.count_cores(_CPUINFO, {0, 1, 2, 3, 4}) == 3
    # the two threads of one core are one core
    assert mt.count_cores(_CPUINFO, {0, 2}) == 1
    # a processor the process may not run on is no core of it, with all its lines
    assert mt.count_cores(_CPUINFO, {0, 1}) == 2
    assert mt.count_cores(_CPUINFO, {4}) == 1
    # a machine that names no cores: nothing counted, the caller guesses
    assert mt.count_cores(["processor : 0", "model name : some arm"], {0}) == 0
    assert mt.count_cores([], {0}) == 0


def test_unknown_cores_are_guessed_below():
    assert mt.guess_cores(12) == 6
    assert mt.guess_cores(1) == 1
    assert mt.guess_cores(0) == 1


# the decision of the path that cuts the groups into ranges: the same model,
# with the cost of a value of its own
_GROUP_CASES = [
    pytest.param(1000, 1, 10**9, False, id="one-thread"),
    pytest.param(1000, 4, mt.GROUP_MT_MIN_VALUES - 1, False, id="too-few-values"),
    pytest.param(1000, 4, mt.GROUP_MT_MIN_VALUES, True, id="from-the-floor-on"),
    # the placement runs over the threads as well, so little of these kernels
    # stays single threaded and a second thread is worth its region already
    pytest.param(1000, 2, 10**6, True, id="two-threads"),
    pytest.param(1000, 6, 10**6, True, id="six-threads"),
]


@pytest.mark.parametrize(("n_groups", "n_threads", "n_values", "expected"), _GROUP_CASES)
def test_group_path_is_decided_by_model(n_groups, n_threads, n_values, expected):
    assert mt.should_use_group_mt(n_groups, n_threads, n_values, 18.0) is expected


def _measured_state_bytes(init, out_dtype, aux_dtype, in_dtype, fill_value, forced_fill):
    """The bytes the state of an operation holds per group, measured.

    Two states of the call, one with two groups and one with a single one:
    the arrays per group grow with the number of the groups, the constants
    beside them do not, and the difference of the two sizes is the bytes of
    a group.
    """
    bigger = init(2, 2, out_dtype, aux_dtype, in_dtype, fill_value, forced_fill)
    smaller = init(1, 1, out_dtype, aux_dtype, in_dtype, fill_value, forced_fill)

    def total(state):
        return sum(field.nbytes for field in state if isinstance(field, np.ndarray))

    return total(bigger) - total(smaller)


@pytest.mark.parametrize(
    ("operation", "init", "expected_f64", "expected_f32"),
    [
        (reductions.sum_k, reductions._init_zeros, 9, 5),
        (averaging.mean_k, averaging._mean_init, 16, 12),
        (averaging.var_k, averaging._std_init, 32, 20),
        (averaging.skew_k, averaging._moment_init, 48, 28),
    ],
)
def test_the_declared_state_bytes_match_the_state(operation, init, expected_f64, expected_f32):
    """The bytes an operation declares are the bytes its state holds.

    The declaration is what the cost model measures the state against the
    cache of the machine with - a guess of eight bytes per number would be
    wrong by a factor of two for the float32 and the complex input, and in
    the direction that lets the parallel path into a state that does not fit.
    """
    handle = operation.plain if hasattr(operation, "plain") else operation
    declared = handle.state_bytes_per_group_of
    assert declared is not None
    f64 = np.dtype("float64")
    f32 = np.dtype("float32")

    f64_layout = StateLayout(f64, f64, f64)
    f32_layout = StateLayout(f32, f32, f32)
    assert declared(f64_layout) == expected_f64
    assert declared(f32_layout) == expected_f32
    # and the declaration says what the state holds - measured with a fill
    # value of its own, which is the case the bookkeeping of the groups
    # without a value runs in
    assert declared(f64_layout) == _measured_state_bytes(init, f64, f64, f64, np.nan, 0.0)
    assert declared(f32_layout) == _measured_state_bytes(init, f32, f32, f32, np.nan, 0.0)


def test_cache_size_is_read_from_the_machine():
    """The size of the last-level cache, as the machine names it."""
    assert mt.cache_size_bytes() > 0
    assert mt.MACHINE.cache_size == mt.cache_size_bytes()


def test_decision_does_not_depend_on_machine():
    # nothing is measured at run time - the answer is the same every time
    first = is_planned_parallel(1000, 4, 10**6, 1, 8, mt.MACHINE.cache_size)
    second = is_planned_parallel(1000, 4, 10**6, 1, 8, mt.MACHINE.cache_size)
    assert first == second


def test_ratio_gets_better_with_more_values():
    # the cost of the groups is fixed, so it amortizes over the values
    few = mt.estimate_mt_ratio(1000, 4, 10**5)
    many = mt.estimate_mt_ratio(1000, 4, 10**7)
    assert many < few


def test_ratio_gets_worse_with_more_groups():
    few = mt.estimate_mt_ratio(1000, 4, 10**6)
    many = mt.estimate_mt_ratio(10**5, 4, 10**6)
    assert many > few


def test_ratio_gets_worse_with_more_threads_than_cores():
    # a thread beyond the cores brings a state and no core
    cores = mt.estimate_thread_ratio(10**4, 6, 10**6, 8, _CACHE, 6)
    beyond = mt.estimate_thread_ratio(10**4, 12, 10**6, 8, _CACHE, 6)
    assert beyond > cores


def test_estimate_is_positive():
    assert mt.estimate_thread_ratio(1000, 4, 10**6, 8, _CACHE, _CORES) > 0
    assert np.isfinite(mt.estimate_mt_ratio(1000, 4, 10**6))
    # a call without a value and without a group is no division by zero
    assert np.isfinite(mt.estimate_thread_ratio(0, 2, 0, 0, _CACHE, _CORES))
    # nor is a machine without a core, or a call without a thread
    assert np.isfinite(mt.estimate_thread_ratio(1000, 2, 10**6, 8, 0, 0))
    assert np.isfinite(mt.estimate_mt_ratio(1000, 0, 10**6))


def test_core_counts_are_sane():
    assert 1 <= mt.physical_core_count() <= mt.logical_core_count()


def test_thread_count_is_within_pool():
    assert 1 <= mt.mt_thread_count() <= nb.get_num_threads()


# --- the operations that parallelize over the groups and not over the values ---
#
# The order statistics cannot be reduced in chunks: the values of a group have
# to be together where they are worked on.  They cut the *groups* into ranges
# instead - the loop over the groups is shared out, and the counting sort in
# front of it where its counters are small beside the values.


def test_two_threads_pay_fixed_cost_later_than_four():
    # the fixed cost of the path against what the threads save: at the floor a
    # second thread does not save it on the values of a selection, four do
    assert not mt.should_use_group_mt(1000, 2, mt.GROUP_MT_MIN_VALUES, order.NS_PER_VALUE_SELECT)
    assert mt.should_use_group_mt(1000, 4, mt.GROUP_MT_MIN_VALUES, order.NS_PER_VALUE_SELECT)
    assert mt.should_use_group_mt(1000, 2, 50_000, order.NS_PER_VALUE_SELECT)


def test_one_thread_means_no_group_parallel_path():
    assert not mt.should_use_group_mt(1000, 1, 10**9, 18.0)


def test_too_few_values_mean_no_group_parallel_path():
    assert not mt.should_use_group_mt(1000, 4, mt.GROUP_MT_MIN_VALUES - 1, 18.0)


def test_group_ratio_gets_better_with_more_threads():
    few = mt.estimate_group_mt_ratio(1000, 2, 10**6, 18.0)
    many = mt.estimate_group_mt_ratio(1000, 6, 10**6, 18.0)
    assert many < few


def test_group_path_needs_fewer_values_than_chunked_one():
    # the operations that cut their groups into ranges cost orders of
    # magnitude more per value than the sum: the fixed cost of a parallel
    # region is a far smaller share of their time, so they parallelize where
    # the reductions still run single threaded
    assert not is_planned_parallel(1000, 4, mt.GROUP_MT_MIN_VALUES, 1, 8, mt.MACHINE.cache_size)
    assert mt.should_use_group_mt(1000, 4, mt.GROUP_MT_MIN_VALUES, 18.0)


def test_cheap_operation_needs_more_values_to_amortize_region():
    # the fixed cost of the parallel region against what a value costs: the
    # cheaper the operation, the more values it has to gather before the
    # region is paid for
    cheap = mt.estimate_group_mt_ratio(1000, 4, mt.GROUP_MT_MIN_VALUES, 5.0)
    expensive = mt.estimate_group_mt_ratio(1000, 4, mt.GROUP_MT_MIN_VALUES, 68.0)
    assert cheap > expensive


def test_group_ratio_of_one_thread_is_no_gain():
    # one thread: nothing is shared, and what is left is the overhead of the
    # region - the answer of the model is above one, and the answer of the
    # gate is no
    assert mt.estimate_group_mt_ratio(1000, 1, 10**6, 18.0) > 1.0
    assert not mt.should_use_group_mt(1000, 1, 10**6, 18.0)


def test_ranges_are_more_than_threads():
    # a thread that is done with its range takes one that is left instead of
    # waiting for the slowest core, so the ranges have to outnumber the
    # threads - with a pool of one thread the sequential path runs, and
    # nothing is cut at all
    pools = {2, nb.get_num_threads()}
    for threads in (t for t in pools if t > 1):
        assert mt.group_chunk_count(threads, 1000) > threads
    assert mt.group_chunk_count(1, 1000) == 1
    # and never more than there are groups to work on
    assert mt.group_chunk_count(8, 2) <= 2


def test_group_estimate_is_positive():
    assert mt.estimate_group_mt_ratio(1000, 4, 10**6, 18.0) > 0
    assert np.isfinite(mt.estimate_group_mt_ratio(1000, 4, 10**6, 18.0))


def test_kernel_test_shape_reaches_parallel_path():
    # the tests of the group parallel kernels are only about the parallel path
    # if the shape they use is a shape the model sends there - a threshold that
    # creeps above the test data would leave every one of them a test of the
    # sequential kernel, passing and empty.  The select is the cheapest of the
    # operations that cut their groups into ranges.

    for n_groups in (100, 1000, 10_000):
        assert mt.should_use_group_mt(n_groups, 4, 200_000, order.NS_PER_VALUE_SELECT)
    assert not mt.should_use_group_mt(100, 4, 1000, order.NS_PER_VALUE_SELECT)
