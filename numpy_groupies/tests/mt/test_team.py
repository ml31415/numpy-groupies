"""The team of a parallel call: the cores of the machine, the pool of numba and
how a call narrows it.
"""

import threading

import numba as nb
import pytest

from numpy_groupies.npg_numba import mt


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


def test_cache_size_is_read_from_the_machine():
    """The size of the last-level cache, as the machine names it."""
    assert mt.cache_size_bytes() > 0
    assert mt.MACHINE.cache_size == mt.cache_size_bytes()


def test_core_counts_are_sane():
    assert 1 <= mt.physical_core_count() <= mt.logical_core_count()


def test_thread_count_is_within_pool():
    assert 1 <= mt.mt_thread_count() <= nb.get_num_threads()
