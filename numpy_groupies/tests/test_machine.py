"""The machine the package runs on (``numpy_groupies.machine``): read once, when it is imported."""

import os

import numpy as np
import pytest

from numpy_groupies import machine
from numpy_groupies.validation import (
    ANSWER_BYTES_LIMIT,
    ANSWER_BYTES_LIMIT_WORDS,
    INT64_MAX,
    OutOfRangeError,
    count_groups,
    format_bytes,
)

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
    assert machine.count_cores(_CPUINFO, {0, 1, 2, 3, 4}) == 3
    # the two threads of one core are one core
    assert machine.count_cores(_CPUINFO, {0, 2}) == 1
    # a processor the process may not run on is no core of it, with all its lines
    assert machine.count_cores(_CPUINFO, {0, 1}) == 2
    assert machine.count_cores(_CPUINFO, {4}) == 1
    # a machine that names no cores: nothing counted, the caller guesses
    assert machine.count_cores(["processor : 0", "model name : some arm"], {0}) == 0
    assert machine.count_cores([], {0}) == 0


def test_unknown_cores_are_guessed_below():
    assert machine.guess_cores(12) == 6
    assert machine.guess_cores(1) == 1
    assert machine.guess_cores(0) == 1


def test_machine_is_read_once_at_import():
    """Cache, cores and memory as the machine names them, read when the module was imported."""
    assert machine.CACHE_SIZE_BYTES == machine.read_cache_size_bytes() > 0
    assert 1 <= machine.PHYSICAL_CORES == machine.read_physical_core_count()
    assert machine.PHYSICAL_CORES <= machine.LOGICAL_CORES == machine.read_logical_core_count()
    # the memory: a number of bytes, or unknown where the system does not name it
    assert machine.MEMORY_BYTES == machine.read_memory_bytes()
    assert machine.MEMORY_BYTES is None or machine.MEMORY_BYTES > 0


def test_answer_takes_at_most_the_memory_of_the_machine():
    """The limit of an answer is the memory read at import; where it is unknown, the bytes an int64 counts."""
    if machine.MEMORY_BYTES is None:
        assert ANSWER_BYTES_LIMIT == INT64_MAX
        assert ANSWER_BYTES_LIMIT_WORDS == "the 9.2 EB an int64 counts"
    else:
        assert ANSWER_BYTES_LIMIT == machine.MEMORY_BYTES
        assert ANSWER_BYTES_LIMIT_WORDS == f"the {format_bytes(machine.MEMORY_BYTES)} of memory of this machine"


def test_memory_is_not_asked_again_per_call(monkeypatch):
    """A call compares with the memory read at import: the system is not asked again."""

    def refuse(name):
        raise AssertionError(f"the system was asked for {name} again")

    monkeypatch.setattr(os, "sysconf", refuse)
    assert count_groups(np.array([0, 2]), np.dtype(np.float64)) == 3
    with pytest.raises(OutOfRangeError):
        count_groups(np.array([0, 2**50]), np.dtype(np.float64))
