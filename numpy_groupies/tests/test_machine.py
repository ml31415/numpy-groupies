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


@pytest.mark.parametrize(
    ("files", "limit"),
    [
        ({"memory.max": "max\n"}, None),
        ({"memory.max": "2147483648\n"}, 2147483648),
        ({"memory/memory.limit_in_bytes": "1073741824\n"}, 1073741824),
        # cgroup v1 names no limit by the largest page-aligned int64
        ({"memory/memory.limit_in_bytes": "9223372036854771712\n"}, None),
        # v2 is read before v1
        ({"memory.max": "max\n", "memory/memory.limit_in_bytes": "1073741824\n"}, None),
        ({"memory.max": "not a number\n"}, None),
        ({}, None),
    ],
    ids=["v2 no limit", "v2", "v1", "v1 no limit", "v2 first", "unreadable", "no cgroup"],
)
def test_cgroup_memory_limit_is_read(tmp_path, files, limit):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert machine.read_cgroup_memory_limit(tmp_path) == limit


def test_machine_is_read_once_at_import(monkeypatch):
    """Cache, cores and memory as the machine names them, read when the module was imported; the limit of
    an answer is the smaller of the physical memory and the limit of the cgroup (where neither is known,
    the bytes an int64 counts), and a call does not ask the system again."""
    assert machine.CACHE_SIZE_BYTES == machine.read_cache_size_bytes() > 0
    assert 1 <= machine.PHYSICAL_CORES == machine.read_physical_core_count()
    assert machine.PHYSICAL_CORES <= machine.LOGICAL_CORES == machine.read_logical_core_count()
    assert machine.MEMORY_BYTES == machine.read_memory_bytes()
    assert machine.CGROUP_MEMORY_LIMIT_BYTES == machine.read_cgroup_memory_limit()
    known = [limit for limit in (machine.MEMORY_BYTES, machine.CGROUP_MEMORY_LIMIT_BYTES) if limit is not None]
    assert all(limit > 0 for limit in known)
    if not known:
        assert machine.MEMORY_LIMIT_BYTES is None
        assert ANSWER_BYTES_LIMIT == INT64_MAX
        assert ANSWER_BYTES_LIMIT_WORDS == "the 9.2 EB an int64 counts"
    else:
        assert ANSWER_BYTES_LIMIT == machine.MEMORY_LIMIT_BYTES == min(known)
        assert ANSWER_BYTES_LIMIT_WORDS == f"the {format_bytes(min(known))} of memory of this machine"

    def refuse(name):
        raise AssertionError(f"the system was asked for {name} again")

    monkeypatch.setattr(os, "sysconf", refuse)
    with pytest.raises(OutOfRangeError):
        count_groups(np.array([0, 2**50]), np.dtype(np.float64))
