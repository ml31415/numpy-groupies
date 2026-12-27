"""The machine the package runs on (``numpy_groupies.machine``): read once, when it is imported."""

import os
from pathlib import Path

import numpy as np
import pytest

from numpy_groupies import machine
from numpy_groupies.validation import (
    INT64_MAX,
    RESULT_BYTES_LIMIT,
    OutOfRangeError,
    count_groups,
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


# the files of a machine (``data/machine``): its affinity, the topology of sysfs (a line ``cpu siblings``),
# and any file below the root by its path; the first line names the source
_MACHINES = Path(__file__).parent / "data" / "machine"

# the physical cores and the memory limit of the cgroup every machine is read for
_MACHINE_READINGS = {
    "topology-x86_64-intel-ht": (2, None),
    "topology-x86_64-amd-epyc": (4, None),
    "topology-x86_64-intel-hybrid": (16, None),
    "topology-arm64": (8, None),
    "topology-power7-smt4": (4, None),
    "topology-s390x-offline": (17, None),
    "topology-riscv64": (4, None),
    "topology-power7-missing": (8, None),
    "cpuinfo-x86_64-intel-ht": (2, None),
    "cpuinfo-x86_64-amd": (4, None),
    "cpuinfo-arm64": (4, None),
    "cpuinfo-s390x": (8, None),
    # (a machine of a cgroup alone: one allowed processor, nothing that names its core)
    "cgroup-v2-systemd-session": (1, None),
    "cgroup-v2-systemd-two-limits": (1, 4294967296),
    "cgroup-v2-container-namespace": (1, 536870912),
    "cgroup-v2-non-root-mount": (1, 268435456),
    "cgroup-v2-out-of-namespace": (1, 1073741824),
    "cgroup-v1-docker-without-namespace": (1, 2147483648),
    "cgroup-v1-non-root-mount": (1, 268435456),
    "cgroup-hybrid-unlimited": (1, None),
}


def _lay_out_machine(name, root):
    """The files of the machine ``name`` laid out below ``root``; its affinity, the first CPU where it
    names none."""
    sections = {}
    for line in (_MACHINES / f"{name}.txt").read_text().splitlines()[1:]:
        if line.startswith("[") and line.endswith("]"):
            lines = sections[line[1:-1]] = []
        else:
            lines.append(line)
    for cpu, siblings in (line.split() for line in sections.pop("topology", [])):
        path = root / "sys/devices/system/cpu" / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        path.parent.mkdir(parents=True)
        path.write_text(siblings + "\n")
    allowed = machine.parse_cpu_list(sections.pop("allowed", ["0"])[0])
    for name_of_file, lines in sections.items():
        path = root / name_of_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
    return allowed


def test_every_machine_file_is_read():
    assert sorted(path.stem for path in _MACHINES.glob("*.txt")) == sorted(_MACHINE_READINGS)


@pytest.mark.parametrize(
    ("name", "readings"), [pytest.param(name, readings, id=name) for name, readings in _MACHINE_READINGS.items()]
)
def test_machine_is_read_from_its_files(tmp_path, name, readings):
    """The physical cores of the topology of sysfs, else of ``/proc/cpuinfo``, else guessed; the memory
    limit of the cgroup the process is in, through the mount of its hierarchy, the smallest one above."""
    allowed = _lay_out_machine(name, tmp_path)
    actual = (machine.read_physical_core_count(tmp_path, allowed), machine.read_cgroup_memory_limit(tmp_path))
    assert actual == readings


@pytest.mark.parametrize(
    ("text", "cpus"),
    [("3", {3}), ("0-1", {0, 1}), ("0,64", {0, 64}), ("0-3,8-11", {0, 1, 2, 3, 8, 9, 10, 11})],
)
def test_parse_cpu_list(text, cpus):
    assert machine.parse_cpu_list(text) == cpus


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
        assert RESULT_BYTES_LIMIT == INT64_MAX
    else:
        assert RESULT_BYTES_LIMIT == machine.MEMORY_LIMIT_BYTES == min(known)

    def refuse(name):
        raise AssertionError(f"the system was asked for {name} again")

    monkeypatch.setattr(os, "sysconf", refuse)
    with pytest.raises(OutOfRangeError):
        count_groups(np.array([0, 2**50]), 8)
