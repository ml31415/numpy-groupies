"""The machine the package runs on: its memory and the limit of its cgroup, its last-level cache and its cores.

Read once, when the module is imported, and queried from here afterwards: the refusal of an answer
larger than the memory (``validation.check_result_fits_memory``) and the cost model of the parallel path
of the numba backend (``npg_numba.mt``) take their numbers from these constants.

Imports only the standard library: the package has to be importable without numpy.
"""

import os
from collections.abc import Collection, Iterable
from pathlib import Path

# the size of the last-level cache of a machine that does not name its
# caches, and of a caller that does not name the machine: 8 MiB, below the
# caches of the machines the model of the parallel path was fitted on (12 and
# 16 MiB).  A larger cache keeps more states in the cheap regime and lets more
# values count as cached, so the small guess is the cautious one - fewer
# threads, not more.
DEFAULT_CACHE_SIZE = 8 << 20


def read_memory_bytes() -> int | None:
    """The physical memory of the machine in bytes, None where the system does not name it.

    The pages of physical memory times their size, as ``sysconf`` names them (Linux, macOS and the
    other unixes); Windows has no ``sysconf``.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return pages * page_size


# a limit of cgroup v1 at or beyond this is none: v1 names "no limit" by the largest page-aligned int64
_CGROUP_V1_NO_LIMIT = 2**62


def read_cgroup_memory_limit(root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """The memory limit of the cgroup of the process in bytes, None where it has none or names none.

    Linux names it in ``memory.max`` of cgroup v2 ("max": no limit), or in ``memory/memory.limit_in_bytes``
    of cgroup v1 (a value near the largest int64: no limit); other systems have neither file.
    """
    for path, no_limit in (
        (root / "memory.max", None),
        (root / "memory" / "memory.limit_in_bytes", _CGROUP_V1_NO_LIMIT),
    ):
        try:
            text = path.read_text().strip()
        except OSError:
            continue
        if text == "max":
            return None
        try:
            limit = int(text)
        except ValueError:
            return None
        if limit <= 0 or (no_limit is not None and limit >= no_limit):
            return None
        return limit
    return None


def read_cache_size_bytes() -> int:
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


def read_physical_core_count() -> int:
    """The number of physical cores the process may run on, read from
    ``/proc/cpuinfo``; ``guess_cores`` where it names none.  Hardware threads
    sharing a core count once: they brought between nothing and a third of a
    core.
    """
    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:  # not on linux
        return guess_cores(os.cpu_count() or 1)

    try:
        with open("/proc/cpuinfo") as info:
            cores = count_cores(info, allowed)
    except OSError:
        cores = 0

    return cores or guess_cores(len(allowed))


def read_logical_core_count() -> int:
    """The number of hardware threads the process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on linux
        return os.cpu_count() or 1


# the machine the process runs on, read once
MEMORY_BYTES = read_memory_bytes()
CGROUP_MEMORY_LIMIT_BYTES = read_cgroup_memory_limit()
# the memory the process may take: the smaller of the two that are known, None where neither is
MEMORY_LIMIT_BYTES = min(
    (limit for limit in (MEMORY_BYTES, CGROUP_MEMORY_LIMIT_BYTES) if limit is not None), default=None
)
CACHE_SIZE_BYTES = read_cache_size_bytes()
PHYSICAL_CORES = read_physical_core_count()
LOGICAL_CORES = read_logical_core_count()
