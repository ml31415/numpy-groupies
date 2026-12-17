"""The machine the package runs on: its memory and the limit of its cgroup, its last-level cache and its cores.

Read once, when the module is imported, and queried from here afterwards: the refusal of an answer
larger than the memory (``validation.check_result_fits_memory``) and the cost model of the parallel path
of the numba backend (``npg_numba.mt``) take their numbers from these constants.

Imports only the standard library: the package has to be importable without numpy.
"""

import os
import re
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


# a memory limit of a cgroup at or beyond this is none: v1 names "no limit" by the largest page-aligned int64
_NO_CGROUP_LIMIT = 2**62


def _unescape_mount_path(path: str) -> str:
    """A path of ``/proc/self/mountinfo`` as it is: the kernel writes a space, a tab, a newline and a
    backslash as an octal escape."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), path)


def _find_cgroup_directory(mountinfo: list[str], cgroup: str, is_v1: bool) -> tuple[Path, Path] | None:
    """The directory of ``cgroup`` and the mount point of its hierarchy, in the first mount that reaches
    it, as the Go runtime finds it (``internal/runtime/cgroup``): the mount root is a prefix of the
    cgroup, and the cgroup is no ``/..`` outside the namespace of the mount.  Without such a mount, the
    mount point of the hierarchy itself (a container whose cgroup the host names), None without any."""
    fallback = None
    for line in mountinfo:
        fields = line.split()
        if "-" not in fields:
            continue
        separator = fields.index("-")
        fstype, options = fields[separator + 1], fields[separator + 3].split(",")
        if (fstype, is_v1) not in (("cgroup2", False), ("cgroup", True)) or (is_v1 and "memory" not in options):
            continue
        root, mount_point = _unescape_mount_path(fields[3]), Path(_unescape_mount_path(fields[4]))
        fallback = fallback or (mount_point, mount_point)
        if root != "/" and cgroup != root and not cgroup.startswith(root + "/"):
            continue
        relative = cgroup if root == "/" else cgroup[len(root) :]
        if relative == "/.." or relative.startswith("/../"):
            continue
        return mount_point / relative.lstrip("/"), mount_point
    return fallback


def read_cgroup_memory_limit(root: Path = Path("/")) -> int | None:
    """The memory limit of the cgroup of the process in bytes: the smallest limit of its cgroup and of the
    cgroups above it, None where none is limited or the system names none.

    ``/proc/self/cgroup`` names the cgroup - of the memory controller of cgroup v1 where it is mounted
    (hybrid systems), else of cgroup v2 - and ``/proc/self/mountinfo`` where its hierarchy is mounted;
    the limits are ``memory.limit_in_bytes`` (v1) and ``memory.max`` (v2), "max" or a value near the
    largest int64 for none.  ``root`` is the root of the files read (a test lays out a machine there).
    """
    try:
        cgroups = (root / "proc/self/cgroup").read_text().splitlines()
        mountinfo = (root / "proc/self/mountinfo").read_text().splitlines()
        for is_v1, name in ((True, "memory.limit_in_bytes"), (False, "memory.max")):
            for line in cgroups:
                hierarchy, _, rest = line.partition(":")
                controllers, _, cgroup = rest.partition(":")
                if (hierarchy == "0" and not controllers) == is_v1 or (
                    is_v1 and "memory" not in controllers.split(",")
                ):
                    continue
                found = _find_cgroup_directory(mountinfo, cgroup, is_v1)
                if found is not None:
                    return _read_smallest_limit(root, *found, name)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _read_smallest_limit(root: Path, directory: Path, mount_point: Path, name: str) -> int | None:
    """The smallest memory limit in ``directory`` and in the directories above it up to the mount point of
    its hierarchy that have one."""
    limits = []
    parents = [directory, *directory.parents]
    if mount_point in parents:
        parents = parents[: parents.index(mount_point) + 1]
    for parent in parents:
        try:
            text = (root / parent.relative_to("/") / name).read_text().strip()
        except OSError:
            continue
        if text != "max" and 0 < int(text) < _NO_CGROUP_LIMIT:
            limits.append(int(text))
    return min(limits, default=None)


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


def parse_cpu_list(text: str) -> set[int]:
    """The CPUs of a list of the kernel: ``0-3,8-11`` is 0 to 3 and 8 to 11."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def count_topology_cores(cpu_directory: Path, allowed: Collection[int]) -> int:
    """The physical cores among the processors the process may run on, as the topology of sysfs names them
    (every architecture, since 2008): a core is a set of ``thread_siblings_list``.  Zero where a processor
    names none - a core of it would be missed."""
    cores = set()
    for cpu in allowed:
        try:
            siblings = (cpu_directory / f"cpu{cpu}" / "topology" / "thread_siblings_list").read_text()
            cores.add(frozenset(parse_cpu_list(siblings)))
        except (OSError, ValueError):
            return 0
    return len(cores)


def count_cores(cpuinfo: Iterable[str], allowed: Collection[int]) -> int:
    """The physical cores among the processors the process may run on, as the
    lines of ``/proc/cpuinfo`` name them - zero where they name none (ARM,
    POWER, s390x name no core).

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


def read_physical_core_count(root: Path = Path("/"), allowed: Collection[int] | None = None) -> int:
    """The number of physical cores the process may run on (``allowed``: its affinity): read from the
    topology of sysfs, else from ``/proc/cpuinfo``, else ``guess_cores``.  Hardware threads sharing a core
    count once: they brought between nothing and a third of a core.  ``root`` is the root of the files
    read (a test lays out a machine there).
    """
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except AttributeError:  # not on linux
            return guess_cores(os.cpu_count() or 1)
    cores = count_topology_cores(root / "sys/devices/system/cpu", allowed)
    if not cores:
        try:
            with open(root / "proc/cpuinfo") as info:
                cores = count_cores(info, allowed)
        except (OSError, ValueError):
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
