"""The cache of the compiled kernels of the numba backend.

The cache lives in a directory of its own - the one ``NUMBA_CACHE_DIR``
names, or the user-wide cache directory of numba otherwise - and not next to
the source of the kernels: the cache of numba is never cleaned up, and the one
of an installed package would sit in the installation directory, where it
survives the uninstallation and leaves a broken installation behind
(numba #9312).

``purge_cache()`` removes both that directory and the leftovers of the versions that
cached next to their source.

The module of the cache imports nothing but the standard library, and the root
imports it on the module level: the sweep also answers where the backend whose
files it cleans up after is gone - which is when it is asked for most.

Every test that asks the sweep to remove something asks it of directories of
its own under ``tmp_path``, which :func:`numpy_groupies.cache.purge_cache` takes
as arguments: a sweep of the real ones would take the compiles of a run in
flight away from under it - the cache directory is the one every worker of a
parallel run writes into, and the tree of the package holds the files of that
run.
"""

import dis
import fcntl
import functools
import importlib
import inspect
import linecache
import os
import pickle
import pkgutil
import re
import shutil
import subprocess
import sys
import time
import weakref
from collections.abc import Callable, Sequence
from inspect import signature
from pathlib import Path
from threading import Event, Thread
from types import CodeType, ModuleType
from typing import Any

import numba as nb
from numba.core.caching import NullCache
from numba.core.dispatcher import Dispatcher
from numba.core.serialize import dumps

import numpy_groupies
from numpy_groupies import cache as cache_module
from numpy_groupies import npg_numba
from numpy_groupies.cache import (
    numba_cache_dir,
    package_dir,
    purge_cache,
    sweep_old_revisions,
    sweep_old_revisions_once,
    sweep_unused,
    sweep_unused_daily,
)
from numpy_groupies.npg_numba import jit
from numpy_groupies.npg_numba.jit import _OVERLOADS, _ProcessSafeCacheFile, cache_revision, njit_stable
from numpy_groupies.npg_numba.ops import averaging
from numpy_groupies.tests.helpers import compose_import_blocker

PACKAGE = package_dir()


def _source_tree(root: Path, leftovers: Sequence[str] = ()) -> Path:
    """A package tree of a test, with leftovers of the versions that cached
    next to their source in its ``__pycache__``.

    The tree a sweep is asked of through the ``source_tree`` argument - the tree
    of the package under test holds the files of the run itself.
    """
    tree = root / "numpy_groupies"
    cache = tree / "__pycache__"
    cache.mkdir(parents=True)
    for name in leftovers:
        (cache / name).write_text("leftover")
    return tree


def test_cache_directory_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    assert numba_cache_dir() == tmp_path / "numpy_groupies"


def test_cache_directory_is_user_wide_without_environment(monkeypatch):
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    path = numba_cache_dir()
    # the directory of the package under the cache directory of the user
    assert path.parts[-2:] == ("numba", "numpy_groupies")
    assert path.is_absolute()


def test_purge_cache_removes_cache_and_leftovers_in_source_tree(tmp_path):
    """The sweep removes the cache directory and the leftovers of a tree.

    Both parts in one test: they are the one call of the sweep.  Neither of the
    two directories it removes is one of the package - the cache directory is
    the one the workers of a run write their compiles into, and the tree of the
    package holds the files of that run - so the call is asked of two
    directories under ``tmp_path``.
    """
    # the cache of the package
    cache = tmp_path / "caches" / "numpy_groupies"
    cache.mkdir(parents=True)
    (cache / "a.nbi").write_text("index")
    (cache / "a.1.nbc").write_text("code")
    # a __pycache__ directory of the tree, as the versions that cached next to
    # their source left it
    tree = _source_tree(tmp_path / "tree")
    leftovers = tree / "__pycache__"
    (leftovers / "old.nbi").write_text("index")
    # the data files carry the number before the extension
    (leftovers / "old.1.nbc").write_text("code")
    (leftovers / "old.nbi.lock").write_text("lock")
    # the byte code of the package is left alone
    (leftovers / "keep.pyc").write_bytes(b"\x00")
    # and one in a subpackage: the leftovers are in the whole tree, not only
    # next to the modules of the top level
    sub = tree / "npg_numpy" / "__pycache__"
    sub.mkdir(parents=True)
    (sub / "old.nbi").write_text("index")

    assert purge_cache(cache_dir=cache, source_tree=tree) == 6
    assert not cache.exists()
    assert not (leftovers / "old.nbi").exists()
    assert not (leftovers / "old.1.nbc").exists()
    assert not (leftovers / "old.nbi.lock").exists()
    assert not (sub / "old.nbi").exists()
    assert (leftovers / "keep.pyc").read_bytes() == b"\x00"


def test_package_hands_out_purge_cache():
    assert numpy_groupies.purge_cache is purge_cache
    # the two directories the sweep removes are the ones of the package, unless
    # the caller names others
    parameters = signature(purge_cache).parameters
    assert parameters["cache_dir"].default is None
    assert parameters["source_tree"].default is None


def test_sweep_answers_where_backend_is_gone(tmp_path):
    """The sweep works without the backend whose files it sweeps.

    A caller may just have uninstalled numba - its cache and the leftovers of
    the versions that cached next to their source are still there.  The module
    of the cache needs nothing but the standard library, so the sweep runs and
    removes them even then: blocked numpy brings no numba with it, and the
    backend of the package is gone - the cache is not.  Both directories the
    child removes are of this test, which it names in the call itself.
    """
    (tmp_path / "sitecustomize.py").write_text(compose_import_blocker("numpy"))
    cache = tmp_path / "caches" / "numpy_groupies"
    cache.mkdir(parents=True)
    (cache / "a.nbi").write_text("index")
    tree = _source_tree(tmp_path / "tree", ("old.nbi",))
    script = (
        "from pathlib import Path\n"
        "import numpy_groupies as npg\n"
        "assert npg.npg_numba is None, 'the backend should not be there'\n"
        f"assert npg.purge_cache(cache_dir=Path({str(cache)!r}), source_tree=Path({str(tree)!r})) == 2\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(PACKAGE.parent),
        env={**os.environ, "PYTHONPATH": str(tmp_path), "NUMBA_CACHE_DIR": str(tmp_path / "caches")},
    )
    assert result.returncode == 0, result.stderr
    assert not cache.exists(), "the cache is not removed"


def test_every_dispatcher_caches_in_directory_of_package():
    """The kernel of every operation caches in the directory of the package.

    The cache of numba lives next to the source of the kernel - in the
    installation directory of an installed package, where it survives the
    uninstallation and leaves a broken installation behind (numba #9312).
    """
    desired = numba_cache_dir()
    checked = 0
    for dispatcher in _walk_dispatchers():
        cache = dispatcher._cache
        if isinstance(cache, NullCache):
            # the cache is switched off - there is nothing to check then
            continue
        assert cache._cache_path == desired
        assert cache._cache_file._cache_path == desired
        checked += 1
    assert checked > 0


def test_cache_of_kernel_lands_in_directory_and_is_used(tmp_path):
    """A kernel compiles into the directory, and the next process finds it there."""
    script = (
        "import numpy as np\n"
        "from numpy_groupies.npg_numba import aggregate\n"
        "aggregate(np.arange(1000), np.random.random(1000), func='sum')\n"
    )
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)}

    def run() -> None:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(PACKAGE.parent),
            env=env,
        )
        assert result.returncode == 0, result.stderr

    run()
    cache = tmp_path / "numpy_groupies"
    assert list(cache.glob("*.nbi")), "the cache of the kernel is not in the directory"
    assert list(cache.glob("*.nbc")), "the cache of the kernel is not in the directory"
    before = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}
    run()
    after = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}
    # the second run hits the cache: no file is added and none is written
    # anew
    assert after == before


_OLD = "reductions.sum_driver-118.py314-r12-fedcba9876543210"
_NOW = "reductions.sum_driver-120.py314-r13-0123456789abcdef"
_NEXT = "reductions.sum_driver-121.py314-r14-0123456789abcdef"


def _cached_files(cache: Path, base: str) -> list[Path]:
    """The index, a data file and the lock of one function."""
    cache.mkdir(parents=True, exist_ok=True)
    files = [cache / f"{base}.nbi", cache / f"{base}.1.nbc", cache / f"{base}.nbi.lock"]
    for path in files:
        path.write_text("compiled")
    return files


def test_sweep_old_revisions_removes_files_of_revisions_before(tmp_path):
    old = _cached_files(tmp_path, _OLD)
    kept = _cached_files(tmp_path, _NOW) + _cached_files(tmp_path, _NEXT)
    assert sweep_old_revisions(13, tmp_path) == len(old)
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in kept)


def test_sweep_old_revisions_leaves_other_files_alone(tmp_path):
    other = tmp_path / "notes-r1-.txt"
    other.write_text("no compile of the package")
    assert sweep_old_revisions(13, tmp_path) == 0
    assert other.exists()


def test_sweep_old_revisions_answers_without_directory(tmp_path):
    assert sweep_old_revisions(13, tmp_path / "nothing") == 0


def test_sweep_old_revisions_once_runs_once_per_revision(tmp_path):
    first = _cached_files(tmp_path, _OLD)
    assert sweep_old_revisions_once(13, tmp_path) == len(first)
    # an older version that is still in use keeps what it compiles after that
    second = _cached_files(tmp_path, _OLD)
    assert sweep_old_revisions_once(13, tmp_path) == 0
    assert all(path.exists() for path in second)
    # the next revision sweeps again, and takes the marker of this one along
    assert sweep_old_revisions_once(14, tmp_path) == len(second)
    assert [path.name for path in tmp_path.glob(".swept-r*")] == [".swept-r14"]


_DAY = 24 * 60 * 60


def _age(paths: Sequence[Path], days: float) -> None:
    """Date the files back by the days."""
    when = time.time() - days * _DAY
    for path in paths:
        os.utime(path, (when, when))


def test_sweep_unused_removes_variants_not_used_for_the_days(tmp_path):
    """A variant whose index was not touched for the days goes with all its
    files, the lock last; a variant used since, and the files of a later
    revision, stay."""
    unused = _cached_files(tmp_path, _NOW.replace("0123456789abcdef", "aaaaaaaaaaaaaaaa"))
    used = _cached_files(tmp_path, _NOW)
    other_revision = _cached_files(tmp_path, _NEXT)
    _age(unused + other_revision, 8)
    _age(used[1:], 8)  # (the data of a variant used since is as old as it was compiled)
    assert sweep_unused(13, 7, tmp_path) == len(unused)
    assert not any(path.exists() for path in unused)
    assert all(path.exists() for path in used + other_revision)


def test_sweep_unused_removes_data_left_without_index(tmp_path):
    """The data files of a variant whose index is gone go by their own age."""
    old = _cached_files(tmp_path, _NOW)
    old[0].unlink()
    _age(old[1:], 8)
    young = _cached_files(tmp_path, _NOW.replace("0123456789abcdef", "bbbbbbbbbbbbbbbb"))
    young[0].unlink()
    assert sweep_unused(13, 7, tmp_path) == 2
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in young[1:])


def test_sweep_unused_leaves_variant_in_use_alone(tmp_path):
    """A variant whose lock another process holds is read or written beside
    the sweep, and stays."""
    files = _cached_files(tmp_path, _NOW)
    _age(files, 8)
    with open(files[2], "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        assert sweep_unused(13, 7, tmp_path) == 0
    assert all(path.exists() for path in files)


def test_sweep_unused_leaves_lone_lock_in_use_alone(tmp_path):
    """A lock with no file of its variant left goes by its own age, unless a
    process holds it."""
    lock = _cached_files(tmp_path, _NOW)[2]
    for path in tmp_path.iterdir():
        if path != lock:
            path.unlink()
    assert sweep_unused(13, 7, tmp_path) == 0
    _age([lock], 8)
    with open(lock, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        assert sweep_unused(13, 7, tmp_path) == 0
    assert lock.exists()
    assert sweep_unused(13, 7, tmp_path) == 1
    assert not lock.exists()


def test_sweep_old_revisions_leaves_variant_in_use_to_daily_sweep(tmp_path):
    """A variant of an older revision that a process of an older version holds
    stays, and goes with the daily sweep after - whatever its age."""
    old = _cached_files(tmp_path, _OLD)
    with open(old[2], "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        assert sweep_old_revisions(13, tmp_path) == 0
    assert all(path.exists() for path in old)
    assert sweep_unused(13, 7, tmp_path) == len(old)
    assert not any(path.exists() for path in old)


def test_purged_cache_is_a_miss_beside_a_call(tmp_path):
    """A directory purged beside a call makes the load a miss and the save a
    compile not cached - not an error of the call."""
    cache_file = _ProcessSafeCacheFile(
        cache_path=str(tmp_path / "cache"), filename_base="probe-purged", source_stamp="stamp"
    )
    cache_file.save("key", "compiled")
    shutil.rmtree(tmp_path / "cache")
    assert cache_file.load("key") is None
    cache_file.flush()
    (tmp_path / "cache").write_text("a file where the directory was")
    cache_file.save("key", "compiled")
    assert cache_file.load("key") is None


def test_cache_that_cannot_be_written_is_read(tmp_path):
    """A reader takes an existing lock for reading: a cache directory that
    cannot be written still hits."""
    cache = tmp_path / "cache"
    cache_file = _ProcessSafeCacheFile(cache_path=str(cache), filename_base="probe-read-only", source_stamp="stamp")
    cache_file.save("key", "compiled")
    cache.chmod(0o500)
    try:
        lock = Path(cache_file._lock_path())
        lock.chmod(0o400)
        assert cache_file.load("key") == "compiled"
    finally:
        cache.chmod(0o700)


def test_lock_removed_while_waited_for_is_opened_anew(tmp_path, monkeypatch):
    """A process that waited for a lock the sweep removed meanwhile locks the
    file under the path after it, the one every later process opens - not the
    removed one, which would leave two processes in the variant at once."""
    path = tmp_path / "probe.nbi.lock"
    path.write_text("")
    answers: list[bool] = []
    opened = Event()
    open_lock = jit._open_lock

    def open_and_tell(*args: Any) -> Any:
        handle = open_lock(*args)
        opened.set()
        return handle

    monkeypatch.setattr(jit, "_open_lock", open_and_tell)

    def wait_for_lock() -> None:
        with jit._advisory_lock(str(path), shared=False), open(path, "a+") as other:
            # a later process cannot take the lock under the path beside it
            try:
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                answers.append(True)
            else:
                answers.append(False)

    with open(path, "a+") as sweep:
        fcntl.flock(sweep.fileno(), fcntl.LOCK_EX)
        waiter = Thread(target=wait_for_lock)
        waiter.start()
        # the waiter opened the file before it is removed, and waits for the lock
        assert opened.wait(timeout=10)
        path.unlink()
        fcntl.flock(sweep.fileno(), fcntl.LOCK_UN)
    waiter.join(timeout=10)
    assert answers == [True]


def test_sweep_reads_last_use_again_under_lock(tmp_path):
    """A variant used between the first look of the sweep and its lock stays:
    the time of the last use is read again under the lock."""
    files = _cached_files(tmp_path, _NOW)
    looks: list[float] = []

    def is_unused_at_first_look(revision: int, last_use: float) -> bool:
        looks.append(last_use)
        return len(looks) == 1

    assert cache_module._sweep_variants(tmp_path, is_unused_at_first_look) == 0
    assert len(looks) == 2
    assert all(path.exists() for path in files)


def test_sweep_unused_daily_runs_once_a_day(tmp_path, monkeypatch):
    monkeypatch.delenv("NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS", raising=False)
    first = _cached_files(tmp_path, _NOW)
    _age(first, 8)
    assert sweep_unused_daily(13, tmp_path) == len(first)
    second = _cached_files(tmp_path, _NOW)
    _age(second, 8)
    assert sweep_unused_daily(13, tmp_path) == 0
    # a day later it sweeps again
    _age([tmp_path / ".swept-unused"], 1.5)
    assert sweep_unused_daily(13, tmp_path) == len(second)


def test_days_without_use_that_are_no_number_are_the_default(monkeypatch):
    for text in ("nan", "a week"):
        monkeypatch.setenv("NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS", text)
        assert cache_module.max_unused_days() == cache_module.DEFAULT_MAX_UNUSED_DAYS


def test_sweep_unused_daily_is_off_with_zero_days(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS", "0")
    files = _cached_files(tmp_path, _NOW)
    _age(files, 800)
    assert sweep_unused_daily(13, tmp_path) == 0
    assert all(path.exists() for path in files)


def test_hit_of_cache_marks_index_as_used(tmp_path):
    """A hit touches the index of the compile, the time the sweep goes by;
    within a day of the last touch, a hit writes nothing."""
    cache_file = _ProcessSafeCacheFile(cache_path=str(tmp_path), filename_base="probe-hit", source_stamp="stamp")
    cache_file.save("key", "compiled")
    index = Path(cache_file._index_path)
    _age([index], 3)
    assert cache_file.load("key") == "compiled"
    assert time.time() - index.stat().st_mtime < _DAY
    _age([index], 0.5)
    before = index.stat().st_mtime
    assert cache_file.load("key") == "compiled"
    assert index.stat().st_mtime == before
    # a miss marks nothing
    _age([index], 3)
    before = index.stat().st_mtime
    assert cache_file.load("other") is None
    assert index.stat().st_mtime == before


def test_cache_revision_is_revision_of_file_names():
    """The revision the sweep compares with is the one the kernels name their files with."""
    revision = cache_revision()
    checked = 0
    for dispatcher in _walk_dispatchers():
        cache = dispatcher._cache
        if isinstance(cache, NullCache):
            continue
        assert f"-r{revision}-" in cache._impl.filename_base
        checked += 1
    assert checked > 0


# The on-disk cache is shared by the workers of a parallel test run: numba
# writes the index of a cache file before the data file it announces, so
# concurrent writers of one cache can leave an index naming the machine code of
# another signature.  ``_ProcessSafeCacheFile`` excludes those writers from each
# other, which is only observable under contention - so this is the one place
# the suite writes one cache from several flows of control at once.  Threads
# rather than processes: ``flock`` excludes separate open file descriptions,
# which is what a writer holds, and a pytest worker is not safe to fork.

_workers = min(4, os.cpu_count() or 1)


_per_worker = 25


def _write(worker, count, cache_path):
    """Save ``count`` distinct signatures of one cache file, from one flow."""
    cache_file = _ProcessSafeCacheFile(
        cache_path=cache_path,
        filename_base="probe",
        source_stamp="stamp",
    )
    for index in range(count):
        cache_file.save(f"key-{worker}-{index}", (worker, index))


def test_every_key_of_contended_cache_names_machine(tmp_path):
    """No key of a raced cache may name another writer's machine code."""
    cache_path = str(tmp_path)
    threads = [Thread(target=_write, args=(worker, _per_worker, cache_path)) for worker in range(_workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    cache_file = _ProcessSafeCacheFile(cache_path=cache_path, filename_base="probe", source_stamp="stamp")
    assert len(cache_file._load_index()) == _workers * _per_worker
    for worker in range(_workers):
        for index in range(_per_worker):
            assert cache_file.load(f"key-{worker}-{index}") == (worker, index)


# ---------------------------------------------------------------------------
# The identity of the on-disk cache.  Numba keys its cache index by the
# signature, the machine and two hashes: of the bytecode and of the
# cloudpickled closure of the compiled function.  A dispatcher that reaches
# into such a closure with a uuid drawn fresh in every process moves the key
# of an already cached signature in every process - the cache gains one
# duplicate per signature and parallel kernel per run, without bound.
# What pins the uuid is ``njit_stable``; the tests below keep the pinning
# from decaying one module at a time.

_uuid4 = re.compile(rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


_pinned = re.compile(r"\A[0-9a-f]{16}\Z")


def _walk_dispatchers():
    """Every dispatcher of the numba backend, the ones only reachable
    through a closure included - the pickle of a closure descends into all
    of them and every one of them needs its uuid pinned."""
    seen: set[int] = set()
    found: list[Dispatcher] = []

    def push(obj):
        # tuples of dispatchers (the drivers of a factory) and dispatchers kept
        # in dicts count as reachable, the pickle of a cell follows them
        if isinstance(obj, Dispatcher):
            if id(obj) not in seen:
                seen.add(id(obj))
                found.append(obj)
        elif isinstance(obj, (tuple, list, set, frozenset)):
            for item in obj:
                push(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                push(item)

    queue = [npg_numba] + [
        importlib.import_module(f"numpy_groupies.npg_numba.{name}")
        for _, name, _ in sorted(pkgutil.walk_packages(npg_numba.__path__))
    ]
    while queue:
        item = queue.pop(0)
        if isinstance(item, ModuleType):
            # only the modules of this backend - the names a module imports
            # are followed as values, they are not walked as namespaces
            if not item.__name__.startswith("numpy_groupies.npg_numba"):
                continue
            queue.extend(value for _, value in sorted(vars(item).items()))
            continue
        push(item)
        if isinstance(item, Dispatcher):
            for cell in item.py_func.__closure__ or ():
                try:
                    push(cell.cell_contents)
                except ValueError:  # pragma: no cover - empty cell
                    pass
    return found


def _cell_contents(disp):
    """The contents of the non-empty closure cells of one dispatcher."""
    cells = []
    for cell in disp.py_func.__closure__ or ():
        try:
            cells.append(cell.cell_contents)
        except ValueError:  # pragma: no cover - empty cell
            pass
    return tuple(cells)


def test_jitted_callables_of_backend_are_pinned():
    """Every dispatcher of the backend carries the 16 hex digits of a pinned
    uuid - the 36 of a ``uuid4`` say it was drawn fresh in this process."""
    unpinned = sorted(
        f"{d.py_func.__module__}.{d.py_func.__qualname__}"
        for d in _walk_dispatchers()
        if not _pinned.match(str(d._uuid))
    )
    assert unpinned == []


def test_no_process_local_uuid_reaches_index_key_of_cache():
    """The cloudpickled closure of every cached dispatcher - the bytes the
    second hash of the index key covers - is free of a uuid of the draw."""
    leaks = sorted(
        f"{d.py_func.__module__}.{d.py_func.__qualname__}"
        for d in _walk_dispatchers()
        if d.py_func.__closure__ is not None
        and type(d._cache).__name__ != "NullCache"
        and _uuid4.search(dumps(_cell_contents(d)))
    )
    assert leaks == []


def test_dispatcher_without_pin_would_be_caught():
    """The two checks above are not vacuous: a dispatcher jitted without
    ``njit_stable`` right here leaks its draw into both of them."""

    @nb.njit
    def inner(x):
        return x + 1

    outer = njit_stable(lambda x: inner(x), name="probe_outer")
    assert not _pinned.match(str(inner._uuid))
    assert _uuid4.search(dumps(_cell_contents(outer))) is not None
    assert outer._uuid != str(inner._uuid)


def test_identity_of_dispatcher_is_same_in_every_process(tmp_path):
    """The identity of a dispatcher decides the name of its cache file.

    The identity covers the contents of the closure of the dispatcher, and
    its description has to be the same in every process: a python function
    carries its memory address, which differs from process to process - the
    cache file would get a new name in every run, the cache would never hit.

    The dispatcher is built from a file, in this process and in another one:
    the fingerprint covers the source of the function as well, and the
    source of a function given on the command line cannot be read.
    """
    script = tmp_path / "probe_identity.py"
    script.write_text(
        "from numpy_groupies.npg_numba.jit import njit_stable\n"
        "\n"
        "def build():\n"
        "    def helper(x):\n"
        "        return x + 1\n"
        "\n"
        "    def caller(x):\n"
        "        return helper(x)\n"
        "\n"
        "    return njit_stable(caller, name='probe_stable')\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        module = importlib.import_module("probe_identity")
        here = str(module.build()._uuid)
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("probe_identity", None)
    # the module is imported in the other process as well: the name of the
    # module is part of the identity, and a script run as __main__ carries
    # that name instead
    there = subprocess.run(
        [sys.executable, "-c", "import probe_identity; print(probe_identity.build()._uuid)"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(tmp_path),
    ).stdout.strip()
    assert here == there


# The identity of a dispatcher - and with it the key of its on-disk cache -
# has to cover the body of the overload implementation it reaches.  Numba
# compiles the implementation into the caller, and the source of the caller
# says nothing about it: a change of the implementation alone would leave the
# key untouched, and the stale artifact would be served - a correctly typed,
# silently wrong kernel.


def test_overload_implementations_are_registered():
    """Every overload of the backend is remembered by the package.

    The registry is what lets the identity of a dispatcher cover the body of
    the implementation it reaches.
    """

    for stub in (
        averaging._track_extrema,
        averaging._mean_limit_check,
        averaging._span_limit_check,
        averaging._mean_state,
        averaging._word_of_value,
        averaging._add_to_mean,
        averaging._answer_of_words,
        averaging._answer_mean_groups,
        averaging._combine_mean_states,
        averaging._mean_of_group,
    ):
        assert stub in _OVERLOADS, stub
    assert averaging._combine_std_states in _OVERLOADS


def test_dispatcher_identity_covers_overload_body(monkeypatch):
    """The body of an overload implementation is part of the identity.

    The fold of the dispersion is reached by the dispatcher of its caller -
    and the caller says nothing of the body of the implementation in its own
    source, so the identity has to cover it separately.
    """
    plain = njit_stable(averaging._std_combine)._uuid
    original = inspect.getsource

    def changed(func):
        source = original(func)
        if func is averaging._combine_std_states_overload:
            return source + "\n# a change of the body\n"
        return source

    monkeypatch.setattr(inspect, "getsource", changed)
    # the sources read before are kept by the package
    monkeypatch.setattr(jit, "_SOURCES", weakref.WeakKeyDictionary())
    assert njit_stable(averaging._std_combine)._uuid != plain


def test_identity_of_dispatcher_covers_nested_overload(monkeypatch):
    """The body of an overload behind an overload is part of the identity.

    The accumulate of the dispersion reaches the extrema through the
    overload of ``_accumulate_std`` - and numba inlines that implementation
    into the caller, with the body of ``_track_extrema`` in it.  The update
    itself says nothing of either body in its own source, so the walk of the
    identity has to follow the implementations it finds.
    """
    plain = njit_stable(averaging._std_update)._uuid
    original = inspect.getsource

    def changed(func):
        source = original(func)
        if func is averaging._track_extrema_overload:
            return source + "\n# a change of the body\n"
        return source

    monkeypatch.setattr(inspect, "getsource", changed)
    # the sources read before are kept by the package
    monkeypatch.setattr(jit, "_SOURCES", weakref.WeakKeyDictionary())
    assert njit_stable(averaging._std_update)._uuid != plain


# The identity of a dispatcher covers what numba compiles into its machine code
# beyond its own source: the helpers it calls, the classes of its states, the
# constants it reads - a change of any of them alone would otherwise serve the
# stale machine code of the callers.  The probes are packages of their own,
# written to files: the identity reads the sources, and a change is a new file.


def _probe_identity(tmp_path: Path, files: dict[str, str], caller: str = "caller") -> str:
    """The identity of the dispatcher of ``caller`` in the module ``probe_pkg.main``
    of a package made of the files (module name -> source)."""
    package = tmp_path / "probe_pkg"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text("")
    for name, source in files.items():
        (package / f"{name}.py").write_text(source)
    return _import_probe(tmp_path, lambda module: str(njit_stable(getattr(module, caller))._uuid))


def _import_probe(tmp_path: Path, answer: Callable[[ModuleType], str]) -> str:
    """The answer about ``probe_pkg.main`` imported from the files as they are
    now: without the bytecode of an import before (python tells a file by its
    second and its size, a rewrite within the second with as many bytes would
    load the old code) and without the hashes of the modules the package
    keeps (by the nanosecond and the size)."""
    linecache.clearcache()
    jit._MODULE_HASHES.clear()
    importlib.invalidate_caches()
    sys.path.insert(0, str(tmp_path))
    dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return answer(importlib.import_module("probe_pkg.main"))
    finally:
        sys.dont_write_bytecode = dont_write_bytecode
        sys.path.remove(str(tmp_path))
        for name in [name for name in sys.modules if name.split(".")[0] == "probe_pkg"]:
            del sys.modules[name]


_HELPERS = (
    "from typing import NamedTuple\n"
    "\n"
    "from numpy_groupies.npg_numba.jit import njit_stable\n"
    "\n"
    "SCALE = 2.0\n"
    "\n"
    "class State(NamedTuple):\n"
    "    total: float\n"
    "\n"
    "@njit_stable\n"
    "def pinned(x):\n"
    "    return x + 1.0\n"
    "\n"
    "def plain(x):\n"
    "    return x * 3.0\n"
)

_MAIN = (
    "import numba as nb\n"
    "import numpy as np\n"
    "\n"
    "from probe_pkg import helpers\n"
    "from probe_pkg.helpers import SCALE, State, pinned\n"
    "\n"
    "unpinned = nb.njit(helpers.plain)\n"
    "\n"
    "def caller(x):\n"
    "    return State(np.sqrt(pinned(x) * SCALE) + unpinned(x)).total\n"
    "\n"
    "def through_module(x):\n"
    "    return helpers.pinned(x)\n"
    "\n"
    "def with_default(x, scale=helpers.SCALE):\n"
    "    return x * scale\n"
    "\n"
    "HELPERS = (pinned, unpinned)\n"
    "\n"
    "def through_tuple(x):\n"
    "    return HELPERS[0](x)\n"
)


def test_identity_of_dispatcher_covers_what_it_reaches(tmp_path):
    """A change of a helper the dispatcher calls - pinned or not -, of the class
    of its state or of a constant it reads changes its identity; a change of a
    function it does not reach does not."""
    plain = _probe_identity(tmp_path, {"helpers": _HELPERS, "main": _MAIN})
    assert _probe_identity(tmp_path, {"helpers": _HELPERS, "main": _MAIN}) == plain
    changes = {
        "pinned helper": ("return x + 1.0", "return x + 2.0"),
        "unpinned helper": ("return x * 3.0", "return x * 4.0"),
        "class of the state": ("total: float", "total: float  # the sum"),
        "constant": ("SCALE = 2.0", "SCALE = 3.0"),
    }
    for change, (old, new) in changes.items():
        changed = _probe_identity(tmp_path, {"helpers": _HELPERS.replace(old, new), "main": _MAIN})
        assert changed != plain, change
    unreached = _HELPERS + "\ndef unreached(x):\n    return x\n"
    assert _probe_identity(tmp_path, {"helpers": unreached, "main": _MAIN}) == plain


def test_identity_of_dispatcher_covers_defaults_and_tuples_of_helpers(tmp_path):
    """A default numba freezes into the machine code, and the helpers in a tuple
    the dispatcher reads, are part of its identity."""
    files = {"helpers": _HELPERS, "main": _MAIN}
    changed = {"helpers": _HELPERS.replace("SCALE = 2.0", "SCALE = 3.25"), "main": _MAIN}
    assert _probe_identity(tmp_path, files, "with_default") != _probe_identity(tmp_path, changed, "with_default")
    changed = {"helpers": _HELPERS.replace("return x * 3.0", "return x * 4.0"), "main": _MAIN}
    assert _probe_identity(tmp_path, files, "through_tuple") != _probe_identity(tmp_path, changed, "through_tuple")


def test_identity_of_dispatcher_covers_helper_reached_through_module(tmp_path):
    """``helpers.pinned(x)`` reaches the helper through the attribute of a module."""
    files = {"helpers": _HELPERS, "main": _MAIN}
    plain = _probe_identity(tmp_path, files, "through_module")
    changed = {"helpers": _HELPERS.replace("return x + 1.0", "return x + 2.0"), "main": _MAIN}
    assert _probe_identity(tmp_path, changed, "through_module") != plain


def test_identity_of_dispatcher_covers_helper_defined_further_down(tmp_path):
    """A helper defined below its caller is not there yet when the caller is
    jitted at the import: the whole module stands for it, with what it imported
    from the package - a change of either changes the identity."""
    main = (
        "from numpy_groupies.npg_numba.jit import njit_stable\n"
        "\n"
        "from probe_pkg.helpers import pinned\n"
        "\n"
        "@njit_stable\n"
        "def caller(x):\n"
        "    return below(x)\n"
        "\n"
        "@njit_stable\n"
        "def below(x):\n"
        "    return pinned(x)\n"
    )

    def identity(helpers: str, main: str) -> str:
        package = tmp_path / "probe_pkg"
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_text("")
        (package / "helpers.py").write_text(helpers)
        (package / "main.py").write_text(main)
        return _import_probe(tmp_path, lambda module: str(module.caller._uuid))

    plain = identity(_HELPERS, main)
    assert identity(_HELPERS.replace("return x + 1.0", "return x + 2.0"), main) != plain
    assert identity(_HELPERS, main.replace("return pinned(x)", "return pinned(x) + 1")) != plain


def test_identity_of_dispatcher_covers_settings_of_numba(monkeypatch):
    """The level of the optimization of numba changes the machine code and is in
    no key of its cache."""
    plain = njit_stable(averaging._std_combine)._uuid
    monkeypatch.setattr(nb.config, "OPT", 0)
    assert njit_stable(averaging._std_combine)._uuid != plain


def test_identity_of_dispatcher_covers_minor_version_of_numpy_only(monkeypatch):
    """Numba tells the versions of numpy apart by the major and the minor one: a
    release of fixes keeps the identity, a minor release changes it."""
    monkeypatch.setattr(jit.np, "__version__", "2.5.0")
    plain = njit_stable(averaging._std_combine)._uuid
    monkeypatch.setattr(jit.np, "__version__", "2.5.7")
    assert njit_stable(averaging._std_combine)._uuid == plain
    monkeypatch.setattr(jit.np, "__version__", "2.6.0")
    assert njit_stable(averaging._std_combine)._uuid != plain


def test_index_naming_what_is_gone_is_a_miss(tmp_path):
    """An index whose pickle names a class that is gone (a rename) is read as an
    empty one - numba unpickles it before it checks the source stamp, and the
    error would break the call instead of compiling anew."""
    (tmp_path / "probe_gone.py").write_text("class Gone:\n    pass\n")
    sys.path.insert(0, str(tmp_path))
    try:
        gone = importlib.import_module("probe_gone")
        payload = pickle.dumps(("stamp", {"key": gone.Gone()}))
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("probe_gone", None)
    (tmp_path / "probe_gone.py").unlink()
    cache_file = _ProcessSafeCacheFile(cache_path=str(tmp_path), filename_base="probe-index", source_stamp="stamp")
    with open(cache_file._index_path, "wb") as handle:
        pickle.dump(cache_file._version, handle, protocol=-1)
        handle.write(payload)
    assert cache_file._load_index() == {}


def test_names_of_code_are_the_ones_dis_reads():
    """The names the identity reads from the bytecode directly are the ones
    ``dis`` tells, for every function of the package."""

    def read_by_dis(code: CodeType) -> tuple[frozenset[str], frozenset[str]]:
        loaded: set[str] = set()
        attributes: set[str] = set()
        pending = [code]
        while pending:
            current = pending.pop()
            for instruction in dis.get_instructions(current):
                if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
                    loaded.add(instruction.argval)
                elif instruction.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                    attributes.add(instruction.argval)
            pending.extend(const for const in current.co_consts if isinstance(const, CodeType))
        return frozenset(loaded), frozenset(attributes)

    codes = [
        obj.__code__
        for module in list(sys.modules.values())
        if getattr(module, "__name__", "").startswith("numpy_groupies")
        for obj in vars(module).values()
        if inspect.isfunction(obj)
    ]
    assert len(codes) > 300
    assert [code for code in codes if jit._names_of_code(code) != read_by_dis(code)] == []


def test_identities_are_the_same_with_every_seed_of_the_hashes(tmp_path):
    """The identities do not depend on the order of a set of strings, which
    differs per process (``PYTHONHASHSEED``): the walk of what a function
    reaches goes through the names in a fixed order, and the closures of the
    functions a factory made under one qualname are told apart by the way to
    them.  The probe reaches two of those through the functions of the package
    (the typing of mean and std), as a function of a user does."""
    probe = tmp_path / "probe_seed.py"
    probe.write_text(
        "import numpy_groupies.npg_numba as npg_numba\n"
        "\n"
        "def zscore(group_idx, values):\n"
        "    m = npg_numba.mean(group_idx, values)\n"
        "    s = npg_numba.std(group_idx, values)\n"
        "    return (values - m[group_idx]) / s[group_idx]\n"
    )
    script = (
        "import gc, importlib.util, sys\n"
        "import numba\n"
        "spec = importlib.util.spec_from_file_location('numpy_groupies.probe_seed', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "from numpy_groupies.npg_numba.jit import njit_stable\n"
        "uuids = [str(njit_stable(module.zscore)._uuid)]\n"
        "gc.collect()\n"
        "uuids += sorted(str(o._uuid) for o in gc.get_objects() if isinstance(o, numba.core.registry.CPUDispatcher))\n"
        "print(' '.join(uuids))\n"
    )
    answers = []
    for seed in ("1", "2", "3"):
        environment = dict(os.environ, PYTHONHASHSEED=seed)
        run = subprocess.run(
            [sys.executable, "-c", script, str(probe)], check=False, capture_output=True, text=True, env=environment
        )
        assert run.returncode == 0, run.stderr
        answers.append(run.stdout.split())
    assert len(answers[0]) > 100
    assert answers[0] == answers[1] == answers[2]


def test_stable_content_of_containers_partials_and_options_is_the_same_in_every_process():
    """A closure cell holding a dict, a set or a partial of functions is described
    without the addresses of the functions, and so are the options of a
    dispatcher with a set of flags."""

    def helper(x):
        return x

    for content in ({"b": helper, "a": helper}, {helper}, functools.partial(helper, 1, key=helper)):
        assert " at 0x" not in jit._stable_content(content)
    assert jit._describe_options({"fastmath": {"nnan", "ninf", "arcp"}}) == jit._describe_options(
        {"fastmath": frozenset(["arcp", "ninf", "nnan"])}
    ).replace("frozenset", "set")
