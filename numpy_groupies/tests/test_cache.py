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

import importlib
import inspect
import os
import pkgutil
import re
import subprocess
import sys
from collections.abc import Sequence
from inspect import signature
from pathlib import Path
from threading import Thread
from types import ModuleType

import numba as nb
from numba.core.caching import NullCache
from numba.core.dispatcher import Dispatcher
from numba.core.serialize import dumps

import numpy_groupies
from numpy_groupies import npg_numba
from numpy_groupies.cache import (
    numba_cache_dir,
    package_dir,
    purge_cache,
    sweep_old_revisions,
    sweep_old_revisions_once,
)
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
    wanted = numba_cache_dir()
    checked = 0
    for dispatcher in _walk_dispatchers():
        cache = dispatcher._cache
        if isinstance(cache, NullCache):
            # the cache is switched off - there is nothing to check then
            continue
        assert cache._cache_path == wanted
        assert cache._cache_file._cache_path == wanted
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

_workers = min(4, os.cpu_count())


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
        # tuples of dispatchers (the pass structures) and dispatchers kept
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

    for stub in (averaging._track_extrema, averaging._mean_limit_check, averaging._span_limit_check):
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
    assert njit_stable(averaging._std_update)._uuid != plain
