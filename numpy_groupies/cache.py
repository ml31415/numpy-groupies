"""The cache of the compiled kernels of the numba backend.

Numba's own cache is never cleaned up and lives next to the source - in an
installation directory, where it survives uninstallation and leaves a broken
installation behind (numba #9312). This package therefore caches in a
directory of its own (``NUMBA_CACHE_DIR``, else numba's user-wide cache
directory); ``purge_cache()`` removes it and the next-to-source leftovers.

Numba never removes a compile either, and a compile that an older version of
the package left behind is never read again: the names of the cache files
carry the cache revision of the package (``npg_numba.jit``), which goes up
whenever the files of the revision before must not be read any more.
``sweep_old_revisions`` removes the files of the revisions before the running
one, and the numba backend asks for it once per revision.

Within a revision, a compile is named by the identity of its function as
well: a change of a numba setting, of the minor version of numpy or of a
helper makes new names, and the files of the names before are read no more
unless that setting or that numpy comes back.  ``sweep_unused`` removes the
ones not used for a week, and the numba backend asks for it once a day.

The module imports nothing but the standard library: the package has to be
importable without numpy.
"""

import contextlib
import os
import re
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

try:
    from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
except ImportError:  # pragma: no cover - windows
    flock = None  # type: ignore[assignment]


def numba_cache_dir() -> Path:
    """The directory the cached compiles of this package live in:
    ``NUMBA_CACHE_DIR`` if set, numba's user-wide cache directory otherwise,
    with a ``numpy_groupies`` subdirectory. Must be set before the import of
    the package, when the kernels are compiled.
    """
    root = os.environ.get("NUMBA_CACHE_DIR") or _user_cache_dir()
    return Path(root) / "numpy_groupies"


def _user_cache_dir() -> Path:
    """The user-wide cache directory, the way numba and pip place it:
    ``$XDG_CACHE_HOME``/``~/.cache`` on Linux, ``~/Library/Caches`` on macOS,
    ``%LOCALAPPDATA%`` on Windows - plus ``numba``.
    """
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "numba"


def _count_files(directory: Path) -> int:
    """The number of the files below a directory."""
    return sum(1 for path in directory.rglob("*") if path.is_file())


def package_dir() -> Path:
    """The directory of the package - its source tree, which holds the
    ``__pycache__`` leftovers of versions that cached next to their source.
    """
    return Path(__file__).parent


def purge_cache(cache_dir: Path | None = None, source_tree: Path | None = None) -> int:
    """Remove the cached compiles of this package - the package cache directory
    and the ``.nbi``/``.nbc`` leftovers in the source tree - leaving ``.pyc``
    files and other packages' caches alone. Returns the number of files
    removed.

    The two directories are the ones of the package by default.  Both can be
    named by the caller: the sweep is what a test of it asks for, and a test
    that swept the real directories would take the compiles of a run in flight
    away - the cache directory is the one every worker of that run writes into.
    """
    removed = 0
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    if cache.is_dir():
        before = _count_files(cache)
        shutil.rmtree(cache, ignore_errors=True)
        # count only the files that are really gone
        removed += before - _count_files(cache)
    tree = package_dir() if source_tree is None else Path(source_tree)
    for path in tree.rglob("*"):
        if not path.name.endswith((".nbi", ".nbc", ".nbi.lock")):
            continue
        try:
            path.unlink()
        except OSError:  # pragma: no cover - the file is gone
            continue
        removed += 1
    return removed


# the revision in the name of a cache file (see ``njit_stable``), which the
# index, the data files and the lock of one function share
_FILE_REVISION = re.compile(r"-r(\d+)-[0-9a-f]{16}\.")

# the marker of a directory that was swept for a revision, the revision behind it
_SWEEP_MARKER = ".swept-r"

# the variant of a function a cache file belongs to: the name up to the uuid,
# which the index, the data files and the lock of one variant share
_FILE_VARIANT = re.compile(r"^(.*-r(\d+)-[0-9a-f]{16})\.")

# the marker of the daily sweep of the variants not used for a while
_UNUSED_MARKER = ".swept-unused"

# the days a variant is kept without a use; the index of a variant is touched
# by a hit of it (``npg_numba.jit``) once a day at most
DEFAULT_MAX_UNUSED_DAYS = 7.0
_DAY = 24 * 60 * 60.0


def sweep_old_revisions(revision: int, cache_dir: Path | None = None) -> int:
    """Remove the cached compiles of the cache revisions before ``revision``.
    Returns the number of the files removed.

    A file that names no revision is no cached compile of the package and is
    left alone, and so are the files of a later revision: they belong to a
    newer version of the package that shares the directory.
    """
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    removed = 0
    try:
        entries = list(os.scandir(cache))
    except OSError:
        # no directory, nothing cached
        return 0
    for entry in entries:
        match = _FILE_REVISION.search(entry.name)
        if match is None or int(match.group(1)) >= revision:
            continue
        try:
            os.unlink(entry.path)
        except OSError:  # pragma: no cover - the file is gone, or not ours to remove
            continue
        removed += 1
    return removed


def sweep_old_revisions_once(revision: int, cache_dir: Path | None = None) -> int:
    """The sweep of the older revisions, once per revision and directory: a
    marker file says that it ran.  Never raises - a directory that cannot be
    written is a cache that is not swept.

    An older version of the package that is still in use beside this one
    compiles its kernels once more after the sweep, and keeps them: the next
    sweep is the one of the next revision.
    """
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    marker = cache / f"{_SWEEP_MARKER}{revision}"
    if marker.exists():
        return 0
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # the marker first: the processes that start beside this one find it
        # and leave the sweep to this one
        marker.touch()
        for other in cache.glob(f"{_SWEEP_MARKER}*"):
            swept = other.name[len(_SWEEP_MARKER) :]
            if swept.isdigit() and int(swept) < revision:
                other.unlink()
    except OSError:
        return 0
    return sweep_old_revisions(revision, cache)


def max_unused_days() -> float:
    """The days a variant of a compile is kept without a use:
    ``NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS`` if set, 7 otherwise; 0 or less
    keeps every variant."""
    try:
        return float(os.environ.get("NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS", DEFAULT_MAX_UNUSED_DAYS))
    except ValueError:
        return DEFAULT_MAX_UNUSED_DAYS


def is_current_lock(handle: IO[str], path: str | Path) -> bool:
    """Whether the lock file a handle holds is still the one under its path.

    The sweep removes the lock of a variant that has no files left: a process
    that opened it before and was given the lock after holds a file no other
    process opens any more, and has to open the path again.
    """
    try:
        held, current = os.fstat(handle.fileno()), os.stat(path)
    except OSError:
        return False
    return (held.st_dev, held.st_ino) == (current.st_dev, current.st_ino)


@contextlib.contextmanager
def _try_exclusive_lock(path: Path) -> Iterator[bool]:
    """The lock of a variant if no process holds it: whether it was taken.
    Without ``fcntl`` (windows) a removal of a file in use fails by itself."""
    if flock is None:  # pragma: no cover - windows
        yield True
        return
    try:
        handle = open(path, "a+")  # noqa: SIM115 - held across the yield
    except OSError:
        yield False
        return
    with handle:
        try:
            flock(handle.fileno(), LOCK_EX | LOCK_NB)
        except OSError:
            yield False
            return
        try:
            # (a lock another sweep removed meanwhile is none)
            yield is_current_lock(handle, path)
        finally:
            flock(handle.fileno(), LOCK_UN)


def sweep_unused(revision: int, max_days: float, cache_dir: Path | None = None) -> int:
    """Remove the variants of the compiles of ``revision`` not used for
    ``max_days``.  Returns the number of the files removed.

    A variant is the compile of one function with one identity - one numba
    setting, one minor version of numpy, one state of the helpers: the names
    of its files end in the same uuid.  Its index is touched by a use, so its
    age is the time since the last use.  A variant in use beside the sweep
    holds its lock and is left alone; the data files of a variant whose index
    is gone go by their own age.  A lock with no file of its variant left goes
    in a second pass (``_sweep_lone_locks``).  The files of the other revisions are left to
    ``sweep_old_revisions`` and to a newer version of the package.
    """
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    try:
        entries = list(os.scandir(cache))
    except OSError:
        # no directory, nothing cached
        return 0
    variants: dict[str, list[os.DirEntry[str]]] = {}
    for entry in entries:
        match = _FILE_VARIANT.match(entry.name)
        if match is not None and int(match.group(2)) == revision:
            variants.setdefault(match.group(1), []).append(entry)
    limit = time.time() - max_days * _DAY
    removed = 0
    for variant, files in sorted(variants.items()):
        index = cache / f"{variant}.nbi"
        try:
            last_use = index.stat().st_mtime
        except OSError:
            # no index: a data file left behind, old by its own age
            last_use = max(_modified(entry) for entry in files)
        if last_use >= limit:
            continue
        lock = cache / f"{variant}.nbi.lock"
        with _try_exclusive_lock(lock) as taken:
            if not taken:
                continue
            # the lock stays in this pass: the files of the variant may come
            # back beside the sweep; the second pass takes the locks left alone
            for entry in files:
                if entry.name != lock.name and _is_removed(Path(entry.path)):
                    removed += 1
    return removed + _sweep_lone_locks(cache, revision)


def _sweep_lone_locks(cache: Path, revision: int) -> int:
    """Remove the locks of ``revision`` whose variant has no other file left.

    The second pass of ``sweep_unused``: the lock is removed while it is held,
    and a process that opened it before takes the lock after the sweep, finds
    the file gone from its path and opens the path again
    (``is_current_lock``) - so no two processes ever hold two locks of one
    variant.  A variant whose files came back meanwhile keeps its lock.
    """
    try:
        names = {entry.name for entry in os.scandir(cache)}
    except OSError:  # pragma: no cover - the directory is gone
        return 0
    removed = 0
    for name in sorted(names):
        match = _FILE_VARIANT.match(name)
        if match is None or int(match.group(2)) != revision or not name.endswith(".nbi.lock"):
            continue
        variant = match.group(1)
        lock = cache / name
        with _try_exclusive_lock(lock) as taken:
            if not taken or _has_files(cache, variant, lock.name):
                continue
            if _is_removed(lock):
                removed += 1
    return removed


def _has_files(cache: Path, variant: str, lock_name: str) -> bool:
    """Whether a variant has a file beside its lock, as the directory is now."""
    try:
        return any(entry.name != lock_name and entry.name.startswith(f"{variant}.") for entry in os.scandir(cache))
    except OSError:  # pragma: no cover - the directory is gone
        return True


def _is_removed(path: Path) -> bool:
    """Remove a file, whether it was removed."""
    try:
        path.unlink()
    except OSError:  # pragma: no cover - the file is gone, or in use (windows)
        return False
    return True


def _modified(entry: os.DirEntry[str]) -> float:
    """The time a file was written last, 0 for one that is gone."""
    try:
        return entry.stat().st_mtime
    except OSError:  # pragma: no cover - removed beside the sweep
        return 0.0


def sweep_unused_daily(revision: int, cache_dir: Path | None = None) -> int:
    """The sweep of the variants not used for ``max_unused_days()``, once a
    day per directory: the time of a marker file says when it ran.  Never
    raises - a directory that cannot be written is a cache that is not swept.
    """
    max_days = max_unused_days()
    if max_days <= 0:
        return 0
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    marker = cache / _UNUSED_MARKER
    try:
        if time.time() - marker.stat().st_mtime < _DAY:
            return 0
    except OSError:
        pass  # never swept
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # the marker first: the processes that start beside this one find it
        # and leave the sweep to this one
        marker.touch()
    except OSError:
        return 0
    return sweep_unused(revision, max_days, cache)
