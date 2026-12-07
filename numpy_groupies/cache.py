"""The cache of the compiled kernels of the numba backend.

Numba's own cache is never cleaned up and lives next to the source - in an
installation directory, where it survives uninstallation and leaves a broken
installation behind (numba #9312). This package therefore caches in a
directory of its own (``NUMBA_CACHE_DIR``, else numba's user-wide cache
directory); ``purge_cache()`` removes it and the next-to-source leftovers.

Numba never removes a compile either: a new version of the package names its
files anew and leaves the ones of the version before behind, megabytes with
every upgrade.  ``sweep_stale_cache`` removes the files that no function of
the running package names and that nothing has touched for a month, and the
numba backend asks for it once a day.

The module imports nothing but the standard library: the package has to be
importable without numpy.
"""

import os
import re
import shutil
import sys
import time
from collections.abc import Collection
from pathlib import Path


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


# a cached compile is stale when no function of the running package names it
# and nothing has read or written it for this long.  The age keeps the files
# of another installation alive that shares the directory - another version in
# another environment, whose functions this process cannot know - and the ones
# of the functions that are built with the first call of them only.
STALE_AFTER_SECONDS = 30 * 24 * 3600

# the sweep runs at most this often: the marker file carries the time of the last one
_SWEEP_EVERY_SECONDS = 24 * 3600
_SWEEP_MARKER = ".swept"

# the name of a cache file up to the fingerprint of its function, which the
# index, the data files and the lock of one function share (see ``njit_stable``)
_FILE_BASE = re.compile(r"^(.+-r\d+-[0-9a-f]{16})\.")


def sweep_stale_cache(
    live_bases: Collection[str],
    cache_dir: Path | None = None,
    now: float | None = None,
) -> int:
    """Remove the cached compiles no function of the running package names
    and nothing has touched for ``STALE_AFTER_SECONDS``.  Returns the number
    of the files removed.

    ``live_bases`` are the file names of the functions of this process, up to
    their fingerprint.  A file that is no cached compile of the package - one
    whose name carries no fingerprint - is left alone.  The age of a file is
    the later of its last read and its last write: where the file system
    records no reads, a file that is still read by another installation is
    removed a month after it was written, and compiled once more.
    """
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    moment = time.time() if now is None else now
    removed = 0
    try:
        entries = list(os.scandir(cache))
    except OSError:
        # no directory, nothing cached
        return 0
    for entry in entries:
        match = _FILE_BASE.match(entry.name)
        if match is None or match.group(1) in live_bases:
            continue
        try:
            status = entry.stat()
            if moment - max(status.st_atime, status.st_mtime) < STALE_AFTER_SECONDS:
                continue
            os.unlink(entry.path)
        except OSError:  # pragma: no cover - the file is gone, or not ours to remove
            continue
        removed += 1
    return removed


def sweep_stale_cache_daily(
    live_bases: Collection[str], cache_dir: Path | None = None, now: float | None = None
) -> int:
    """The sweep of the stale compiles, at most once a day: the marker file
    of the directory carries the time of the last one.  Never raises - a
    directory that cannot be written is a cache that is not swept."""
    cache = numba_cache_dir() if cache_dir is None else Path(cache_dir)
    moment = time.time() if now is None else now
    marker = cache / _SWEEP_MARKER
    try:
        if moment - marker.stat().st_mtime < _SWEEP_EVERY_SECONDS:
            return 0
    except OSError:
        # no marker: the directory was never swept
        pass
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # the marker first: the processes that start beside this one find it
        # and leave the sweep to this one
        marker.touch()
        os.utime(marker, (moment, moment))
    except OSError:
        return 0
    return sweep_stale_cache(live_bases, cache, moment)
