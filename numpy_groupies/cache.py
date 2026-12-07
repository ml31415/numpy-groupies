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

The module imports nothing but the standard library: the package has to be
importable without numpy.
"""

import os
import re
import shutil
import sys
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


# the revision in the name of a cache file (see ``njit_stable``), which the
# index, the data files and the lock of one function share
_FILE_REVISION = re.compile(r"-r(\d+)-[0-9a-f]{16}\.")

# the marker of a directory that was swept for a revision, the revision behind it
_SWEEP_MARKER = ".swept-r"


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
