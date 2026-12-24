"""The cache of the compiled kernels of the numba implementation.

Numba's cache lives next to the source and is never cleaned up (numba #9312), so the package caches in
its own directory: ``NUMBA_CACHE_DIR``, else numba's user-wide cache directory.  ``purge_cache()``
removes it and the leftovers next to the source.

The cache file names carry the cache revision of the package (``npg_numba.jit``) and the identity of
the function (numba settings, numpy minor version, helpers).  ``sweep_old_revisions`` removes older
revisions (once per revision: ``sweep_old_revisions_once``); ``sweep_unused`` removes variants unused for
``max_unused_days()`` days, 7 by default (once a day: ``sweep_unused_daily``).

Imports only the standard library: the package has to be importable without numpy.
"""

import contextlib
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO

try:
    from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
except ImportError:  # pragma: no cover - windows
    flock = None  # type: ignore[assignment]


def numba_cache_dir() -> Path:
    """The cache directory of the package: ``numpy_groupies`` below ``NUMBA_CACHE_DIR`` or numba's
    user-wide cache directory.  Set before the import of the package."""
    root = os.environ.get("NUMBA_CACHE_DIR") or _user_cache_dir()
    return Path(root) / "numpy_groupies"


def _resolve_cache_dir(cache_dir: Path | None) -> Path:
    """The cache directory a caller named, the one of the package by default."""
    return numba_cache_dir() if cache_dir is None else Path(cache_dir)


def _user_cache_dir() -> Path:
    """Numba's user-wide cache directory: ``numba`` below the platform's cache directory."""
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
    """The source tree of the package, where numba's own cache writes its ``.nbi``/``.nbc`` files."""
    return Path(__file__).parent


def purge_cache(cache_dir: Path | None = None, source_tree: Path | None = None) -> int:
    """The number of files removed: the package cache directory and the ``.nbi``, ``.nbc`` and ``.nbi.lock`` leftovers
    in the source tree (both the package's by default).

    No lock is taken: purge with no other process of the package running.
    """
    removed = 0
    cache = _resolve_cache_dir(cache_dir)
    if cache.is_dir():
        before = _count_files(cache)
        shutil.rmtree(cache, ignore_errors=True)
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


# the marker of a sweep for a revision, the revision behind it
_SWEEP_MARKER = ".swept-r"

# the variant of a cache file: the name up to the uuid, shared by its index, data files and lock
_FILE_VARIANT = re.compile(r"^(.*-r(\d+)-[0-9a-f]{16})\.")

# the marker of the daily sweep of the variants not used for a while
_UNUSED_MARKER = ".swept-unused"

# the days a variant is kept unused; a hit touches its index (``npg_numba.jit``) once a day at most
DEFAULT_MAX_UNUSED_DAYS = 7.0
_DAY = 24 * 60 * 60.0


def sweep_old_revisions(revision: int, cache_dir: Path | None = None) -> int:
    """The number of files removed: the compiles of the revisions before ``revision``.

    Files of no or of a later revision stay; a variant locked by another process is left to
    ``sweep_unused``.
    """
    cache = _resolve_cache_dir(cache_dir)
    return _sweep_variants(cache, lambda variant_revision, last_use: variant_revision < revision)


def sweep_old_revisions_once(revision: int, cache_dir: Path | None = None) -> int:
    """``sweep_old_revisions`` once per revision and directory (a marker file); never raises."""
    cache = _resolve_cache_dir(cache_dir)
    marker = cache / f"{_SWEEP_MARKER}{revision}"
    if marker.exists():
        return 0
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # the marker first, so processes starting beside this one leave the sweep to it
        marker.touch()
        for other in cache.glob(f"{_SWEEP_MARKER}*"):
            swept = other.name[len(_SWEEP_MARKER) :]
            if swept.isdigit() and int(swept) < revision:
                other.unlink()
    except OSError:
        return 0
    return sweep_old_revisions(revision, cache)


def max_unused_days() -> float:
    """``NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS``, 7 by default or for no number; 0 or less, or ``inf``,
    keeps every variant."""
    try:
        days = float(os.environ.get("NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS", DEFAULT_MAX_UNUSED_DAYS))
    except ValueError:
        return DEFAULT_MAX_UNUSED_DAYS
    return DEFAULT_MAX_UNUSED_DAYS if math.isnan(days) else days


def is_current_lock(handle: IO[str], path: str | Path) -> bool:
    """Whether the lock file a handle holds is still the one under its path (a sweep may have removed it)."""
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
    """The number of files removed: the variants of ``revision`` unused for ``max_days``, and the ones of
    older revisions.

    A variant is the compile of one function with one identity (its files share a uuid); a use touches
    its index.  A locked variant stays; files of a later revision stay.
    """
    cache = _resolve_cache_dir(cache_dir)
    limit = time.time() - max_days * _DAY
    return _sweep_variants(
        cache,
        lambda variant_revision, last_use: (
            variant_revision < revision or (variant_revision == revision and last_use < limit)
        ),
    )


def _sweep_variants(cache: Path, is_unused: Callable[[int, float], bool]) -> int:
    """The number of files removed: the variants ``is_unused`` names by revision and last use.

    A variant goes under its lock (taken if free), the lock last, so a process that opened it before
    reopens the path (``is_current_lock``).  The last use is read again under the lock.
    """
    try:
        entries = list(os.scandir(cache))
    except OSError:
        return 0
    variants: dict[str, list[os.DirEntry[str]]] = {}
    revisions: dict[str, int] = {}
    for entry in entries:
        match = _FILE_VARIANT.match(entry.name)
        if match is not None:
            variants.setdefault(match.group(1), []).append(entry)
            revisions[match.group(1)] = int(match.group(2))
    removed = 0
    for variant, files in sorted(variants.items()):
        if not is_unused(revisions[variant], _last_use(cache, variant, files)):
            continue
        removed += _remove_variant(cache, variant, files, revisions[variant], is_unused)
    return removed


def _remove_variant(
    cache: Path,
    variant: str,
    files: list[os.DirEntry[str]],
    revision: int,
    is_unused: Callable[[int, float], bool],
) -> int:
    """The number of files of a variant removed under its lock: none where another process holds the
    lock or the variant was used meanwhile, else all of them, the lock last."""
    lock = cache / f"{variant}.nbi.lock"
    with _try_exclusive_lock(lock) as taken:
        if not taken or not is_unused(revision, _last_use(cache, variant, files)):
            return 0
        removed = sum(_is_removed(Path(entry.path)) for entry in files if entry.name != lock.name)
        if _is_removed(lock) and any(entry.name == lock.name for entry in files):
            removed += 1
        return removed


def _last_use(cache: Path, variant: str, files: list[os.DirEntry[str]]) -> float:
    """The time a variant was used last: of its index, else of its newest file."""
    try:
        return (cache / f"{variant}.nbi").stat().st_mtime
    except OSError:
        return max(_modified(entry) for entry in files)


def _is_removed(path: Path) -> bool:
    """Whether the file was removed (it is removed here)."""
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
    """``sweep_unused`` with ``max_unused_days()`` once a day per directory (a marker file); never raises."""
    max_days = max_unused_days()
    if max_days <= 0:
        return 0
    cache = _resolve_cache_dir(cache_dir)
    marker = cache / _UNUSED_MARKER
    try:
        if time.time() - marker.stat().st_mtime < _DAY:
            return 0
    except OSError:
        pass  # never swept
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # the marker first, so processes starting beside this one leave the sweep to it
        marker.touch()
    except OSError:
        return 0
    return sweep_unused(revision, max_days, cache)
