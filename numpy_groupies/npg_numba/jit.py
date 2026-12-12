"""JIT plumbing: an njit wrapper with a deterministic on-disk cache identity.

Numba draws a dispatcher's uuid lazily from ``uuid.uuid4()`` and embeds it in its
cloudpickle representation, so closures over dispatchers hash to new bytes in
every process and the on-disk cache of the enclosing function never hits
(numba #6522).  Every jitted callable of this package goes through ``njit_stable``.
"""

import builtins
import contextlib
import dis
import functools
import hashlib
import inspect
import os
import pickle
import re
import sys
import time
import weakref
from collections.abc import Callable, Generator
from types import CodeType
from typing import IO, Any, TypeVar, overload

import numba as nb
import numpy as np
from numba.core import caching

from numpy_groupies.cache import is_current_lock, numba_cache_dir

# Overload implementations, keyed by the function they overload.  Numba compiles
# the implementation body into the caller, so a dispatcher's identity (and cache
# key) would not change when only the implementation does - the stale, correctly
# typed but wrong kernel would be served.  The registry lets the fingerprint of
# a dispatcher cover the implementations it may reach.
_OVERLOADS: dict[Any, Any] = {}

# the decorated function is a dispatcher keeping the python signature - the
# overloads below hand it through ``njit_stable``, like ``nb.njit`` does
_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])

# windows has no flock - Optional so the no-op fallback below is an honest annotation
flock: Callable[[int, int], None] | None

try:
    from fcntl import LOCK_EX, LOCK_SH, LOCK_UN, flock
except ImportError:  # pragma: no cover - windows
    flock = None

# Cache revision, folded into the on-disk cache file names below.  The identity
# of a dispatcher (its uuid, also in the names) covers what numba compiles into
# its machine code: its source, its closure, the helpers, overloads, classes
# and constants it reaches (see _reached_sources), the major and minor version
# of numpy and the settings of numba; numba itself keys by its version and the
# machine.  An index naming a class that is gone is read as a miss
# (_ProcessSafeCacheFile).  So a change of the sources makes new names by
# itself, and the revision is no longer raised for that.  The files of the
# names before are removed a week after their last use
# (``numpy_groupies.cache.sweep_unused``).
#
# What is left for the revision: a change that no identity sees - a kernel
# generated from a string, a function handed in at run time, a change in numba
# or numpy that keeps their versions.  The files of the older revisions are
# removed with the first import of the new one, the ones in use then with the
# daily sweep after (``numpy_groupies.cache.sweep_old_revisions``).
_cache_revision = "21"


def cache_revision() -> int:
    """The cache revision of the package: the files of the revisions before it
    are never read again (see ``numpy_groupies.cache.sweep_old_revisions``)."""
    return int(_cache_revision)


@contextlib.contextmanager
def _advisory_lock(path: str, shared: bool) -> Generator[None, None, None]:
    """An advisory whole-file lock on *path*; a no-op without ``fcntl`` (windows)."""
    if flock is None:  # pragma: no cover - windows
        yield
        return
    while True:
        # ``a+`` creates the lock file without truncating an existing one; a
        # reader takes an existing one for reading, so a cache that cannot be
        # written is still read
        with _open_lock(path, shared) as handle:
            flock(handle.fileno(), LOCK_SH if shared else LOCK_EX)
            if not is_current_lock(handle, path):
                # the sweep removed the lock while this process waited for it
                # (``numpy_groupies.cache.sweep_unused``): the processes after
                # it open another file under the path, and so does this one
                flock(handle.fileno(), LOCK_UN)
                continue
            try:
                yield
            finally:
                flock(handle.fileno(), LOCK_UN)
            return


def _open_lock(path: str, shared: bool) -> IO[str]:
    """The lock file under the path, opened for a reader or a writer."""
    if shared:
        with contextlib.suppress(FileNotFoundError):
            return open(path)
    return open(path, "a+")


class _ProcessSafeCacheFile(caching.IndexDataCacheFile):
    """Numba's index-and-data cache file with the writers of one machine excluded.

    ``IndexDataCacheFile.save`` writes the index announcing a data file number
    and only then the data file, so two processes missing the same signature
    both pick number 1, and whichever index write came last names a key whose
    ``.1.nbc`` holds the *other* process' machine - a correctly typed, silently
    wrong kernel (it showed up as one or two mismatching cells in the numba
    column of the test suite).  The lock covers all of ``save`` so index and
    data are written as one transaction, and ``load`` shared so no writer
    recycles a data file number (a source edit empties the index and makes
    every number look free) while a reader is still reading it.
    """

    def _load_index(self) -> Any:
        # an index whose pickle names a class or a function that is gone (a
        # rename) raises while numba unpickles it - before it checks the source
        # stamp - and would break the call; it is a miss instead, and the next
        # save writes the index anew
        try:
            return super()._load_index()
        except (AttributeError, ImportError, pickle.UnpicklingError, EOFError, TypeError, ValueError, IndexError):
            return {}

    def _lock_path(self) -> str:
        return os.path.join(self._cache_path, f"{self._index_name}.lock")

    def save(self, key: Any, data: Any) -> None:
        # the cache dir may be gone: ``purge_cache()`` removes it while another
        # process is still compiling into it
        # - and the lock or a file of the save may go with it, or the directory
        # cannot be written: the compile is not cached then, and the call goes on
        with contextlib.suppress(OSError):
            os.makedirs(self._cache_path, exist_ok=True)
            with _advisory_lock(self._lock_path(), shared=False):
                # numba's caching is not annotated: the call is made for its effect
                super().save(key, data)

    def load(self, key: Any) -> Any:
        try:
            with _advisory_lock(self._lock_path(), shared=True):
                data = super().load(key)
        except OSError:
            # a lock that cannot be opened (the directory purged beside the
            # call, or one that cannot be written) is a miss
            return None
        if data is not None:
            _touch_used(self._index_path)
        return data

    def flush(self) -> None:
        with contextlib.suppress(OSError), _advisory_lock(self._lock_path(), shared=False):
            # the caching of numba is not annotated - see the save above
            super().flush()


def _touch_used(index_path: str) -> None:
    """Mark the index of a compile as used, once a day at most: the sweep of
    the compiles not used for a while (``numpy_groupies.cache.sweep_unused``)
    goes by its time.  A cache that cannot be written is not swept either."""
    with contextlib.suppress(OSError):
        if time.time() - os.stat(index_path).st_mtime > _TOUCH_INTERVAL:
            os.utime(index_path)


# the time between two marks of a use of a compile: a day, far below the time a
# compile is kept without a use
_TOUCH_INTERVAL = 24 * 60 * 60.0


def register_overload(func: Any, **options: Any) -> Callable[[Any], Any]:
    """``nb.extending.overload``, with the implementation remembered.

    The registration itself is numba's, with its options (``inline``); the
    package keeps the implementation so the identity of the dispatchers that
    may reach it covers its body - without that, a change of the
    implementation alone leaves the cache key untouched and the stale artifact
    is served (see :data:`_OVERLOADS`).
    """

    def register(implementation: Any) -> Any:
        _OVERLOADS[func] = implementation
        return nb.extending.overload(func, **options)(implementation)

    return register


def _stable_content(content: Any) -> str:
    """A description of a closure cell that is the same in every process.

    ``repr`` of a python function carries its memory address, so the fingerprint
    would differ per process, the cache file would get a new name in every run
    and never hit.  A dispatcher contributes its pinned uuid, a python function
    its module, qualname and source hash (a body change must invalidate), and
    everything else its repr.
    """

    if isinstance(content, (tuple, list)):
        # (the repr of a tuple of functions carries their addresses)
        return f"{type(content).__name__}({', '.join(_stable_content(item) for item in content)})"
    if isinstance(content, dict):
        items = sorted((repr(key), _stable_content(value)) for key, value in content.items())
        return f"dict({', '.join(f'{key}: {value}' for key, value in items)})"
    if isinstance(content, (set, frozenset)):
        return f"{type(content).__name__}({', '.join(sorted(_stable_content(item) for item in content))})"
    if isinstance(content, functools.partial):
        keywords = _stable_content(content.keywords)
        return f"partial({_stable_content(content.func)}, {_stable_content(content.args)}, {keywords})"
    uuid = getattr(content, "_uuid", None)
    if isinstance(uuid, str):
        return uuid
    module = getattr(content, "__module__", None)
    qualname = getattr(content, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        try:
            source = inspect.getsource(content)
        except (OSError, TypeError):  # pragma: no cover - a source that cannot be read
            source = ""
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        return f"{module}.{qualname}:{digest}"
    return repr(content)


# the names a code object loads as globals and the names it reads as attributes,
# including its nested code objects (one per def or comprehension, in co_consts)
_NAMES_OF_CODE: dict[CodeType, tuple[frozenset[str], frozenset[str]]] = {}

# the sources of the functions and classes reached, by the object (a source is
# read once per object; held weakly - the functions of the kernels built on
# demand, with what their closures hold, must not live on for it)
_SOURCES: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()

# the hashes of the sources of the modules, by name and the time and size of the
# file - the fallback for a name a function loads that is not defined yet when
# its dispatcher is made
_MODULE_HASHES: dict[tuple[str, int, int], str] = {}

# the constants a kernel may read: numba freezes the value of a global at the
# compile, so the value is part of the identity
_CONSTANT_TYPES = (bool, int, float, complex, str, bytes, type(None), np.generic, np.dtype)

# the opcodes that load a global and read an attribute, with the shift of their
# argument to the index of the name (see _names_of_code)
_EXTENDED_ARG = dis.opmap["EXTENDED_ARG"]
_GLOBAL_LOADS = {dis.opmap["LOAD_GLOBAL"]: 1 if sys.version_info >= (3, 11) else 0, dis.opmap["LOAD_NAME"]: 0}
_ATTRIBUTE_LOADS = {dis.opmap["LOAD_ATTR"]: 1 if sys.version_info >= (3, 12) else 0}
if "LOAD_METHOD" in dis.opmap:  # (an opcode of 3.11, a pseudo-op never in the bytes after it)
    _ATTRIBUTE_LOADS[dis.opmap["LOAD_METHOD"]] = 0

# the uuid of a dispatcher pinned by njit_stable
_PINNED_UUID = re.compile(r"[0-9a-f]{16}")

# the settings of numba that change the machine code and are in no key of its cache
_NUMBA_SETTINGS = (
    "OPT",
    "BOUNDSCHECK",
    "LOOP_VECTORIZE",
    "SLP_VECTORIZE",
    "ENABLE_AVX",
    "DEBUGINFO_DEFAULT",
    "EXTEND_VARIABLE_LIFETIMES",
)


def _names_of_code(code: CodeType) -> tuple[frozenset[str], frozenset[str]]:
    """The names a code object loads as globals and reads as attributes.

    Read from the bytecode directly - ``dis.get_instructions`` took a fifth of
    the import of the package.  The argument of ``LOAD_GLOBAL`` (3.11 on) and
    of ``LOAD_ATTR`` (3.12 on) carries a flag in its lowest bit.
    """
    names = _NAMES_OF_CODE.get(code)
    if names is None:
        loaded: set[str] = set()
        attributes: set[str] = set()
        pending = [code]
        while pending:
            current = pending.pop()
            co_names = current.co_names
            raw = current.co_code
            extended = 0
            for position in range(0, len(raw), 2):
                op = raw[position]
                arg = raw[position + 1] | extended
                extended = (arg << 8) if op == _EXTENDED_ARG else 0
                if op in _GLOBAL_LOADS:
                    loaded.add(co_names[arg >> _GLOBAL_LOADS[op]])
                elif op in _ATTRIBUTE_LOADS:
                    attributes.add(co_names[arg >> _ATTRIBUTE_LOADS[op]])
            pending.extend(const for const in current.co_consts if isinstance(const, CodeType))
        names = _NAMES_OF_CODE[code] = (frozenset(loaded), frozenset(attributes))
    return names


def _source_of(obj: Any) -> str:
    """The source of a function or a class, "" where it cannot be read."""
    try:
        known = _SOURCES.get(obj)
    except TypeError:  # (no weak reference to it)
        known = None
    if known is not None:
        return known
    try:
        source = inspect.getsource(obj)
    except (OSError, TypeError):  # a source that cannot be read: generated or built in
        fields = getattr(obj, "_fields", None)
        source = repr(fields) if fields is not None else ""
    with contextlib.suppress(TypeError):
        _SOURCES[obj] = source
    return source


def _hash_of_module(name: str) -> str:
    """The hash of the source of a module, "" where it cannot be read."""
    module = sys.modules.get(name)
    try:
        stat = os.stat(module.__file__)  # type: ignore[union-attr, arg-type]
        key = (name, stat.st_mtime_ns, stat.st_size)
    except (AttributeError, TypeError, OSError):  # pragma: no cover - a module without a file
        return ""
    digest = _MODULE_HASHES.get(key)
    if digest is None:
        try:
            source = inspect.getsource(module)  # type: ignore[arg-type]
        except (OSError, TypeError):  # pragma: no cover - a module without source
            source = ""
        digest = _MODULE_HASHES[key] = hashlib.sha256(source.encode()).hexdigest()[:16]
    return digest


def _describe_constant(value: Any) -> str | None:
    """The value of a constant a kernel may read, None if it is no constant."""
    if isinstance(value, _CONSTANT_TYPES):
        return repr(value)
    if isinstance(value, tuple):
        parts = [_describe_constant(part) for part in value]
        return None if any(part is None for part in parts) else f"({', '.join(parts)})"  # type: ignore[arg-type]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:  # (numba cannot freeze it, and its bytes are pointers)
            return f"array {value.dtype} {value.shape}"
        digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()[:16]
        return f"array {value.dtype} {value.shape} {digest}"
    return None


def _reached_sources(func: Callable[..., Any]) -> list[str]:
    """What the machine code of the function depends on beyond its own source.

    Numba compiles what a function reaches into its machine code - the jitted
    helpers it calls, the overload implementations, the classes of its states,
    the values of the globals it reads - while the key of the cache covers the
    bytecode of the function itself only.  A change of a helper alone would
    keep serving the stale, correctly typed but wrong machine code of the
    callers that inlined the old one.  So the identity of a dispatcher covers:

    - the uuid of a dispatcher it calls that was pinned (which covers what that
      one reaches), else the source of the dispatcher's function, followed on;
    - the body of an overload implementation it reaches, followed on (numba
      inlines it into the same machine code);
    - the source of a function or a class of the same package (the top level
      module), a function followed on;
    - the value of a constant (numba freezes it at the compile), and of an
      array;
    - for a module of the package, the objects of the attributes the code reads;
    - for a name not defined yet when the dispatcher is made (a helper defined
      further down), the source of the whole module and what it imported from
      the package (the helper may reach that).

    Reached through global names or closure cells, in the nested code objects as
    well.  Objects of other packages (numpy, numba) contribute nothing: their
    versions are in the identity instead.  Functions already seen stop the
    walk, so a cycle cannot spin it forever.
    """
    package = func.__module__.split(".")[0]
    found: dict[str, str] = {}
    # the functions to walk, with the label of the way they were reached: a
    # function made by a factory has the qualname of all the others the
    # factory made, its closure is told apart by the way to it
    pending: list[tuple[str, Any]] = [(f"{func.__module__}.{func.__qualname__}", func)]
    seen: set[int] = set()

    def is_of_package(obj: Any) -> bool:
        module = getattr(obj, "__module__", None)
        return isinstance(module, str) and module.split(".")[0] == package

    def reach(label: str, obj: Any, attributes: frozenset[str], modules: frozenset[str] = frozenset()) -> None:
        implementation = _OVERLOADS.get(obj) if _is_hashable(obj) else None
        if implementation is not None:
            # the body may reach an overload of its own - numba inlines it, so
            # it belongs to the identity too
            found[f"overload {label}"] = _source_of(implementation)
            pending.append((label, implementation))
            return
        # (a ufunc of numba keeps its dispatcher)
        obj = getattr(obj, "_dispatcher", obj)
        uuid = getattr(obj, "_uuid", None)
        py_func = getattr(obj, "py_func", None)
        if py_func is not None:
            # (a pinned uuid is 16 hex digits; one numba drew is a uuid4)
            if isinstance(uuid, str) and _PINNED_UUID.fullmatch(uuid):
                found[f"dispatcher {label}"] = uuid
            else:
                options = getattr(obj, "targetoptions", None)
                found[f"dispatcher {label}"] = f"{_source_of(py_func)}\n{_describe_options(options or {})}"
                pending.append((label, py_func))
            return
        if inspect.ismodule(obj):
            # (the modules on the way stop a cycle of modules that import each other)
            if obj.__name__.split(".")[0] == package and obj.__name__ not in modules:
                for attribute in sorted(attributes):
                    if attribute in vars(obj):
                        reach(f"{obj.__name__}.{attribute}", vars(obj)[attribute], attributes, modules | {obj.__name__})
            return
        if isinstance(obj, functools.partial):
            reach(f"{label}.func", obj.func, attributes, modules)
            for position, argument in enumerate((*obj.args, *obj.keywords.values())):
                reach(f"{label}.{position}", argument, attributes, modules)
            return
        if inspect.isfunction(obj) or isinstance(obj, type):
            if is_of_package(obj):
                found[f"source {label}"] = _source_of(obj)
                if inspect.isfunction(obj):
                    pending.append((label, obj))
                else:
                    # the classes it derives from, of the package (the methods
                    # are in the source)
                    for base in obj.__mro__[1:]:
                        if is_of_package(base):
                            found[f"source {label}.{base.__qualname__}"] = _source_of(base)
            return
        if isinstance(obj, (tuple, list)) and _describe_constant(obj) is None:
            # a tuple of functions or of dispatchers (a list as well, which
            # numba reads as a reflected list); a container is walked once,
            # one that holds itself does not spin the walk
            if id(obj) in seen:
                return
            seen.add(id(obj))
            for position, item in enumerate(obj):
                reach(f"{label}[{position}]", item, attributes, modules)
            return
        constant = _describe_constant(obj)
        if constant is not None:
            found[f"constant {label}"] = constant

    # (in an order that is the same in every process: the names sorted, not in
    # the order of a set of strings, which differs per process)
    while pending:
        path, current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        code = getattr(current, "__code__", None)
        if code is None:  # pragma: no cover - no python function
            continue
        loaded, attributes = _names_of_code(code)
        globals_ = getattr(current, "__globals__", {})
        module = getattr(current, "__module__", None) or ""
        for name in sorted(loaded):
            if name in globals_:
                reach(f"{module}.{name}", globals_[name], attributes)
            elif not hasattr(builtins, name) and f"module {module}" not in found:
                # a name defined further down the module: what it reaches is
                # not known yet - the source of the whole module stands for
                # it, and for what it may reach in other modules, everything
                # the module imported from the package
                found[f"module {module}"] = _hash_of_module(module)
                for imported_name, imported in list(globals_.items()):
                    if inspect.ismodule(imported):
                        if imported.__name__.split(".")[0] == package:
                            found[f"module {imported.__name__}"] = _hash_of_module(imported.__name__)
                    elif is_of_package(imported) and getattr(imported, "__module__", None) != module:
                        reach(f"{module}.{imported_name}", imported, frozenset())
        # the values of the defaults: numba freezes an omitted argument
        for position, default in enumerate(getattr(current, "__defaults__", None) or ()):
            reach(f"{path} default {position}", default, attributes)
        for keyword, default in sorted((getattr(current, "__kwdefaults__", None) or {}).items()):
            reach(f"{path} default {keyword}", default, attributes)
        for name, cell in zip(code.co_freevars, current.__closure__ or ()):
            try:
                content = cell.cell_contents
            except ValueError:  # pragma: no cover - empty cell
                continue
            reach(f"{path}.{name}", content, attributes)
    return [f"{label}: {found[label]}" for label in sorted(found)]


def _describe_options(options: dict[str, Any]) -> str:
    """The options of a dispatcher, the same in every process: a value is
    described as a closure cell is (a set of the fast math flags sorted - its
    repr follows the order of its hashes -, a callable without its address)."""
    return repr(sorted((key, _stable_content(value)) for key, value in options.items()))


def _numpy_feature_version() -> str:
    """The major and minor version of numpy: numba tells the versions of numpy
    apart by those two only (``numba.np.numpy_support.numpy_version``), so a
    release of fixes compiles nothing anew."""
    return ".".join(np.__version__.split(".")[:2])


def _is_hashable(obj: Any) -> bool:
    try:
        hash(obj)
    except TypeError:
        return False
    return True


@overload
def njit_stable(py_func: _FuncT, cache: bool = True, name: str | None = None, **options: Any) -> _FuncT: ...
@overload
def njit_stable(
    py_func: None = None, cache: bool = True, name: str | None = None, **options: Any
) -> Callable[[_FuncT], _FuncT]: ...
def njit_stable(
    py_func: Callable[..., Any] | None = None,
    cache: bool = True,
    name: str | None = None,
    **options: Any,
) -> Any:
    """``nb.njit`` plus a deterministic dispatcher identity.

    A pinned content-derived uuid keeps closures over dispatchers hashing to the
    same bytes in every process, so the on-disk cache of the enclosing function
    hits instead of growing with duplicate entries (numba #6522; measured against
    numba 0.68: a cached caller's index survives unpinned closures, but the
    dispatcher-level keys do not - direct driver calls recompile in every
    process).  The fingerprint covers module, qualname, source, options,
    closure contents and what the function reaches (``_reached_sources``), so
    dispatchers from the same factory lines for different operations get
    distinct identities, while the unnamed no-ops of
    ``kernel.build.build_kernel`` share one.  Usable as ``njit_stable(func,
    **options)`` or ``@njit_stable`` / ``@njit_stable(**options)``; disk caching
    on by default (``cache=True``), which is the point of this wrapper.

    A ``name`` keyword is not passed on to numba - it becomes the qualname,
    before fingerprinting and before numba mangles the symbol from module,
    qualname and signature.  Two functions that differ only in their closure
    share a symbol, and a dispatcher loaded from the on-disk cache would then
    bind its calls into the environment of the other - correct types, wrong
    results.  Blocks that differ per operation pass their name; see
    ``kernel.build.build_kernel``.
    """

    def wrap(func: Callable[..., Any]) -> Any:
        if name is not None:
            # both fingerprint and mangled symbol read the qualname - the rename
            # has to happen before nb.njit is reached
            func.__qualname__ = func.__name__ = name
        disp: Any = nb.njit(func, cache=cache, **options)
        try:
            cells = []
            if func.__closure__ is not None:
                for cell in func.__closure__:
                    try:
                        content = cell.cell_contents
                    except ValueError:  # pragma: no cover - empty cell
                        content = "<empty cell>"
                    # dispatchers were wrapped earlier and carry their pinned
                    # uuid, closures are created in order
                    cells.append(_stable_content(content))
            fingerprint = "\n".join(
                [
                    func.__module__,
                    func.__qualname__,
                    inspect.getsource(func),
                    _describe_options(options),
                    repr(cells),
                    *_reached_sources(func),
                    # the numpy the kernels are compiled against (the version
                    # of numba is in the key of its cache already), and the
                    # settings of numba that change the machine code
                    f"numpy {_numpy_feature_version()}",
                    repr([getattr(nb.config, setting, None) for setting in _NUMBA_SETTINGS]),
                ]
            )
            uuid = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
            disp._set_uuid(uuid)
            # cache file names with the revision and the uuid: the numba
            # defaults key by module and qualname only, and the machine code of
            # a function depends on more than its own bytecode (see
            # _reached_sources).  The uuid separates same-named functions
            # whose sources or whose helpers changed - the
            # index key only covers the bytecode and closure bytes, and two
            # versions differing only in a constant (which lives in co_consts,
            # not co_code) would otherwise share an index and load each other's
            # compiled artifacts.
            cache_impl = disp._cache._impl
            cache_impl._filename_base = f"{cache_impl._filename_base}-r{_cache_revision}-{uuid}"
            # the cache lives in a package directory, not next to the source:
            # numba never cleans its cache up, and beside an installed package
            # it would survive uninstallation and break it (numba #9312).
            cache_path = numba_cache_dir()
            cache_path.mkdir(parents=True, exist_ok=True)
            disp._cache._cache_path = cache_path
            disp._cache._cache_file = _ProcessSafeCacheFile(
                cache_path=cache_path,
                filename_base=cache_impl.filename_base,
                source_stamp=cache_impl.locator.get_source_stamp(),
            )
        except Exception:  # noqa: BLE001 - any numba internals change must degrade to no caching
            # without a stable uuid the closure hash differs in every process,
            # the cache could never hit and would grow unboundedly (numba #6522)
            disp._cache = caching.NullCache()
        return disp

    if py_func is None:
        return wrap
    return wrap(py_func)
