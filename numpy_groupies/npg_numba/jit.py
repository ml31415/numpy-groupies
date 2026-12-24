"""JIT plumbing: an njit wrapper with a deterministic on-disk cache identity.

Numba draws a dispatcher's uuid lazily from ``uuid.uuid4()`` and embeds it in its
cloudpickle representation, so closures over dispatchers hash to new bytes in
every process and the on-disk cache of the enclosing function never hits
(numba #6522).  Every jitted callable of this package goes through ``njit_stable``, except the loops
around a callable of the caller (``dispatching``), which are not cached on disk.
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

# the overload implementations, keyed by the function they overload: numba
# compiles them into the caller, so the fingerprint of a dispatcher covers them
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

# the cache revision, in the names of the cache files.  A change of the sources
# makes new names by itself (the uuid of ``njit_stable``); raise the revision
# only for a change no fingerprint sees: a kernel generated from a string, a
# function handed in at run time, a change in numba or numpy that keeps their
# versions.  Older revisions are removed at the first import of a new one
# (``cache.sweep_old_revisions``), unused names after a week
# (``cache.sweep_unused``).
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

    ``save`` writes the index before the data file, so two processes missing
    the same signature can name a key whose data file holds the other's
    machine code: a correctly typed, silently wrong kernel.  The lock makes
    ``save`` one transaction, and ``load`` takes it shared, so no writer
    recycles a data file number under a reader.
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
    """``nb.extending.overload`` with its options, the implementation kept in
    :data:`_OVERLOADS` for the fingerprints of the dispatchers that reach it."""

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
_GLOBAL_LOADS = {dis.opmap["LOAD_GLOBAL"]: 1, dis.opmap["LOAD_NAME"]: 0}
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
    if names is not None:
        return names
    loaded: set[str] = set()
    attributes: set[str] = set()
    pending = [code]
    while pending:
        current = pending.pop()
        _read_loads(current, loaded, attributes)
        pending.extend(const for const in current.co_consts if isinstance(const, CodeType))
    names = _NAMES_OF_CODE[code] = (frozenset(loaded), frozenset(attributes))
    return names


def _read_loads(code: CodeType, loaded: set[str], attributes: set[str]) -> None:
    """Add the names one code object loads as globals and reads as attributes
    to the two sets (its nested code objects not)."""
    co_names = code.co_names
    raw = code.co_code
    extended = 0
    for position in range(0, len(raw), 2):
        op = raw[position]
        arg = raw[position + 1] | extended
        extended = (arg << 8) if op == _EXTENDED_ARG else 0
        if op in _GLOBAL_LOADS:
            loaded.add(co_names[arg >> _GLOBAL_LOADS[op]])
        elif op in _ATTRIBUTE_LOADS:
            attributes.add(co_names[arg >> _ATTRIBUTE_LOADS[op]])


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

    Numba compiles what a function reaches into its machine code, while the
    key of its cache covers the bytecode of the function only.  So the
    identity of a dispatcher covers:

    - the uuid of a dispatcher it calls that was pinned (which covers what that
      one reaches), else the source of the dispatcher's function, followed on;
    - the body of an overload implementation it reaches, followed on (numba
      inlines it into the same machine code), and the function of the package
      it overloads, which the implementation may compile;
    - the source of a function or a class of the same package (the top level
      module), a function followed on;
    - the definition of an intrinsic of the package (numba emits the code it
      generates into the machine code), followed on;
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
    return _SourceWalk(func).walk()


class _SourceWalk:
    """The walk of ``_reached_sources`` from one function: what it found, by
    label, the functions still to walk and the objects seen."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self.package = func.__module__.split(".")[0]
        self.found: dict[str, str] = {}
        # the functions to walk, with the label of the way they were reached: a
        # function made by a factory has the qualname of all the others the
        # factory made, its closure is told apart by the way to it
        self.pending: list[tuple[str, Any]] = [(f"{func.__module__}.{func.__qualname__}", func)]
        self.seen: set[int] = set()

    def walk(self) -> list[str]:
        """The labels found with what they stand for, sorted by label."""
        while self.pending:
            path, current = self.pending.pop()
            if id(current) in self.seen:
                continue
            self.seen.add(id(current))
            self.walk_function(path, current)
        return [f"{label}: {self.found[label]}" for label in sorted(self.found)]

    def walk_function(self, path: str, current: Any) -> None:
        """What one function reaches through its global names, its defaults and its closure cells."""
        code = getattr(current, "__code__", None)
        if code is None:  # pragma: no cover - no python function
            return
        loaded, attributes = _names_of_code(code)
        globals_ = getattr(current, "__globals__", {})
        module = getattr(current, "__module__", None) or ""
        # (in an order that is the same in every process: the names sorted, not in
        # the order of a set of strings, which differs per process)
        for name in sorted(loaded):
            if name in globals_:
                self.reach(f"{module}.{name}", globals_[name], attributes)
            elif not hasattr(builtins, name) and f"module {module}" not in self.found:
                self.record_late_module(module, globals_)
        # the values of the defaults: numba freezes an omitted argument
        for position, default in enumerate(getattr(current, "__defaults__", None) or ()):
            self.reach(f"{path} default {position}", default, attributes)
        for keyword, default in sorted((getattr(current, "__kwdefaults__", None) or {}).items()):
            self.reach(f"{path} default {keyword}", default, attributes)
        for name, cell in zip(code.co_freevars, current.__closure__ or ()):
            try:
                content = cell.cell_contents
            except ValueError:  # pragma: no cover - empty cell
                continue
            self.reach(f"{path}.{name}", content, attributes)

    def record_late_module(self, module: str, globals_: dict[str, Any]) -> None:
        """A name defined further down the module: what it reaches is not known
        yet - the source of the whole module stands for it, and for what it may
        reach in other modules, everything the module imported from the package."""
        self.found[f"module {module}"] = _hash_of_module(module)
        for imported_name, imported in list(globals_.items()):
            if inspect.ismodule(imported):
                if imported.__name__.split(".")[0] == self.package:
                    self.found[f"module {imported.__name__}"] = _hash_of_module(imported.__name__)
            elif self.is_of_package(imported) and getattr(imported, "__module__", None) != module:
                self.reach(f"{module}.{imported_name}", imported, frozenset())

    def is_of_package(self, obj: Any) -> bool:
        """Whether the object comes from a module of the package of the walked function."""
        module = getattr(obj, "__module__", None)
        return isinstance(module, str) and module.split(".")[0] == self.package

    def reach(self, label: str, obj: Any, attributes: frozenset[str], modules: frozenset[str] = frozenset()) -> None:
        """Record what the object reached under the label stands for, and queue the functions to walk."""
        implementation = _OVERLOADS.get(obj) if _is_hashable(obj) else None
        if implementation is not None:
            # the body may reach an overload of its own - numba inlines it, so
            # it belongs to the identity too
            self.found[f"overload {label}"] = _source_of(implementation)
            self.pending.append((label, implementation))
            if not (inspect.isfunction(obj) and self.is_of_package(obj)):
                return
            # an implementation may compile the python function it overloads
            # (``kernel.checks``): its body and the constants it reads, the
            # memory of the machine among them, belong to the identity as well,
            # as the function of the package below
        # (a ufunc of numba keeps its dispatcher)
        obj = getattr(obj, "_dispatcher", obj)
        uuid = getattr(obj, "_uuid", None)
        py_func = getattr(obj, "py_func", None)
        if py_func is not None:
            # (a pinned uuid is 16 hex digits; one numba drew is a uuid4)
            if isinstance(uuid, str) and _PINNED_UUID.fullmatch(uuid):
                self.found[f"dispatcher {label}"] = uuid
            else:
                options = getattr(obj, "targetoptions", None)
                self.found[f"dispatcher {label}"] = f"{_source_of(py_func)}\n{_describe_options(options or {})}"
                self.pending.append((label, py_func))
            return
        if inspect.ismodule(obj):
            self.reach_module(obj, attributes, modules)
            return
        if isinstance(obj, functools.partial):
            self.reach(f"{label}.func", obj.func, attributes, modules)
            for position, argument in enumerate((*obj.args, *obj.keywords.values())):
                self.reach(f"{label}.{position}", argument, attributes, modules)
            return
        definition = getattr(obj, "_defn", None)
        if inspect.isfunction(definition) and self.is_of_package(definition):
            # an intrinsic of the package: numba emits the code its definition
            # generates into the caller
            self.found[f"intrinsic {label}"] = _source_of(definition)
            self.pending.append((label, definition))
            return
        if inspect.isfunction(obj) or isinstance(obj, type):
            self.reach_function_or_class(label, obj)
            return
        if isinstance(obj, (tuple, list)) and _describe_constant(obj) is None:
            # a tuple of functions or of dispatchers (a list as well, which
            # numba reads as a reflected list); a container is walked once,
            # one that holds itself does not spin the walk
            if id(obj) in self.seen:
                return
            self.seen.add(id(obj))
            for position, item in enumerate(obj):
                self.reach(f"{label}[{position}]", item, attributes, modules)
            return
        constant = _describe_constant(obj)
        if constant is not None:
            self.found[f"constant {label}"] = constant

    def reach_module(self, module: Any, attributes: frozenset[str], modules: frozenset[str]) -> None:
        """The objects of the attributes the code reads, for a module of the package."""
        # (the modules on the way stop a cycle of modules that import each other)
        if module.__name__.split(".")[0] != self.package or module.__name__ in modules:
            return
        for attribute in sorted(attributes):
            if attribute in vars(module):
                self.reach(
                    f"{module.__name__}.{attribute}", vars(module)[attribute], attributes, modules | {module.__name__}
                )

    def reach_function_or_class(self, label: str, obj: Any) -> None:
        """The source of a function or a class of the package, a function followed on."""
        if not self.is_of_package(obj):
            return
        self.found[f"source {label}"] = _source_of(obj)
        if inspect.isfunction(obj):
            self.pending.append((label, obj))
            return
        # the classes it derives from, of the package (the methods are in the source)
        for base in obj.__mro__[1:]:
            if self.is_of_package(base):
                self.found[f"source {label}.{base.__qualname__}"] = _source_of(base)


def intrinsic_stable(definition: Callable[..., Any]) -> Any:
    """``nb.extending.intrinsic`` with a uuid derived from its definition.

    Numba draws the uuid of an intrinsic from ``uuid.uuid1()`` and pickles it
    with every closure that reaches the intrinsic, so the index key of each
    cached caller would differ per process and never hit (the same as for a
    dispatcher, see ``njit_stable``).
    """
    intrinsic: Any = nb.extending.intrinsic(definition)
    fingerprint = "\n".join([definition.__module__, definition.__qualname__, inspect.getsource(definition)])
    intrinsic._set_uuid(hashlib.sha256(fingerprint.encode()).hexdigest()[:16])
    return intrinsic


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


def _describe_closure(func: Callable[..., Any]) -> list[str]:
    """The descriptions of the closure cells of a function, the same in every process."""
    cells = []
    for cell in func.__closure__ or ():
        try:
            content = cell.cell_contents
        except ValueError:  # pragma: no cover - empty cell
            content = "<empty cell>"
        # dispatchers were wrapped earlier and carry their pinned
        # uuid, closures are created in order
        cells.append(_stable_content(content))
    return cells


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
    """``nb.njit`` with disk caching and a uuid derived from a fingerprint.

    The fingerprint (module, qualname, source, options, closure,
    ``_reached_sources``) is the same in every process, so closures over
    dispatchers hash alike and the on-disk cache hits (numba #6522).  Usable as
    ``njit_stable(func, **options)``, ``@njit_stable`` or
    ``@njit_stable(**options)``.

    ``name`` becomes the qualname before the fingerprint and the mangled
    symbol: two functions that differ only in their closure would share a
    symbol, and a cached one would bind its calls into the other's
    environment.  The blocks that differ per operation pass one.
    """

    def wrap(func: Callable[..., Any]) -> Any:
        if name is not None:
            # both fingerprint and mangled symbol read the qualname - the rename
            # has to happen before nb.njit is reached
            func.__qualname__ = func.__name__ = name
        disp: Any = nb.njit(func, cache=cache, **options)
        fingerprint = "\n".join(
            [
                func.__module__,
                func.__qualname__,
                inspect.getsource(func),
                _describe_options(options),
                repr(_describe_closure(func)),
                *_reached_sources(func),
                # the numpy the kernels are compiled against (the version
                # of numba is in the key of its cache already), and the
                # settings of numba that change the machine code
                f"numpy {_numpy_feature_version()}",
                repr([getattr(nb.config, setting, None) for setting in _NUMBA_SETTINGS]),
            ]
        )
        uuid = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
        # a cache directory of the package, not beside the source, which
        # would outlive an uninstall (numba #9312); one that cannot be made
        # is a miss of every load and a skip of every save (_ProcessSafeCacheFile)
        cache_path = numba_cache_dir()
        with contextlib.suppress(OSError):
            cache_path.mkdir(parents=True, exist_ok=True)
        try:
            disp._set_uuid(uuid)
            # the revision and the uuid in the file names: numba keys them by
            # module and qualname only
            cache_impl = disp._cache._impl
            cache_impl._filename_base = f"{cache_impl._filename_base}-r{_cache_revision}-{uuid}"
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
