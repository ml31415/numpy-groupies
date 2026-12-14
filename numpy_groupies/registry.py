"""Names, aliases and single-lookup dispatch for the functions of the package.

The names and their properties come from ``numpy_groupies.functions``; the default sentinel and its
resolution in ``numpy_groupies.fills``.  This module must not import numpy:
the pure python implementation loads before numpy is known to be available.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, cast

from numpy_groupies.functions import FUNCTIONS, default_fill_values

if TYPE_CHECKING:
    from numpy_groupies.typing import AScalar


# the names of the functions, as the table of the package lists them
funcs_common = list(FUNCTIONS)

funcs_no_separate_nan = frozenset(name for name, spec in FUNCTIONS.items() if not spec.nan_variant)

funcs_collecting = frozenset(["array"])


# fmt: off
FuncName: TypeAlias = Literal[
    "add",
    "all",
    "allnan",
    "amax",
    "amin",
    "and",
    "any",
    "anynan",
    "argmax",
    "argmin",
    "array",
    "asort",
    "asorted",
    "count",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "dsort",
    "first",
    "last",
    "len",
    "max",
    "maximum",
    "nannunique",
    "mean",
    "median",
    "min",
    "minimum",
    "mode",
    "multiply",
    "nanall",
    "nanany",
    "nanargmax",
    "nanargmin",
    "nancummax",
    "nancummin",
    "nancumprod",
    "nancumsum",
    "nanfirst",
    "nanlast",
    "nanlen",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nanpercentile",
    "nanprod",
    "nanquantile",
    "nanskew",
    "nankurt",
    "nanstd",
    "nansum",
    "nansumofsquares",
    "nantrapezoid",
    "nanvar",
    "or",
    "skew",
    "kurt",
    "kurtosis",
    "percentile",
    "plus",
    "prod",
    "product",
    "quantile",
    "rsorted",
    "sort",
    "sorted",
    "splice",
    "split",
    "std",
    "sum",
    "sumofsquares",
    "times",
    "topk",
    "trapezoid",
    "var",
    "nunique",
]
# fmt: on


_alias_str = {
    "or": "any",
    "and": "all",
    "add": "sum",
    "count": "len",
    "plus": "sum",
    "multiply": "prod",
    "product": "prod",
    "times": "prod",
    "amax": "max",
    "maximum": "max",
    "amin": "min",
    "minimum": "min",
    "split": "array",
    "splice": "array",
    "sorted": "sort",
    "asort": "sort",
    "asorted": "sort",
    "rsorted": "sort",
    "dsort": "sort",
    "kurtosis": "kurt",
}


_alias_builtin: dict[str | Callable[..., object], str] = {
    all: "all",
    any: "any",
    len: "len",
    max: "max",
    min: "min",
    sum: "sum",
    sorted: "sort",
    slice: "array",
    list: "array",
}


# the functions of numpy that are functions of the package, by their names in
# numpy - ``np.sum`` is the sum.  Named and not held: this module imports no
# numpy, and an implementation takes them of the numpy it has
_NUMPY_ALIASES: dict[str, str] = {
    "add": "sum",
    "sum": "sum",
    "any": "any",
    "all": "all",
    "multiply": "prod",
    "prod": "prod",
    "amin": "min",
    "min": "min",
    "minimum": "min",
    "amax": "max",
    "max": "max",
    "maximum": "max",
    "argmax": "argmax",
    "argmin": "argmin",
    "mean": "mean",
    "median": "median",
    "quantile": "quantile",
    "percentile": "percentile",
    "std": "std",
    "var": "var",
    "array": "array",
    "asarray": "array",
    "sort": "sort",
    "cumsum": "cumsum",
    "cumprod": "cumprod",
    "nansum": "nansum",
    "nanprod": "nanprod",
    "nanmean": "nanmean",
    "nanmedian": "nanmedian",
    "nanquantile": "nanquantile",
    "nanpercentile": "nanpercentile",
    "nanvar": "nanvar",
    "nanmax": "nanmax",
    "nanmin": "nanmin",
    "nanstd": "nanstd",
    "nanargmax": "nanargmax",
    "nanargmin": "nanargmin",
    "nancumsum": "nancumsum",
    "trapezoid": "trapezoid",
}


def get_numpy_aliasing(numpy_module: ModuleType) -> dict[str | Callable[..., object], str]:
    """The functions of ``numpy_module`` that name a function of the package
    (``np.trapezoid`` only where numpy has it, 2.0 on)."""
    return {getattr(numpy_module, attr): name for attr, name in _NUMPY_ALIASES.items() if hasattr(numpy_module, attr)}


@functools.cache
def _numpy_aliasing_of(numpy_module: ModuleType) -> dict[str | Callable[..., object], str]:
    """``get_numpy_aliasing`` of one numpy, built once."""
    return get_numpy_aliasing(numpy_module)


def resolve_numpy_function(func: object) -> str | None:
    """The name of the function of the package a function of numpy stands
    for, or None - asked of the numpy the caller imported, so that the pure
    python implementation answers ``np.argmax`` as the argmax, as every other
    implementation does, without a numpy of its own: a caller who hands in a
    function of numpy has numpy loaded."""
    numpy_module = sys.modules.get("numpy")
    if numpy_module is None or not can_name_a_function(func):
        return None
    return _numpy_aliasing_of(numpy_module).get(cast("Callable[..., object]", func))


def get_aliasing(*extra: dict[str | Callable[..., object], str]) -> dict[str | Callable[..., object], str]:
    """Map strings and functions to the canonical function names,
    e.g. ``alias['add'] = 'sum'`` and ``alias[sorted] = 'sort'``.  Import time only.
    """
    alias: dict[str | Callable[..., object], str] = {k: k for k in funcs_common}
    alias.update(_alias_str)
    alias.update((fn, fn) for fn in _alias_builtin.values())
    alias.update(_alias_builtin)
    for d in extra:
        alias.update(d)
    alias.update((k, k) for k in set(alias.values()))
    # Treat nan-functions as firstclass member and add them directly
    for key in set(alias.values()):
        if key not in funcs_no_separate_nan and not key.startswith("nan"):
            key = "nan" + key
            alias[key] = key
    return alias


# alias table without objects, so the pure python backend can use it without
# numpy; numpy-based backends add their function aliases
aliasing_py = get_aliasing()


def can_name_a_function(obj: object) -> bool:
    """Whether ``obj`` can be a dict key (and so name a function): an object
    defining ``__eq__`` without ``__hash__`` cannot, nor can a list or dict.
    """
    return type(obj).__hash__ is not None


def resolve_name(func: Any, aliasing: Mapping[str | Callable[..., object], str] = aliasing_py) -> str | None:
    """The canonical name of ``func``, or ``None`` where it names no function."""
    return aliasing.get(func) if can_name_a_function(func) else None


def fill_value_key(func: str | Callable[..., AScalar]) -> str:
    """Map a function (name, alias or callable) onto a ``default_fill_values`` key."""
    name = resolve_name(func)
    if name is None:
        # a custom callable is keyed by its __name__ (often absent: a lambda,
        # a bound method)
        name = getattr(func, "__name__", "")
    if name not in default_fill_values and str(name).startswith("nan"):
        # nan-variants fill like their plain counterparts
        name = name[3:]
    return name


def function_names() -> list[str]:
    """All function names: plain ones and their nan variants (functions without
    a separate nan variant appear once).
    """
    names = list(funcs_common)
    names += ["nan" + name for name in funcs_common if name not in funcs_no_separate_nan]
    return names


def merge_tables(families: Sequence[Any], table: str) -> dict[str, Any]:
    """The tables of the families of a backend in one, by the name of the function.

    Every family module names its operations in a table of the given name. A
    function belongs to one family: a name that two of them register is
    refused instead of letting the later one win.
    """
    merged: dict[str, Any] = {}
    for family in families:
        for name, operation in getattr(family, table, {}).items():
            if name in merged:
                raise ValueError(f"The function {name!r} is registered twice, the second time in {family.__name__}")
            merged[name] = operation
    return merged


def add_nan_forms(op_dict: Mapping[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
    """The table of a backend with the nan form of every function beside it.

    The nan form of a function is the operation itself, called under the name
    that makes the driver leave the nans out - but for the functions without a
    nan form, and the ones that register a nan form of their own.
    """
    table = dict(op_dict)
    for name, op in op_dict.items():
        if name not in funcs_no_separate_nan and not name.startswith("nan"):
            table.setdefault("nan" + name, op)
    return table


def missing_impl_error(name: str | Callable[..., AScalar]) -> Exception:
    """The error for a function that is known but not implemented by this backend."""
    if isinstance(name, str) and name.startswith("nan") and name[3:] in funcs_no_separate_nan:
        return ValueError(f"{name[3:]} does not have a nan-version")
    return NotImplementedError("No such function available")


def custom_callable(func: Any) -> Callable[..., AScalar]:
    """The callable behind a ``func`` that is no key of the dispatch table,
    or an error if it is no callable either.  Cold path only.
    """
    if callable(func):
        return cast("Callable[..., AScalar]", func)
    raise ValueError(f"func {func} is neither a valid function string nor a callable object")


def build_dispatch(
    op_dict: Mapping[str, Callable[..., Any]],
    aliasing: Mapping[Any, str],
    temporal_op_dict: Mapping[str, Callable[..., Any]] | None = None,
) -> dict[Any, Resolved]:
    """Fuse an aliasing and the implementation tables for single-lookup dispatch:
    each alias holds the canonical name plus the numeric and temporal ops.
    ``(name, None)`` marks an unimplemented name (``missing_impl_error``); the
    temporal op is None where the numeric op handles temporal input itself.
    """
    return {
        alias: Resolved(name, op_dict.get(name), (temporal_op_dict or {}).get(name)) for alias, name in aliasing.items()
    }


class Resolved(NamedTuple):
    """What a func resolved to: canonical name (or caller's own callable), plus
    the numeric and temporal ops - each None where the backend has none.
    """

    funcname: str | Callable[..., AScalar]
    op: Callable[..., Any] | None
    temporal_op: Callable[..., Any] | None = None


class Registry(dict[str | Callable[..., object], Resolved]):
    """One backend's registry: every alias holds the canonical name and the
    implementation (None where unimplemented).  One plain-subscript lookup
    answers known names and caller callables alike - the latter through
    ``__missing__``, and ``custom`` for funcs that cannot be dict keys at all.
    """

    def __init__(
        self,
        op_dict: Mapping[str, Callable[..., Any]],
        aliasing: Mapping[str | Callable[..., object], str],
        custom: Callable[..., Resolved],
        temporal_op_dict: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        super().__init__(build_dispatch(op_dict, aliasing, temporal_op_dict))
        self._custom_factory = custom

    def __missing__(self, key: Any) -> Resolved:
        """Resolve an unknown key: the same lookup as a known name, via the factory."""
        return self._custom_factory(key)

    def custom(self, func: Any) -> Resolved:
        """Resolve a func that cannot be a dict key (no ``__hash__``), via the factory."""
        return self._custom_factory(func)
