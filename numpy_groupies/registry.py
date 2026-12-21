"""Names, aliases and single-lookup dispatch for the functions of the package.

The names and their properties come from ``numpy_groupies.functions``.  This module must not import
numpy: the pure python implementation loads before numpy is known to be available.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, cast

from numpy_groupies.functions import FUNCTIONS, default_fill_values
from numpy_groupies.validation import FUNC_NOT_A_FUNCTION, FUNCTION_NOT_AVAILABLE, NO_NAN_VERSION

if TYPE_CHECKING:
    from numpy_groupies.typing import AScalar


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


# the numpy functions that are functions of the package, by name (this module imports no numpy)
_NUMPY_ALIASES: dict[str, str] = {
    **{
        name: name
        for name in [
            "sum",
            "any",
            "all",
            "prod",
            "min",
            "max",
            "argmax",
            "argmin",
            "mean",
            "median",
            "quantile",
            "percentile",
            "std",
            "var",
            "array",
            "sort",
            "cumsum",
            "cumprod",
            "nansum",
            "nanprod",
            "nanmean",
            "nanmedian",
            "nanquantile",
            "nanpercentile",
            "nanvar",
            "nanmax",
            "nanmin",
            "nanstd",
            "nanargmax",
            "nanargmin",
            "nancumsum",
            "trapezoid",
        ]
    },
    "add": "sum",
    "multiply": "prod",
    "amin": "min",
    "minimum": "min",
    "amax": "max",
    "maximum": "max",
    "asarray": "array",
}


def get_numpy_aliasing(numpy_module: ModuleType) -> dict[str | Callable[..., object], str]:
    """The functions of ``numpy_module`` that name a function of the package."""
    return {getattr(numpy_module, attr): name for attr, name in _NUMPY_ALIASES.items()}


@functools.cache
def _numpy_aliasing_of(numpy_module: ModuleType) -> dict[str | Callable[..., object], str]:
    """``get_numpy_aliasing`` of one numpy, built once."""
    return get_numpy_aliasing(numpy_module)


def resolve_numpy_function(func: object) -> str | None:
    """The name of the package function a numpy function stands for, or None.  Looked up in the numpy
    the caller imported (``sys.modules``), so pure python answers ``np.argmax`` without importing numpy."""
    numpy_module = sys.modules.get("numpy")
    if numpy_module is None or not can_name_a_function(func):
        return None
    return _numpy_aliasing_of(numpy_module).get(cast("Callable[..., object]", func))


def get_aliasing(*extra: dict[str | Callable[..., object], str]) -> dict[str | Callable[..., object], str]:
    """The canonical function name of every alias, with the nan forms (``alias['add'] = 'sum'``,
    ``alias[sorted] = 'sort'``).  Built at import."""
    alias: dict[str | Callable[..., object], str] = {k: k for k in funcs_common}
    alias.update(_alias_str)
    alias.update(_alias_builtin)
    for d in extra:
        alias.update(d)
    for name in set(alias.values()):
        if name not in funcs_no_separate_nan and not name.startswith("nan"):
            alias["nan" + name] = "nan" + name
    return alias


# the aliases without numpy functions, for the pure python implementation
aliasing_py = get_aliasing()


def can_name_a_function(obj: object) -> bool:
    """Whether ``obj`` can be a dict key, and so name a function."""
    return type(obj).__hash__ is not None


def resolve_name(func: Any, aliasing: Mapping[str | Callable[..., object], str] = aliasing_py) -> str | None:
    """The canonical name of ``func``, or ``None`` where it names no function."""
    return aliasing.get(func) if can_name_a_function(func) else None


def fill_value_key(func: str | Callable[..., AScalar]) -> str:
    """The ``default_fill_values`` key of a function name, alias or callable."""
    name = resolve_name(func)
    if name is None:
        name = getattr(func, "__name__", "")
    if name not in default_fill_values and str(name).startswith("nan"):
        name = name[3:]
    return name


def function_names() -> list[str]:
    """All function names: the plain ones, then the nan forms."""
    names = list(funcs_common)
    names += ["nan" + name for name in funcs_common if name not in funcs_no_separate_nan]
    return names


def merge_tables(families: Sequence[Any], table: str) -> dict[str, Any]:
    """The tables named ``table`` of the families of an implementation in one; a name registered twice is refused."""
    merged: dict[str, Any] = {}
    for family in families:
        for name, operation in getattr(family, table, {}).items():
            if name in merged:
                raise ValueError(f"The function {name!r} is registered twice, the second time in {family.__name__}")
            merged[name] = operation
    return merged


def add_nan_forms(op_dict: Mapping[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
    """The table with the nan form of every function beside it (the operation itself, registered under
    the name that makes the driver drop the nans), except functions without a nan form or with one of
    their own."""
    table = dict(op_dict)
    for name, op in op_dict.items():
        if name not in funcs_no_separate_nan and not name.startswith("nan"):
            table.setdefault("nan" + name, op)
    return table


def missing_impl_error(name: str | Callable[..., AScalar]) -> Exception:
    """The error for a known function this implementation does not implement."""
    if isinstance(name, str) and name.startswith("nan") and name[3:] in funcs_no_separate_nan:
        return ValueError(NO_NAN_VERSION.format(func=name[3:]))
    return NotImplementedError(FUNCTION_NOT_AVAILABLE)


def custom_callable(func: Any) -> Callable[..., AScalar]:
    """``func`` as a callable; refused where it is none."""
    if callable(func):
        return cast("Callable[..., AScalar]", func)
    raise ValueError(FUNC_NOT_A_FUNCTION.format(func=func))


def call_on_no_values(func: Callable[..., AScalar], no_values: Collection[Any]) -> list[AScalar]:
    """The answer of a callable of the caller for ``no_values`` in a list of one, which tells the kind of its
    answers where no group holds a value; an empty list where the callable refuses no values (``x[0]``)."""
    try:
        return [func(no_values)]
    except Exception:  # noqa: BLE001 - any refusal of no values by the callable of the caller
        return []


def build_dispatch(
    op_dict: Mapping[str, Callable[..., Any]],
    aliasing: Mapping[Any, str],
    temporal_op_dict: Mapping[str, Callable[..., Any]] | None = None,
) -> dict[Any, Resolved]:
    """Every alias with its ``Resolved``: canonical name, numeric op (None where not implemented) and
    temporal op (None where the numeric op takes temporal input)."""
    return {
        alias: Resolved(name, op_dict.get(name), (temporal_op_dict or {}).get(name)) for alias, name in aliasing.items()
    }


class Resolved(NamedTuple):
    """What a func resolved to: the canonical name (or the callable) and the numeric and temporal ops."""

    funcname: str | Callable[..., AScalar]
    op: Callable[..., Any] | None
    temporal_op: Callable[..., Any] | None = None


class Registry(dict[str | Callable[..., object], Resolved]):
    """The dispatch of one implementation: one lookup resolves names and callables (``__missing__``);
    ``custom`` resolves funcs that cannot be dict keys."""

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
        """The ``Resolved`` of an unknown key, from the factory."""
        return self._custom_factory(key)

    def custom(self, func: Any) -> Resolved:
        """The ``Resolved`` of a func that cannot be a dict key, from the factory."""
        return self._custom_factory(func)
