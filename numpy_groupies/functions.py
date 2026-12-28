"""The table of the functions of the package (``FUNCTIONS``) and what is asked of it.

Per function: default fill, result type, own arguments, shape of the result.  Also ``bind_functions``,
which binds names to the aggregate of an implementation.  Must not import numpy: the pure python
implementation is loaded before numpy is known to be available.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

if TYPE_CHECKING:
    from numpy_groupies.typing import AFillValue

nan = float("nan")

# float results whatever the values: the averages (complex for complex values), and the squared
# magnitudes (real even for complex values, like np.var)
FLOAT = "float"
REAL_FLOAT = "real float"


ExtraValue: TypeAlias = "bool | int | float | str"


class Extra(NamedTuple):
    """An argument a function has of its own beyond size and fill value: its
    name, its annotation in the signatures built from it, and its default."""

    name: str
    annotation: str
    default: ExtraValue


# the arguments of one function in the order of its signature, and their values in a call
Extras: TypeAlias = tuple[Extra, ...]
ExtraValues: TypeAlias = tuple[ExtraValue, ...]
# the arguments in the parallel driver of a kernel: the only value, a tuple of several, a zero of none
ExtraSlot: TypeAlias = "ExtraValue | ExtraValues"


class FunctionSpec(NamedTuple):
    """What the package knows about one of its functions, apart from how to compute it.

    ``fill``          the value of an absent group
    ``result``        ``None``: the dtype of the values; ``FLOAT``/``REAL_FLOAT``: a floating dtype;
                      a python type: that type
    ``extras``        own arguments beyond size and fill value: name, annotation, default
    ``nan_variant``   a ``nan...`` form that leaves the nans out exists
    ``one_per_item``  one value per input item, not per group
    ``position``      the answer is a position in the input
    ``strings``       takes strings: counts, orders or hands out values, computes nothing with them
    ``complex_values``  takes complex values: is defined for them
    """

    fill: AFillValue
    result: str | type | None = None
    extras: Extras = ()
    nan_variant: bool = True
    one_per_item: bool = False
    position: bool = False
    strings: bool = False
    complex_values: bool = True


_DDOF = (Extra("ddof", "int", 0),)

# the functions of the package (the dict keeps their order)
FUNCTIONS: dict[str, FunctionSpec] = {
    "sum": FunctionSpec(0),
    "prod": FunctionSpec(1),
    "first": FunctionSpec(nan, strings=True),
    "last": FunctionSpec(nan, strings=True),
    "len": FunctionSpec(0, int, strings=True),
    "nunique": FunctionSpec(0, int, strings=True),
    "mean": FunctionSpec(nan, FLOAT),
    "median": FunctionSpec(nan, FLOAT),
    "quantile": FunctionSpec(nan, FLOAT, (Extra("q", "float", 0.5), Extra("method", "str", "linear"))),
    "percentile": FunctionSpec(nan, FLOAT, (Extra("q", "float", 50.0), Extra("method", "str", "linear"))),
    # an empty domain has a zero integral, just like a single sample does
    "trapezoid": FunctionSpec(0, FLOAT, (Extra("dx", "float", 1.0),)),
    "var": FunctionSpec(nan, REAL_FLOAT, _DDOF),
    "std": FunctionSpec(nan, REAL_FLOAT, _DDOF),
    "skew": FunctionSpec(nan, FLOAT, complex_values=False),
    "kurt": FunctionSpec(nan, FLOAT, complex_values=False),
    # all of no value are true, as numpy has it (``np.all([])``)
    "all": FunctionSpec(True, bool),
    "any": FunctionSpec(False, bool),
    "allnan": FunctionSpec(True, bool, nan_variant=False),
    "anynan": FunctionSpec(False, bool, nan_variant=False),
    "max": FunctionSpec(nan, strings=True),
    "min": FunctionSpec(nan, strings=True),
    "argmax": FunctionSpec(-1, int, position=True, strings=True),
    "argmin": FunctionSpec(-1, int, position=True, strings=True),
    # takes no fill: the [] is a placeholder, a skipped row keeps its own value
    "sort": FunctionSpec(
        [], None, (Extra("reverse", "bool", False),), nan_variant=False, one_per_item=True, strings=True
    ),
    # a fresh list per call so callers cannot alias each other's results
    "array": FunctionSpec([], object, nan_variant=False, strings=True),
    # the k largest or smallest values per group
    "topk": FunctionSpec(
        nan, None, (Extra("k", "int", 5), Extra("largest", "bool", True)), nan_variant=False, strings=True
    ),
    # a group never seen, or holding only missing values, has no mode
    "mode": FunctionSpec(nan, nan_variant=False, strings=True),
    "sumofsquares": FunctionSpec(0, REAL_FLOAT),
    "cumsum": FunctionSpec(0, one_per_item=True),
    "cumprod": FunctionSpec(1, one_per_item=True),
    # a skipped row, and a row of the nan form before the first value, are filled as max and min fill a group
    # of no row
    "cummax": FunctionSpec(nan, one_per_item=True),
    "cummin": FunctionSpec(nan, one_per_item=True),
}


def function_spec(name: object) -> FunctionSpec | None:
    """The spec of a canonical name (a nan form has the plain form's), or ``None`` (a callable)."""
    if not isinstance(name, str):
        return None
    return FUNCTIONS.get(name.removeprefix("nan"))


def has_position_result(name: object) -> bool:
    """Whether the function answers positions in the input (the arg reductions)."""
    spec = function_spec(name)
    return spec is not None and spec.position


def has_count_result(name: object) -> bool:
    """Whether the function answers a count of rows (``len``, ``nunique``)."""
    spec = function_spec(name)
    return spec is not None and spec.result is int and not spec.position


def has_flag_result(name: object) -> bool:
    """Whether the function answers a flag (``all``, ``any``, ``allnan``, ``anynan``)."""
    spec = function_spec(name)
    return spec is not None and spec.result is bool


def takes_strings(name: object) -> bool:
    """Whether the function takes strings as its values."""
    spec = function_spec(name)
    return spec is not None and spec.strings


def takes_complex_values(name: object) -> bool:
    """Whether the function takes complex values; a callable is not asked."""
    spec = function_spec(name)
    return spec is None or spec.complex_values


def hands_out_values(name: object) -> bool:
    """Whether a group is answered with one of its values (first, min, mode, topk, ...), so the result has
    their type; ``sort`` is not counted here (it answers one value per item)."""
    spec = function_spec(name)
    return spec is not None and spec.result is None and not spec.one_per_item and spec.strings


def has_values_result(name: object) -> bool:
    """Whether the result is made of values of the group, unchanged: the functions that hand out values, ``sort``
    and the running extremes.  Example: ``first`` and ``cummax`` of flags are flags, ``sum`` and ``cumsum`` of them
    integers."""
    return hands_out_values(name) or name == "sort" or name in EXTREMES


def has_one_result_per_item(name: object) -> bool:
    """Whether the function answers a value per input item (the cumulative ones, ``sort``)."""
    spec = function_spec(name)
    return spec is not None and spec.one_per_item


def _with_nan_variants(names: Iterable[str]) -> list[str]:
    """The names and the names of their nan variants."""
    return [variant for name in names for variant in ((name, "nan" + name) if FUNCTIONS[name].nan_variant else (name,))]


# ---------------------------------------------------------------------------
# views of the table

default_fill_values: dict[str, AFillValue] = {name: spec.fill for name, spec in FUNCTIONS.items()}

forced_float_types = set(_with_nan_variants(name for name, spec in FUNCTIONS.items() if spec.result == FLOAT))

forced_real_float_types = set(_with_nan_variants(name for name, spec in FUNCTIONS.items() if spec.result == REAL_FLOAT))

# the extremes, plain and running: a group is answered with one of its values, unchanged
EXTREMES = frozenset(_with_nan_variants(["min", "max", "cummin", "cummax"]))

# the functions that add up the values of a group, or numbers computed from them: floats in float64 at least, rounded
# once into the dtype of the result (``dtypes.resolve_sum_dtype``)
ADDING_FUNCTIONS = frozenset(
    _with_nan_variants(["sum", "mean", "sumofsquares", "trapezoid", "var", "std", "skew", "kurt"])
)

# the squares of integers stay integers
_INTEGER_SQUARES = frozenset(_with_nan_variants(["sumofsquares"]))


def has_float_result_of_integers(name: object) -> bool:
    """Whether the function answers a float of integer or flag values: every floating function but
    ``sumofsquares``.  Example: the mean of ``[1, 2]`` is ``1.5``, the sum of their squares ``5``."""
    return (
        isinstance(name, str)
        and (name in forced_float_types or name in forced_real_float_types)
        and name not in _INTEGER_SQUARES
    )


# functions whose result type the function settles
fixed_result_types: dict[str, type] = {
    variant: spec.result
    for name, spec in FUNCTIONS.items()
    if isinstance(spec.result, type)
    for variant in _with_nan_variants([name])
}

# functions with a non-complex result for complex input
complex_real_result = frozenset(fixed_result_types) | forced_real_float_types

# the functions whose result is made of values of the group (``has_values_result``), plain and nan forms
values_result_functions = frozenset(name for name in _with_nan_variants(FUNCTIONS) if has_values_result(name))

# the own arguments of every function, read by the njit kernels and the python entry points
FUNC_EXTRAS: dict[str, Extras] = {
    **{name: spec.extras for name, spec in FUNCTIONS.items() if spec.extras},
    # the bare temporal kernel on the int64 ticks, with the quantile's arguments
    "tick_quantile": FUNCTIONS["quantile"].extras,
}


# numpy's interpolation methods of a quantile
QUANTILE_METHODS = frozenset({"linear", "lower", "higher", "midpoint", "nearest"})


def func_extras(name: str) -> Extras:
    """The function's own arguments; nan variants share the plain form's."""
    return FUNC_EXTRAS.get(name.removeprefix("nan"), ())


# the names of the own arguments of every function, for the check of the keywords of a call
_FUNC_ARGUMENT_NAMES: dict[str, frozenset[str]] = {
    name: frozenset(extra.name for extra in extras) for name, extras in FUNC_EXTRAS.items()
}
_NO_ARGUMENT_NAMES: frozenset[str] = frozenset()


def func_argument_names(name: str) -> frozenset[str]:
    """The names of the function's own arguments; nan variants share the plain form's."""
    return _FUNC_ARGUMENT_NAMES.get(name.removeprefix("nan"), _NO_ARGUMENT_NAMES)


def func_argument_default(func: str, argument: str) -> ExtraValue:
    """The default of one of the function's own arguments."""
    for name, _annotation, default in func_extras(func):
        if name == argument:
            return default
    raise KeyError(f"{func!r} has no argument {argument!r}")


aggregate_common_doc = """
    See readme file at https://github.com/ml31415/numpy-groupies for a full
    description.

    group_idx:
        an array of non-negative integers, the labels of the groups of the values
        in ``a`` (a negative one only with ``skip_negative_idx=True``).  It can be
        2D: ``group_idx[i, j]`` is the index into the ith output dimension of
        ``a[j]``; ``a`` is still 1D (or scalar), of length ``group_idx.shape[1]``.
        Nothing deeper than two dimensions names a group without an ``axis``.
    a:
        the values to aggregate: a one-dimensional array, a multi-dimensional one
        with ``axis``, or a scalar for ``sum``, ``prod`` and ``len``.
    func: default='sum'
        the function, by name (``func='max'``) or by an alias such as ``np.max``
        or the builtin ``max`` (see ``registry.py``), or a callable.
    size: default=None
        the shape of the output.  ``None``: the largest label sets it.  For
        multidimensional output, the size of each dimension, or ``None``.
    fill_value: default=DEFAULT_FILL_VALUE
        the value of a group without data.  By default per function, as numpy answers for an empty
        slice: ``0`` for sums, counts and ``trapezoid``, ``1`` for products, ``True`` for ``all`` and
        ``allnan``, ``False`` for ``any`` and ``anynan``, ``nan`` for the averages and for
        min/max/first/last/cummin/cummax of floats (``0`` where the dtype holds no nan), ``-1`` for
        argmax/argmin; a complex default is nan in both parts.
        ``npg.default_fill_value(func, dtype)`` returns it.  ``sort`` and ``array`` take no fill: any
        but the default (or its placeholder ``[]``) raises ``TypeError``; a group of ``array`` without
        data holds an empty array.  ``None`` is no fill of any function.  Without
        ``dtype`` the answer widens to hold the fill (a fraction: floats; a large whole number: wider
        integers; a float beyond range: a wider float); with ``dtype`` a fill of another type raises
        ``TypeError``, one out of range ``OutOfRangeError`` (an ``OverflowError`` too), one the dtype
        holds only with a loss (``3.5`` or a nan among integers) ``LossyConversionError`` - both a
        ``DtypeValueError``, which is a ``ValueError``.
        The flags take ``True``, ``False``, ``1`` or ``0``.  Checked before the input.
    order: default='C'
        the memory layout of a multidimensional output, ``'F'`` for fortran-style.
    dtype: default=None
        the dtype of the output; by default derived from the values, the function and ``fill_value``.
        A sum of flags counts in an integer dtype.  Complex input keeps its dtype where the result is
        complex (sum, prod, mean, median, trapezoid, first, last, sort, cumsum), and a non-complex
        ``dtype`` is refused for it; var, std and sumofsquares return the real dtype.  min, max,
        argmax, argmin (and nan forms) order complex values lexicographically in every implementation.
        A dtype of another kind than the answer is refused before computing: integer for positions and
        counts, ``bool`` for flags, the dtype of the values for temporal values, a string dtype for
        strings, ``object`` for callables only.  ``sort``, ``topk`` and ``array`` take no ``dtype``:
        they answer in the dtype of the values (the items of ``array``).
    axis: default=None
        aggregate along one axis of a multi-dimensional ``a``.  ``group_idx`` is
        1D of length ``a.shape[axis]``, or of the dimensionality of ``a`` and
        broadcastable to it (labels per row).  Not in the pure python implementation.
    skip_negative_idx: default=False
        a negative label raises ``ValueError``; with ``True`` its row is in no group, for every
        function (``nan`` in ``a`` is a matter for the nan functions).  The derived dtype of a sum
        still counts the skipped rows.  With ``size=None`` the largest non-negative label sets the
        size.  Functions answering per row (``cumsum``, ...) give a skipped row the ``fill_value``,
        ``sort`` keeps its value; argmax/argmin keep input positions.  With a row of labels per
        output dimension, a row is skipped where any label is negative.
    reverse: default=False
        ``func='sort'`` only: sort each group in descending order.
    k: default=5
        ``func='topk'`` only: the number of values per group; the answer has a
        row per group and k columns.
    largest: default=True
        ``func='topk'`` only: the largest values, or the smallest ones.
    ddof: default=0
        the delta degrees of freedom of ``var`` and ``std``.
    dx: default=1.0
        the sample spacing of ``trapezoid``.
    q: default=0.5
        the quantile, in [0, 1] for ``quantile``, in [0, 100] for ``percentile``
        (default: the median).
    method: default='linear'
        the interpolation between two neighbours of a quantile: 'linear',
        'lower', 'higher', 'midpoint' or 'nearest', as in ``np.quantile``.
"""


def bind_functions(
    func: Callable[..., Any],
    names: Iterable[str],
    doc: str | None = None,
) -> dict[str, Callable[..., Any]]:
    """One entry point per function name: the implementation's ``aggregate`` with ``func`` bound."""
    return {name: _bind_one(func, name, doc) for name in names}


def _bind_one(func: Callable[..., Any], name: str, doc: str | None) -> Callable[..., Any]:
    """The entry point of one function: the aggregate with ``func=name`` bound."""

    def entry_point(group_idx: Any, a: Any, **kwargs: Any) -> Any:
        return func(group_idx, a, func=name, **kwargs)

    entry_point.__name__ = name
    entry_point.__qualname__ = name
    entry_point.__module__ = getattr(func, "__module__", __name__)
    entry_point.__doc__ = doc or f"The {name} of every group - see the documentation of the package."
    vars(entry_point)["__signature__"] = _signature_of(func, name)
    return entry_point


def _signature_of(func: Callable[..., Any], name: str) -> inspect.Signature:
    """The aggregate's signature without ``func`` and with the function's
    own arguments added as keyword-only."""
    signature = inspect.signature(func)
    parameters: list[inspect.Parameter] = []
    behind_the_values = False
    for parameter in signature.parameters.values():
        if parameter.name == "func":
            continue
        if parameter.name == "cache":
            # (numba's cache of a callable's loop: no argument of a named function)
            continue
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            parameters.append(parameter)
            continue
        if parameter.name == "a":
            behind_the_values = True
            parameters.append(parameter)
            parameters.extend(
                inspect.Parameter(extra, inspect.Parameter.KEYWORD_ONLY, default=default)
                for extra, _annotation, default in func_extras(name)
            )
            continue
        if behind_the_values:
            parameters.append(parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY))
        else:
            parameters.append(parameter)
    return signature.replace(parameters=parameters)
