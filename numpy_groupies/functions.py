"""The properties of the functions of the package, and the entry points a
backend offers for them.

Per function: the default fill value, the result type, its own arguments
and the shape of its answer - one table (``FUNCTIONS``), kept here so
implementations can ask for them without knowing of each other.  The names
and the aliases are the registry's, which reads them off this table.  Also
the binding of names to the aggregate of a backend.

This module must not import numpy: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

if TYPE_CHECKING:
    from numpy_groupies.typing import AFillValue

nan = float("nan")  # nan is just this float

# the two kinds of result that are floating whatever the values are: the
# averages, complex for complex values, and the squared magnitudes, real even
# for them - like np.var answers a real dtype
FLOAT = "float"
REAL_FLOAT = "real float"


# the value of an argument a function has of its own: a number, a flag or a name
ExtraValue: TypeAlias = "bool | int | float | str"


class Extra(NamedTuple):
    """An argument a function has of its own beyond size and fill value: its
    name, its annotation in the signatures built from it, and its default."""

    name: str
    annotation: str
    default: ExtraValue


# the arguments of one function, in the order of its signature - and their
# values in a call, in the same order
Extras: TypeAlias = tuple[Extra, ...]
ExtraValues: TypeAlias = tuple[ExtraValue, ...]
# the one slot the parallel driver of a kernel carries the arguments in: the
# value of the only argument, the tuple of several, the zero of none
ExtraSlot: TypeAlias = "ExtraValue | ExtraValues"


class FunctionSpec(NamedTuple):
    """What the package knows about one of its functions, apart from how to
    compute it.

    ``fill``        the value of an absent group - whatever numpy returns for
                    an empty slice, where the output dtype can represent it
                    (see ``numpy_groupies.fills``)
    ``result``      what settles the type of the result: ``None`` the values,
                    ``FLOAT`` and ``REAL_FLOAT`` a floating dtype whatever the
                    values are, a python type the function itself (no numpy is
                    imported here; the numpy dtypes live in
                    ``numpy_groupies.dtypes``)
    ``extras``      the arguments the function has of its own beyond size and
                    fill value: name, annotation, default
    ``nan_variant`` whether there is a ``nan...`` form that leaves the nans out
    ``one_per_item`` the answer has a value per input item, not one per group
    ``position``    the answer is a position in the input
    ``strings``     the function takes strings as its values: it counts,
                    orders or hands out the values and computes nothing
                    with them
    """

    fill: AFillValue
    result: str | type | None = None
    extras: Extras = ()
    nan_variant: bool = True
    one_per_item: bool = False
    position: bool = False
    strings: bool = False


_DDOF = (Extra("ddof", "int", 0),)

# the functions of the package, in the order they are listed in - the one
# place that says what a function is, so that the implementations can ask for
# it without knowing of each other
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
    "skew": FunctionSpec(nan, FLOAT),
    "kurt": FunctionSpec(nan, FLOAT),
    "all": FunctionSpec(False, bool),
    "any": FunctionSpec(False, bool),
    "allnan": FunctionSpec(False, bool, nan_variant=False),
    "anynan": FunctionSpec(False, bool, nan_variant=False),
    "max": FunctionSpec(nan, strings=True),
    "min": FunctionSpec(nan, strings=True),
    "argmax": FunctionSpec(-1, int, position=True, strings=True),
    "argmin": FunctionSpec(-1, int, position=True, strings=True),
    "sort": FunctionSpec(
        [], None, (Extra("reverse", "bool", False),), nan_variant=False, one_per_item=True, strings=True
    ),
    # a fresh list per call so callers cannot alias each other's results
    "array": FunctionSpec([], object, nan_variant=False, strings=True),
    # how many values per group, largest or smallest; fills with the dtype
    # default: nan where the output can hold one, else 0
    "topk": FunctionSpec(
        nan, None, (Extra("k", "int", 5), Extra("largest", "bool", True)), nan_variant=False, strings=True
    ),
    # a group never seen, or holding only missing values, has no mode
    "mode": FunctionSpec(nan, nan_variant=False, strings=True),
    "sumofsquares": FunctionSpec(0, REAL_FLOAT),
    "cumsum": FunctionSpec(0, one_per_item=True),
    "cumprod": FunctionSpec(1, one_per_item=True),
    "cummax": FunctionSpec(0, one_per_item=True),
    "cummin": FunctionSpec(0, one_per_item=True),
}


def function_spec(name: object) -> FunctionSpec | None:
    """What the package knows about the function of this canonical name - the
    nan variant is its plain form - or ``None`` where it names none (a
    callable of the caller's own)."""
    if not isinstance(name, str):
        return None
    return FUNCTIONS.get(name.removeprefix("nan"))


def answers_position(name: object) -> bool:
    """Whether the function answers positions in the input (the arg reductions)."""
    spec = function_spec(name)
    return spec is not None and spec.position


def answers_count(name: object) -> bool:
    """Whether the function answers a count of rows (the length, the number of
    distinct values) - an integer, and no position."""
    spec = function_spec(name)
    return spec is not None and spec.result is int and not spec.position


def answers_flag(name: object) -> bool:
    """Whether the function answers a flag of every group (``all``, ``any``,
    ``allnan``, ``anynan``) - a bool, and nothing else."""
    spec = function_spec(name)
    return spec is not None and spec.result is bool


def takes_strings(name: object) -> bool:
    """Whether the function takes strings as its values."""
    spec = function_spec(name)
    return spec is not None and spec.strings


def hands_out_values(name: object) -> bool:
    """Whether a group is answered with one of its values - the first, the
    smallest, the most frequent - so that the result is of the type of the
    values and a group without one is filled with a value of that type.  The
    sort and the topk hand out values as well, in a shape of their own."""
    spec = function_spec(name)
    return spec is not None and spec.result is None and not spec.one_per_item and spec.strings


def answers_one_per_item(name: object) -> bool:
    """Whether the function answers a value per input item (the cumulative
    ones, the sort) and not one per group."""
    spec = function_spec(name)
    return spec is not None and spec.one_per_item


def _with_nan_variants(names: Iterable[str]) -> list[str]:
    """The names and the names of their nan variants."""
    return [variant for name in names for variant in ((name, "nan" + name) if FUNCTIONS[name].nan_variant else (name,))]


# ---------------------------------------------------------------------------
# views of the table, by the question a caller has

# the value an absent group gets, per function
default_fill_values: dict[str, AFillValue] = {name: spec.fill for name, spec in FUNCTIONS.items()}

# functions answering with a float dtype whatever the input: averaging and
# dispersion
forced_float_types = set(_with_nan_variants(name for name, spec in FUNCTIONS.items() if spec.result == FLOAT))

# var/std (and sumofsquares) measure squared magnitudes, real even for
# complex input - like np.var returning a real dtype
forced_real_float_types = set(_with_nan_variants(name for name, spec in FUNCTIONS.items() if spec.result == REAL_FLOAT))

# the squared sums of integers stay integers - exact, the one function of the
# floating tables that answers no float of them
_INTEGER_SQUARES = frozenset(_with_nan_variants(["sumofsquares"]))


def answers_float_of_integers(name: object) -> bool:
    """Whether the function answers a float of integer or flag values - the
    averages, the dispersions and the order statistics that interpolate,
    every function of the floating tables but the squared sums.  Example: the
    mean of ``[1, 2]`` is ``1.5``, the sum of their squares ``5``."""
    return (
        isinstance(name, str)
        and (name in forced_float_types or name in forced_real_float_types)
        and name not in _INTEGER_SQUARES
    )


# functions whose result type the function settles rather than taking it
# from the input values
fixed_result_types: dict[str, type] = {
    variant: spec.result
    for name, spec in FUNCTIONS.items()
    if isinstance(spec.result, type)
    for variant in _with_nan_variants([name])
}

# functions whose result is not complex even for complex input - only these
# may be asked for a non-complex dtype without throwing the imaginary part
# away; the dtype tables themselves live in ``numpy_groupies.dtypes``
complex_real_result = frozenset(fixed_result_types) | forced_real_float_types

# a function's own arguments beyond size and fill value: name, annotation,
# default.  The njit kernels and the python entry points read them from here.
FUNC_EXTRAS: dict[str, Extras] = {
    **{name: spec.extras for name, spec in FUNCTIONS.items() if spec.extras},
    # the bare temporal kernels on the int64 ticks - no package functions,
    # but they take the arguments of the topk and of the quantile the same way
    "tick_quantile": FUNCTIONS["quantile"].extras,
}


# how a quantile interpolates between its neighbours - numpy's method names;
# shared by the backends
QUANTILE_METHODS = frozenset({"linear", "lower", "higher", "midpoint", "nearest"})


def func_extras(name: str) -> Extras:
    """The function's own arguments; nan variants share the plain form's."""
    return FUNC_EXTRAS.get(name.removeprefix("nan"), ())


def func_argument_default(func: str, argument: str) -> ExtraValue:
    """The default of one of the function's own arguments, from the table
    that is the single place knowing them."""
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
        the values to aggregate: a one-dimensional array, or a scalar for
        ``sum``, ``prod`` and ``len``.
    func: default='sum'
        the function, by name (``func='max'``) or by an alias such as ``np.max``
        or the builtin ``max`` (see ``registry.py``), or a callable.
    size: default=None
        the shape of the output.  ``None``: the largest label sets it.  For
        multidimensional output, the size of each dimension, or ``None``.
    fill_value: default=DEFAULT_FILL_VALUE
        the value of a group without data.  By default per function, as numpy answers for an empty
        slice: ``0`` for sums, counts and ``trapezoid``, ``1`` for products, ``False`` for flags,
        ``nan`` for the averages and for min/max/first/last of floats (``0`` where the dtype holds no
        nan), ``-1`` for argmax/argmin, an empty list for array/sort; a complex default is nan in both
        parts.  ``npg.default_fill_value(func, dtype)`` returns it.  ``None`` fills only the object
        result of ``array``.  Without ``dtype`` the answer widens to hold the fill (a fraction: floats;
        a large whole number: wider integers; a float beyond range: a wider float); with ``dtype`` a
        fill of another type raises ``TypeError``, one out of range ``OutOfRangeError`` (an
        ``OverflowError`` too), one the dtype holds only with a loss (``3.5`` or a nan among
        integers) ``LossyConversionError`` - both a ``DtypeValueError``, which is a ``ValueError``.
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
        strings, ``object`` for ``array`` and callables only.  ``sort`` and ``topk`` take no ``dtype``.
    axis: default=None
        aggregate along one axis of a multi-dimensional ``a``.  ``group_idx`` is
        1D of length ``a.shape[axis]``, or of the dimensionality of ``a`` and
        broadcastable to it (labels per row).  Not in the pure python implementation.
    skip_negative_idx: default=False
        a negative label raises ``ValueError``; with ``True`` its row is in no group, for every
        function (``nan`` in ``a`` is a matter for the nan functions).  The derived dtype of a sum
        still counts the skipped rows.  With ``size=None`` the largest non-negative label sets the
        size.  Functions answering per row (``cumsum``, ``sort``, ...) give a skipped row the
        ``fill_value`` (``sort``: 0, an empty string or NaT by default); argmax/argmin keep input
        positions.  With a row of labels per output dimension, a row is skipped where any label is
        negative.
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
    """One entry point per function name, calling the backend's ``aggregate``
    with the name baked in and passing on the function's own arguments
    (``ddof``, ``q``, ``dx``, ``reverse``, ...)."""
    return {name: _bind_one(func, name, doc) for name in names}


def _bind_one(func: Callable[..., Any], name: str, doc: str | None) -> Callable[..., Any]:
    """The entry point of one function: the aggregate with ``func=name``
    baked in; the arguments behind the values are keyword arguments."""

    def entry_point(group_idx: Any, a: Any, **kwargs: Any) -> Any:
        return func(group_idx, a, func=name, **kwargs)

    entry_point.__name__ = name
    entry_point.__qualname__ = name
    entry_point.__module__ = getattr(func, "__module__", __name__)
    entry_point.__doc__ = doc or f"The {name} of every group - see the documentation of the package."
    # the signature of the aggregate, without ``func`` and with the
    # function's own arguments, so the help says what it takes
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
            # a named callable has a kernel of its own and no loop to cache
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
