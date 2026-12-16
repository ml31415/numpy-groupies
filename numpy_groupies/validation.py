"""The input checks of the package, in one place: shared messages and checks.

Checks needing numpy live in ``numpy_groupies``, those compiled live where
they are compiled - both use these messages.  This module must not import
numpy: the pure python implementation loads before numpy is known to exist.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, SupportsInt, cast

from numpy_groupies.functions import (
    FUNCTIONS,
    QUANTILE_METHODS,
    answers_count,
    answers_flag,
    answers_float_of_integers,
    answers_position,
    complex_real_result,
    func_argument_default,
    function_spec,
    hands_out_values,
    takes_strings,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AScalar


class DtypeValueError(ValueError):
    """A value the dtype does not hold."""


class OutOfRangeError(DtypeValueError, OverflowError):
    """A value out of the range of the dtype - an ``OverflowError`` too, as numpy's ``AxisError`` is an ``IndexError``."""


class LossyConversionError(DtypeValueError):
    """A value inside the range that the dtype holds only with a loss (3.5 or nan in an integer dtype)."""


# ---------------------------------------------------------------------------
# the words of the complaints - one spelling for every path of the package

# the labels of a call
EMPTY_GROUP_IDX = "group_idx must not be empty"
NON_INTEGER_GROUP_IDX = "group_idx must be of integer type"
# the shape of the labels: the groups of one dimension, or a row of labels per
# dimension of the answer - a dimension beyond that names no group
GROUP_IDX_TOO_MANY_DIMS = "group_idx must be 1-D, or 2-D with one row of labels per output dimension"
NEGATIVE_INDICES = "negative indices not supported - skip_negative_idx=True skips their rows"
TOO_LARGE = "one or more indices are too large"
TOO_LARGE_FOR_SIZE = f"{TOO_LARGE} for size {{size}}"
# the same sentence for the compiled code, which can only concatenate and call ``str()``
TOO_LARGE_SIZE_PREFIX = f"{TOO_LARGE} for size "

# the values of a call
LENGTH_MISMATCH = "group_idx and a must be of the same length"
LENGTH_MISMATCH_OR_SCALAR = f"{LENGTH_MISMATCH}, or a can be scalar"

# the kinds of the values a fill value can be one of - told without numpy,
# so the temporal kinds are named here and not read over numpy's shoulder
TEMPORAL_KINDS = "Mm"
# the dtypes whose kind the dtype itself tells - what an object column
# holds, its dtype does not say, and the rule below says nothing about it
KNOWN_KINDS = "biufMm"
KIND_WORDS = {
    "M": "date",
    "m": "duration",
    # the values, not the answer: a sum over flags counts them, but the
    # fill of that sum is a number and not one of the two flags again
    "b": "number",
    "i": "number",
    "u": "number",
    "f": "number",
    "c": "number",
    "O": "object",
    "U": "text",
    "S": "text",
}

# the fill value of a call
FILL_NOT_BOOLEAN = "Value not boolean"
# the fill of a result of numbers or flags: a value of a type the result holds
# (a TypeError), and one inside its range (an OutOfRangeError) - of an
# integer, of a flag and of a float, whose range is the one of its finite values
FILL_NOT_HELD = "fill_value {fill!r} is {fill_word}, which a result of {dtype} does not hold"
FILL_OUT_OF_RANGE = "fill_value {fill!r} is out of the range of {dtype}, {low} to {high}"
FILL_WORDS = {
    "b": "a flag",
    "i": "an integer",
    "u": "an integer",
    "f": "a float",
    "c": "a complex number",
    "U": "a string",
    "S": "a byte string",
}
# a number is decided by its value (#344): a float among integers or flags
# is taken where it is a whole number, and no whole number is a value of them
FILL_NOT_WHOLE = "fill_value {fill!r} is no whole number, which a result of {dtype} does not hold"
FILL_NOT_CONVERTIBLE = "fill_value must be convertible into {dtype}"
MOMENTS_NOT_FOR_COMPLEX = "the skewness and the kurtosis are not defined for complex values"
# the fill of a position and of a count: a whole number, as the position of
# a row and the number of rows are one - a TypeError for a fill that is no
# number, a LossyConversionError for one that is no whole number
FILL_NOT_POSITION = "{func} answers the position of a row - fill_value must be an integer, not {fill!r}"
FILL_NOT_COUNT = "{func} answers a count of rows - fill_value must be an integer, not {fill!r}"
# a date or a duration of temporal values names neither the position of a row
# nor a count of rows - refused by the temporal operation, in its own words
FILL_TEMPORAL_NAMES_NO_ANSWER = (
    "aggregate {func!r} answers the {answer} of every group, not a temporal value - "
    "fill_value {fill!r} is a {what}, which names no {answer}"
)
# a date and a duration are values of a kind of their own: no number, flag,
# position or count is one, and the one kind is no value of the other
FILL_NOT_A_VALUE_OF_THESE = (
    "{fill} is a {fill_kind}, the values are {value_word}s ({dtype}) - a {fill_kind} is no {value_word}"
)
# the fill of an answer of dates or durations: a value of their kind, a whole
# number that names a tick of their unit, or the missing value - a fraction of
# a tick, a string or a sequence names none of them
FILL_NOT_A_TEMPORAL_VALUE = (
    "fill_value {fill!r} is {fill_word}, which names no {value_word} of {dtype} - "
    "the fill of {value_word}s is a {value_word}, an integer tick of their unit or a nan"
)
# what numpy refuses to compute of dates or of durations is refused for them,
# the nan form of the function too
TEMPORAL_FUNCTION_REFUSED = (
    "aggregate {func!r} is not supported for {dtype} input - numpy refuses {base} of {kind} values as well"
)
# a date in years or months is a day of the calendar in a shorter unit, and
# the other way round - which the compiled kernels compute no more than numpy's
# casting does it for them
FILL_CALENDAR_UNIT_NOT_COMPILED = (
    "fill_value {fill!r} is a date of {fill_dtype}, the values are dates of {dtype} - compiled code "
    "reads no date between years or months and a shorter unit: hand over the fill in the unit of the values"
)
# a date or a duration of another unit is read in the unit of the values
# where that unit holds it exactly - read in it, any other would be cut (#335)
FILL_UNIT_NOT_HELD = (
    "fill_value {fill!r} is no whole number of the ticks of {dtype}, the unit of the values - "
    "read in it, the fill would be cut"
)
# the dtype a call asks for is one of the kind of answer its function gives -
# a caller who wants another one casts the answer
DTYPE_NOT_POSITION = "{func} answers the position of a row - dtype must be an integer dtype, not {dtype}"
DTYPE_NOT_COUNT = "{func} answers a count of rows - dtype must be an integer dtype, not {dtype}"
DTYPE_NOT_FLAG = "{func} answers a flag - dtype must be bool, not {dtype}"
DTYPE_BOOL_NOT_HELD = "function {func} requires a more complex datatype than bool"
# a float answer takes no integer dtype (#344), nor does a complex one: no
# fraction, no nan and no infinity is an integer, and a caller who wants one
# owns the loss
DTYPE_FLOAT_ANSWER_NOT_INTEGER = (
    "{func} of {values} values answers a {answer} - dtype {dtype} is an integer dtype, which holds no fraction, "
    "no nan and no infinity: cast the values before the call or the answer after it"
)
# an integer answer the narrower integer dtype asked for cannot hold (#318):
# computed in the dtype derived from the values, and refused, not wrapped
ANSWER_OUT_OF_RANGE = (
    "the answer {answer} is out of the range of {dtype}, {low} to {high} - ask for a wider dtype or for none"
)
DTYPE_TEMPORAL_NOT_ANSWERED = (
    "{func} of {values} values answers no {kind_word} - dtype {dtype} is the dtype of a function "
    "that answers a value of temporal values of its kind"
)
# an answer of dates or durations keeps their dtype: no ticks in a dtype of
# numbers, no other unit - the caller casts the answer (#340)
DTYPE_TEMPORAL_ANSWER_KEPT = (
    "an answer of {values} values keeps their dtype - {func} takes no dtype {dtype}: "
    "cast the answer for their ticks or another unit"
)
DTYPE_STRING_NOT_ANSWERED = (
    "{func} of {values} values answers no string - dtype {dtype} is the dtype of a function that hands out strings"
)
# the sort and the topk hand out the values as they are, like numpy's sort and
# partition, which take no dtype either
DTYPE_NOT_TAKEN = (
    "{func} answers in the dtype of the values and takes no dtype, not {dtype} - cast or view the answer instead"
)
# an object answer is the collection's alone: a function of the package
# answers numbers, flags, strings, dates or durations, and none of them as objects
DTYPE_OBJECT_NOT_ANSWERED = (
    "{func} answers no objects - dtype {dtype} is the dtype of func='array' and of a callable of the caller's own"
)
# the arguments of the quantile: a fraction, a percentage for the percentile,
# and one of numpy's methods of interpolation
QUANTILE_OUT_OF_RANGE = "Quantiles must be in the range [0, 1]"
PERCENTILE_OUT_OF_RANGE = "Percentiles must be in the range [0, 100]"
QUANTILE_METHOD_UNKNOWN = "unknown interpolation method '{method}' - use one of {known}"
# the fraction of the way between the two neighbours a quantile falls between
# (a building block of its own, compiled too - no value in the words)
INTERPOLATION_FRACTION_OUT_OF_RANGE = "the fraction of the way between two neighbours must be in the range [0, 1]"
# a size that is no number of groups; only topk's flat rule refuses it otherwise
OUTPUT_SIZE_NOT_SCALAR = "output size must be scalar or None"
# an answer per input item laid into the cells of a size of more dimensions:
# it has a cell for every value, or no place
ONE_PER_ITEM_NO_PLACE = (
    "'{func}' gives one value per input item and cannot fill the {absent} absent group entries of size {size}"
)
# topk answers a matrix with a row per group
TOPK_NEEDS_FLAT_GROUP_IDX = "the topk needs a flat group index, because its answer is a matrix with a row per group"
# the count of the values the topk keeps: a whole number, and none below zero
TOPK_K_NOT_WHOLE = "k must be a whole number of values, got {k!r}"
TOPK_K_NEGATIVE = "k must not be negative, got {k}"
FILL_NONE_NOT_HELD = (
    "fill_value=None fills an object result, which is what func='array' returns and no other function does "
    "(the default of a function is asked for with DEFAULT_FILL_VALUE)"
)
# the values of an object column: the compiled code of the numba backend has
# no dtype for them
OBJECT_COLUMN_NOT_FOR_NUMBA = (
    "the values are an object column - the numba implementation compiles with the dtype of the values "
    "and has none for an object column, the numpy implementation takes it"
)

# the shape of the input along an axis, and of a size per output dimension
VALUES_NOT_ONE_DIMENSIONAL = "a must be scalar or 1 dimensional, use .ravel to flatten. Alternatively specify axis."
AXIS_TOO_LARGE = "axis arg too large for np.ndim(a)"
AXIS_GROUP_IDX_NDIM = "when using axis arg, group_idx must be 1d, or of the same dimensionality as a"
AXIS_GROUP_IDX_NOT_BROADCAST = "group_idx with shape {idx_shape} cannot be broadcast to a with shape {a_shape}"
AXIS_LENGTH_MISMATCH = "a.shape[axis] doesn't match length of group_idx."
AXIS_SIZE_NOT_SCALAR = "when using axis arg, size must be None or scalar."
OUTPUT_SIZE_LENGTH = "output size must be of length {n_dims}"
OUTPUT_SIZE_DIMENSIONS = "{n_sizes} sizes given, but {n_dims} output dimensions specified in index"
NAN_VERSION_SCALAR = "nan-version not supported for scalar input."
MEAN_OF_SCALAR = "cannot take mean with scalar a"
VARIANCE_OF_SCALAR = "cannot take variance with scalar a"
DTYPE_UNDETERMINED = "Can not determine dtype of {value!r}"
ARRAY_FILL_NOT_EMPTY = "fill_value must be None, a scalar or an empty sequence"
COMPLEX_NOT_COMPARABLE = "can not compare float with complex"

# the names of the functions, and what a backend has of them
NO_NAN_VERSION = "{func} does not have a nan-version"
FUNCTION_NOT_AVAILABLE = "No such function available"
FUNC_NOT_A_FUNCTION = "func {func} is neither a valid function string nor a callable object"
CALLABLE_NOT_COMPILED = (
    "numba can only compile a function as func, a callable object is not one of those "
    "(the numpy implementation runs any callable)"
)
MODULE_NO_ATTRIBUTE = "module {module!r} has no attribute {name!r}"

# the pure python implementation: flat labels and values, no axis
PUREPY_NO_AXIS = "axis arg not supported in purepy implementation."
PUREPY_NO_NDIM_IDX = "pure python implementation doesn't accept ndim idx input."
PUREPY_NO_NDIM_INDEXED = "pure python implementation doesn't accept ndim indexed input."
PUREPY_NO_SIZE_SEQUENCE = "pure python implementation doesn't accept a sequence of sizes."
PUREPY_INVALID_LABEL = "invalid value found in group_idx: {value}"

# the array of the caller an answer is written or gathered into
OUT_ONLY_NUMBA = "out= is only supported by the numba implementation"
OUT_ONLY_NAMED = "out= is only supported for named functions"
OUT_SHAPE_OR_DTYPE = "out must have shape {shape} and dtype {dtype}, got shape {out_shape} and dtype {out_dtype}"
UNPACK_OUT_SHAPE = "out with shape {out_shape} does not match the expected shape {shape}"
UNPACK_OUT_DTYPE = "out dtype {out_dtype} does not match the result dtype {dtype}"
UAGGREGATE_SKIPS_NO_ROW = (
    "uaggregate answers every item by its group and takes no skip_negative_idx=True - "
    "an item of a skipped negative label has no group"
)
STEPS_NOT_1D = "n is supposed to be 1d array."

# the labelling of values, and of several label vectors combined
VALUES_NOT_1D = "the values must be a 1d array."
TO_LABELS_VALUES_NOT_1D = f"to_labels: {VALUES_NOT_1D}"
TO_LABELS_REFUSED = "to_labels: {error}"
TO_LABELS_NOT_COMPILED = "to_labels: no labelling of {dtype!r} values in jitted code."
TO_LABELS_DTYPE_NOT_INTEGER = "to_labels: the dtype of the labels must be a numpy integer type, got {dtype}."
LABELS_DTYPE_NOT_INTEGER = "the labels must be of an integer dtype, got {dtype!r}."
LABELS_DO_NOT_FIT = "the labels of {rows} values do not fit into {dtype}."
# the same sentence for the compiled code, which can only concatenate
LABELS_DO_NOT_FIT_PREFIX = "the labels of the values do not fit into "
STRATA_NOT_1D = "the strata must be a 1d array."
MASK_WITHOUT_GROUP_0 = "the mask must have a group 0."
LABEL_VECTORS_NONE = "at least one label vector is needed."
LABEL_VECTORS_NOT_1D = "the label vectors must be 1d arrays."
LABEL_VECTORS_LENGTHS = "the label vectors must have the same lengths."
COMBINED_LABELS_TOO_MANY = "the combined labels do not fit into an int64."
DATETIMES_NOT_1D = "the datetimes must be a 1d array."
DATETIMES_NOT_DATETIME = "the datetimes must be of a datetime dtype, got {dtype!r}."
FREQUENCY_UNKNOWN = "unknown frequency {freq!r}, known are: {known}."

# the reference: the group loop of the tests, for the functions it knows
REFERENCE_FUNCTION_UNKNOWN = "aggregate_ref does not know {func!r}"
REFERENCE_NEEDS_SIZE = "aggregate_ref needs a size for multi-dimensional labels"
REFERENCE_INDEX_TOO_LARGE = "a group index is too large for the requested size"

# the groupby over named columns
LABEL_KEYS_NONE = "label_keys: at least one key is needed."
LABEL_KEYS_LENGTHS = "label_keys: the keys must have the same lengths."
LABEL_KEYS_NOT_LABELS = "label_keys: label=False takes keys that are group labels - integers from 0 on."
LABEL_KEYS_TOO_MANY = "label_keys: too many combinations of the keys for 64 bit ids."
GROUPBY_COLUMN_NOT_FOUND = "Column not found: {name!r}"
GROUPBY_FUNCTION_UNKNOWN = "groupby: unknown function {func!r}; known are {known}."
GROUPBY_TYPE_UNKNOWN = "groupby: no grouping of a {type_name}; a mapping of arrays, a pandas or a polars object is."
GROUPBY_POLARS_NOT_EAGER = "groupby: no grouping of a polars {type_name}; collect it into a DataFrame first."
AGG_NOTHING_ASKED = "agg: a function or named aggregations are needed."
AGG_FUNCTION_NOT_NAMED = "agg: the function is given by its name, or a dict of the names by column."

# the strings of numpy: a column of them is counted, ordered and handed out by
# the functions that compute nothing with their values
STRING_KINDS = "U"
BYTES_KINDS = "S"
STRINGS_NOT_TAKEN = "{func} is not defined for strings - they are counted, ordered and handed out, by: {known}"
BYTES_NOT_TAKEN = "byte strings are not taken as values - decode them into strings (numpy's str dtype)"
STRING_DTYPE_NEEDED = "the dtype of a result of strings is one of strings, not {dtype}"
STRING_DTYPE_TOO_NARROW = "the dtype {dtype} is narrower than the strings of the values ({width} characters)"
STRINGS_NOT_COMPILED = (
    "the kernel {func} is not compiled for strings - aggregate() answers them with the numpy implementation"
)
FILL_IS_STRING_OF_ARRAY = "the fill value is the element of an array of strings - hand it over as str(value)"
FILL_NOT_A_STRING = "the fill value of a result of strings is a string, not {fill!r}"
FILL_STRING_TOO_LONG = "the fill value {fill!r} is longer than the strings of the result ({width} characters)"

# the dtypes a call may have: the labels are integers, the values are numbers
INTEGER_KINDS = "iu"
NUMERIC_KINDS = "iufcb"

# the functions whose result holds a None: only the object array of ``array``
NONE_RESULT_FUNCTIONS = frozenset({"array"})
# the functions that answer in the dtype of the values and refuse a dtype
VALUES_DTYPE_FUNCTIONS = frozenset({"sort", "topk"})
# the functions whose fill is no single value of a group: their rules are their own
OWN_FILL_SHAPE_FUNCTIONS = VALUES_DTYPE_FUNCTIONS | NONE_RESULT_FUNCTIONS

# bounds of exact reductions: integers beyond these magnitudes round silently
# in float64 (2**53 itself is still exact, hence the inclusive limit)
EXACT_FLOAT64_INTEGER_LIMIT = 2**53
# largest magnitude int64 deviations represent exactly (variance centers on
# each group's first value)
INT64_DEVIATION_LIMIT = 2**63 - 1
INT64_MIN = -(2**63)


# the marker that asks for the default fill value of a function - the rules of
# a fill leave it to the resolution of the default (``fills.resolve_fill_value``)


class DefaultFillMarker:
    """The type of the marker that asks for the default fill value of a
    function, resolved against the dtype of the answer (see
    ``fills.resolve_fill_value``).
    """

    def __repr__(self) -> str:
        return "DEFAULT_FILL_VALUE"


DEFAULT_FILL_VALUE = DefaultFillMarker()


# ---------------------------------------------------------------------------
# the predicates that go with the words
#
# every predicate answers its question for numpy dtypes, dtype names and python types


def _dtype_kind(dtype: Any) -> str | None:
    """The kind of a numpy dtype, or None for what is not one."""
    return getattr(dtype, "kind", None)


def count_groups(group_idx: npt.NDArray[np.integer] | Sequence[int]) -> int:
    """The number of the groups the labels name, where no size is given: one
    past the largest label - none where every label is negative (skipped, or
    refused by the kernel after).

    A python integer, whatever the dtype of the labels: an unsigned label
    beyond int64 stays what it is.  An array is asked for its largest label
    by numpy, a sequence by python.
    """
    largest = int(max(group_idx) if isinstance(group_idx, Sequence) else group_idx.max())
    return max(largest + 1, 0)


def is_integer_dtype(dtype: Any) -> bool:
    """Whether the labels are of an integer dtype (a bool is not: labels index groups)."""
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in INTEGER_KINDS
    if isinstance(dtype, str):
        return dtype.startswith(("int", "uint"))
    return isinstance(dtype, type) and issubclass(dtype, int) and not issubclass(dtype, bool)


def count_dimensions(values: Any) -> int:
    """How deep a sequence of labels reaches: the ndim of an array, the nesting of lists.

    The pure python path reads its labels as a python sequence and never makes
    an array of them, so for it the depth of the nesting is what measures the
    same thing an array's ndim measures.
    """
    ndim = getattr(values, "ndim", None)
    if ndim is not None:
        return int(ndim)
    depth = 0
    while isinstance(values, Sequence) and not isinstance(values, str) and len(values):
        depth += 1
        values = values[0]
    return depth


def is_string_dtype(dtype: Any) -> bool:
    """Whether the dtype is the one of the strings of numpy - the dtype, its
    name (``"U5"``, ``"str"``) or the python type."""
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in STRING_KINDS
    if isinstance(dtype, str):
        return dtype.lstrip("<>=|").startswith(("U", "str"))
    return isinstance(dtype, type) and issubclass(dtype, str)


def is_bytes_dtype(dtype: Any) -> bool:
    """Whether the dtype is the one of the byte strings of numpy, or the python ``bytes``."""
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in BYTES_KINDS
    return isinstance(dtype, type) and issubclass(dtype, bytes)


def check_string_function(func: Any) -> None:
    """Refuse a function that computes with its values for a column of strings.

    A callable of the caller is no function of the table and is not asked: it
    gets the strings and says itself what it makes of them.
    """
    if isinstance(func, str) and not takes_strings(func):
        known = ", ".join(name for name, spec in FUNCTIONS.items() if spec.strings)
        raise TypeError(STRINGS_NOT_TAKEN.format(func=func, known=known))


def is_numeric_dtype(dtype: Any) -> bool:
    """Whether the values are numbers - the dtypes every function computes
    with (strings and temporal values have rules of their own, bytes and
    structured dtypes are refused).
    """
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in NUMERIC_KINDS
    if isinstance(dtype, str):
        return dtype.startswith(("int", "uint", "float", "complex", "bool"))
    return isinstance(dtype, type) and issubclass(dtype, (int, float, complex))


def is_inexact_dtype(dtype: Any) -> bool:
    """True for everything that can hold nan - numpy dtypes by kind, python types by identity."""
    kind = _dtype_kind(dtype)
    if kind is not None:  # a numpy dtype
        return kind in "fc"
    if isinstance(dtype, str):
        return dtype.startswith(("float", "complex"))
    return isinstance(dtype, type) and issubclass(dtype, (float, complex))


def holds_nan(dtype: Any) -> bool:
    """Whether a dtype can hold a nan: the inexact ones, and the object one,
    which holds anything at all."""
    kind = _dtype_kind(dtype)
    return kind == "O" or is_inexact_dtype(dtype)


def is_complex_dtype(dtype: Any) -> bool:
    """True for complex numpy dtypes, the complex builtin and complex dtype strings."""
    kind = _dtype_kind(dtype)
    if kind is not None:  # a numpy dtype
        return kind == "c"
    if isinstance(dtype, str):
        return dtype.startswith("complex")
    # NumPy's complex64 and clongdouble do not inherit from Python's complex.
    # Inspect the public scalar base without importing the optional dependency.
    return isinstance(dtype, type) and any(
        base is complex or (base.__module__ == "numpy" and base.__name__ == "complexfloating") for base in dtype.__mro__
    )


# a single value stands for a column of it only where the answer needs no
# more than the number of the rows
SCALAR_INPUT_FUNCS = ("sum", "prod", "len")
SCALAR_INPUT_REFUSED = "scalar inputs are supported only for 'sum', 'prod' and 'len'"


def check_scalar_input(func: Any) -> None:
    """Refuse a single value as the input of a function that needs the values."""
    if func not in SCALAR_INPUT_FUNCS:
        raise ValueError(SCALAR_INPUT_REFUSED)


def is_scalar_input(a: Any) -> bool:
    """Whether the aggregated data is a single value instead of a sequence.

    NumPy free on purpose; ``isinstance(a, (int, float, complex))`` alone
    would miss non-python numpy scalars like ``np.float32``.
    """
    return getattr(a, "ndim", None) == 0 or isinstance(a, (int, float, complex))


# the pure python implementation computes with python objects and has no
# numpy to reach the ticks of a date or a duration
TEMPORAL_VALUES_NOT_SUPPORTED = "pure python implementation doesn't accept datetime64 and timedelta64 values."


def temporal_kind(value: Any) -> str | None:
    """The temporal kind of a value, or None - told without numpy: a scalar
    of one of the two temporal dtypes carries its kind on its own dtype.
    """
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    if isinstance(kind, str) and kind in TEMPORAL_KINDS:
        return kind
    return None


# what a plain python sequence of numbers is made of, as a kind of numpy: the
# sequence has no dtype, its values tell what it holds
PYTHON_KINDS = {bool: "b", int: "i", float: "f", complex: "c"}
# the kinds of a python scalar fill, asked in this order: a bool is an int too
_PYTHON_FILL_KINDS = (*PYTHON_KINDS.items(), (str, "U"), (bytes, "S"))


def resolve_dtype_kind(dtype: npt.DTypeLike) -> str:
    """The kind of a dtype as numpy spells it - of a numpy dtype, of a python
    type, and of the name or the scalar type numpy reads a dtype from."""
    kind = _dtype_kind(dtype)
    if isinstance(kind, str):
        return kind
    if isinstance(dtype, type) and not dtype.__module__.startswith("numpy"):
        if dtype in PYTHON_KINDS:
            return PYTHON_KINDS[dtype]
        if issubclass(dtype, str):
            return "U"
        if issubclass(dtype, bytes):
            return "S"
        return "O"
    # (a dtype named by a string or by a scalar type of numpy is numpy's to
    # read: the module itself must not import numpy, a caller who names one has it)
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    return str(np.dtype(dtype).kind)


def resolve_fill_kind(value: Any) -> str | None:
    """The kind of a scalar fill value as numpy spells it, or ``None`` for one
    that is no scalar (a sequence, an array, ``None``, an object).

    A python number is of its own type, a scalar of numpy of its dtype - a
    date and a duration among them, which numpy counts among the integers.
    """
    kind = temporal_kind(value)
    if kind is not None:
        return kind
    for python_type, python_kind in _PYTHON_FILL_KINDS:
        if isinstance(value, python_type):
            return python_kind
    numpy_kind = getattr(getattr(value, "dtype", None), "kind", None)
    if isinstance(numpy_kind, str) and not hasattr(value, "__len__"):
        return numpy_kind
    return None


def name_numpy_dtype(dtype: npt.DTypeLike) -> str:
    """The dtype as numpy names it (``<U3``, ``float64``) - a type of python by
    its name where numpy is not there to name it."""
    try:
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return name_dtype(dtype)
    return str(np.dtype(dtype))


def string_width(dtype: npt.DTypeLike) -> int:
    """The characters a string of a dtype of numpy's strings holds."""
    import numpy as np  # noqa: PLC0415 - only numpy's strings have a width

    return int(np.dtype(dtype).itemsize // np.dtype("U1").itemsize)


def name_dtype(dtype: npt.DTypeLike) -> str:
    """The dtype as a complaint names it: a numpy dtype by its string, a type by
    its name, anything else as it was written."""
    if _dtype_kind(dtype) is not None:
        return str(dtype)
    return str(getattr(dtype, "__name__", dtype))


# ---------------------------------------------------------------------------
# the checks of the fill value of a call
#
# what a fill value is, against the values it fills a group of and against the
# dtype of the answer - asked of the backends and of the reference alike


def fill_unit_refusal(fill: Any, a_dtype: Any) -> LossyConversionError:
    """The complaint about a date or a duration of another unit that the unit
    of the values holds no whole number of ticks of - ``fill`` is the value,
    or its type where compiled code knows no more of it."""
    return LossyConversionError(FILL_UNIT_NOT_HELD.format(fill=fill, dtype=a_dtype))


def tick_range_refusal(fill: Any) -> OutOfRangeError:
    """The complaint about a fill whose tick in the unit of the values is
    beyond the int64 of the ticks, in the words of ``resolve_result_fill_number``."""
    low, high = cast("tuple[int, int]", resolve_integer_range("int64"))
    return OutOfRangeError(FILL_OUT_OF_RANGE.format(fill=fill, dtype="int64", low=low, high=high))


def temporal_fill_refusal(fill_value: Any, a_dtype: Any) -> TypeError:
    """The complaint about a fill of dates or durations that names none of
    them - a fraction of a tick, a string, a sequence - in the words of the
    kind of the fill: a sequence or an array names a value per place, and no
    place of the answer."""
    fill_kind = resolve_fill_kind(fill_value)
    if fill_kind is not None:
        fill_word = FILL_WORDS.get(fill_kind, "a value")
    else:
        fill_word = "a sequence" if hasattr(fill_value, "__len__") else "a value"
    return TypeError(
        FILL_NOT_A_TEMPORAL_VALUE.format(
            fill=fill_value, fill_word=fill_word, value_word=KIND_WORDS[a_dtype.kind], dtype=a_dtype.name
        )
    )


def fill_kind_refusal(fill: str, fill_kind: str, a_dtype: Any, a_kind: str | None = None) -> TypeError:
    """The complaint about a fill of one kind among values of another.

    ``fill`` is the subject of the sentence, as far as the caller reaches the
    value: the python call names it, the typing function of a kernel knows its
    type only and says "the fill value".  ``a_kind`` is the kind of the values
    where the caller had to look it up itself - of a python type, say, which
    carries no dtype of its own.
    """
    fill_word = KIND_WORDS[fill_kind]
    kind = a_kind if a_kind is not None else getattr(a_dtype, "kind", None)
    value_word = KIND_WORDS.get(kind if isinstance(kind, str) else "?", "value")
    return TypeError(
        FILL_NOT_A_VALUE_OF_THESE.format(
            fill=fill,
            fill_kind=fill_word,
            value_word=value_word,
            dtype=getattr(a_dtype, "name", None) or getattr(a_dtype, "__name__", None) or "no dtype",
        )
    )


def check_fill_kind(fill_value: AFillValue, a_dtype: Any) -> None:
    """Refuse a date and a duration as the fill of values that hold neither.

    Asked of the dtype of the *values* and not of the answer: the answer of a
    function is often no temporal value (a count, a position, the ticks of a
    duration) and takes a number, while the fill of a temporal column is a
    value of that column's kind and unit.  NumPy casts the one into the other
    anyway - five seconds into the number five, a date into its seconds since
    the epoch - which fills no group with what the caller named.
    """
    fill_kind = temporal_kind(fill_value)
    if fill_kind is None:
        return
    kind = getattr(a_dtype, "kind", None)
    if not isinstance(kind, str):
        # no dtype: the python type of the values, where one exists
        kind = PYTHON_KINDS.get(a_dtype, "") if isinstance(a_dtype, type) else ""
    if kind not in KNOWN_KINDS or kind == fill_kind:
        return
    raise fill_kind_refusal(f"fill_value {fill_value!r}", fill_kind, a_dtype, kind)


def check_filling_with_none(key: str) -> None:
    """Refuse ``None`` as fill where no result can hold it (``DEFAULT_FILL_VALUE``
    asks for a function's default; ``None`` is only the fill of ``func='array'``).

    ``key`` is the caller-resolved name in the fill value table.
    """
    if key not in NONE_RESULT_FUNCTIONS:
        raise TypeError(FILL_NONE_NOT_HELD)


def check_fill_is_one_value(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike) -> None:
    """Refuse a fill that is no single value of a result of numbers or flags,
    in every backend alike (#328): a sequence names a value per place, and a
    group holds one, and a date or a duration is no flag.  ``dtype`` is the
    dtype of the result; a flag answers ``bool`` whatever it is.  The sort,
    the topk and the collecting function have rules of their own, a callable
    of the caller's own is asked nothing, and a 0-d array is the one value it
    holds.

    Example: ``fill_value=[1, 2]`` of a ``sum`` and
    ``fill_value=np.datetime64(1, "s")`` of an ``anynan`` are a ``TypeError``.
    """
    if function_spec(func_name) is None or func_name in OWN_FILL_SHAPE_FUNCTIONS:
        return
    is_flag = answers_flag(func_name)
    result_kind = "b" if is_flag else resolve_dtype_kind(dtype)
    if result_kind not in NUMERIC_KINDS:
        return
    ndim = getattr(fill_value, "ndim", None)
    fill_kind = temporal_kind(fill_value)
    if (ndim is not None and ndim > 0) or (
        ndim is None and isinstance(fill_value, Sequence) and not isinstance(fill_value, (str, bytes))
    ):
        fill_word = "a sequence"
    elif is_flag and fill_kind is not None:
        fill_word = f"a {KIND_WORDS[fill_kind]}"
    else:
        return
    dtype_name = "bool" if is_flag else name_numpy_dtype(dtype)
    raise TypeError(FILL_NOT_HELD.format(fill=fill_value, fill_word=fill_word, dtype=dtype_name))


def position_or_count_refusal(func_name: object) -> str | None:
    """The words a function refuses a fill with that is no integer: the ones of
    a position or of a count, ``None`` for every other function."""
    if answers_position(func_name):
        return FILL_NOT_POSITION
    if answers_count(func_name):
        return FILL_NOT_COUNT
    return None


def resolve_fill_number(fill_value: AFillValue, result_kind: str) -> AFillValue:
    """The fill as the number an answer of ``result_kind`` takes it for: a
    complex number with a zero imaginary part is the real number it holds
    where the answer is real, and a whole float the python integer it is
    where the answer is an integer or a flag (#344).  Every other fill is
    handed on as it is - one the answer does not hold is refused by
    ``resolve_result_fill_number``.

    Example: ``3+0j`` among floats is ``3.0``, ``3.0`` and ``3+0j`` among
    integers are ``3``; ``3.5`` and ``3+1j`` stay what they are.
    """
    fill_kind = resolve_fill_kind(fill_value)
    if fill_kind == "c" and result_kind in "biuf":
        number = cast("complex", fill_value)
        if number.imag != 0:
            return fill_value
        fill_value = number.real
        fill_kind = "f"
    if fill_kind == "f" and result_kind in "biu" and cast("float", fill_value).is_integer():
        # (the float of its own width: a long double holds integers no
        # float64 holds, which a detour through it would round)
        return int(cast("float", fill_value))
    return fill_value


def resolve_position_or_count_fill(func_name: object, fill_value: AFillValue) -> AFillValue:
    """The fill of a position or of a count as the integer it is decided to be
    (#344, ``resolve_fill_number``) - checked to be a whole number before
    (``check_position_or_count_fill``); the fill of every other function as
    it is.  Example: ``5.0`` and ``5+0j`` fill the absent group of an argmax
    with the position 5."""
    if position_or_count_refusal(func_name) is None:
        return fill_value
    return resolve_fill_number(fill_value, "i")


def check_position_or_count_fill(func_name: object, fill_value: AFillValue, refuses_temporal: bool = False) -> None:
    """Refuse a fill an arg reduction answers no position with, or a count no
    count, in every backend alike: the position of a row and the number of
    rows are whole numbers, and so is the fill of a group without one.  A
    number is decided by its value (#344): ``5.0`` is the position 5, while
    ``1.5`` and a nan are a ``LossyConversionError``, an infinity, beyond
    every integer, an ``OutOfRangeError``; a sequence, a string and a complex
    number with an imaginary part are no number of a position and a
    ``TypeError``.  A bool is the integer it is; the default
    is the package's own, ``None`` is refused where nothing can hold it.

    A date and a duration are refused by the rules of their kind, in the
    words of the temporal operation - unless ``refuses_temporal``: a kernel
    called on its own has no such operation, and would read the tick.
    """
    if fill_value is None or isinstance(fill_value, DefaultFillMarker):
        return
    refusal = position_or_count_refusal(func_name)
    if refusal is None:
        return
    if temporal_kind(fill_value) is not None and not refuses_temporal:
        return
    # (a scalar of numpy tells its kind by its dtype and has no length - an
    # array has one, even of no dimension, and is no scalar the compiled
    # backend could take.  Another number of python is no number numpy or
    # the compiler know)
    number = resolve_fill_number(fill_value, "i")
    if resolve_fill_kind(number) in ("b", "i", "u") and not hasattr(number, "__len__"):
        return
    if resolve_fill_kind(number) == "f":
        if is_infinite(number):
            raise OutOfRangeError(refusal.format(func=func_name, fill=fill_value))
        raise LossyConversionError(refusal.format(func=func_name, fill=fill_value))
    raise TypeError(refusal.format(func=func_name, fill=fill_value))


def is_infinite(number: AFillValue) -> bool:
    """Whether a float is an infinity - beyond the range of every integer
    dtype, where a fraction and a nan are inside it."""
    return abs(float(cast("float", number))) == float("inf")


# the kinds of the fill a result of numbers or flags holds - an integer one
# only inside its range, a flag only the two of them, a float one only inside
# the range of its finite values
HELD_FILL_KINDS = {"b": "biu", "i": "biu", "u": "biu", "f": "biuf", "c": "biufc"}


def resolve_integer_range(dtype: npt.DTypeLike) -> tuple[int, int] | None:
    """The smallest and the largest value of an integer dtype - ``None`` for the
    integers of python without numpy, which have no range."""
    if resolve_dtype_kind(dtype) == "b":
        return 0, 1
    try:
        # numpy imported here, not at the top: the module must be importable
        # without numpy, but the range of an integer dtype is numpy's
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return None
    info = np.iinfo(np.dtype(dtype))
    return int(info.min), int(info.max)


def resolve_float_range(dtype: npt.DTypeLike) -> tuple[np.floating, np.floating] | None:
    """The smallest and the largest finite value of a float dtype, and of each
    part of a complex one, as numpy writes them - ``None`` for the floats of
    python without numpy."""
    try:
        # numpy imported here, not at the top: the range of a float dtype is numpy's
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return None
    info = np.finfo(np.dtype(dtype))
    return info.min, info.max


def is_beyond_float_range(fill_value: AFillValue, dtype: npt.DTypeLike) -> bool:
    """Whether a finite number turns into an infinity when it is cast to a
    float dtype - in either part, for a complex number or a complex dtype.
    Such a fill is out of the range of the dtype.

    A nan and an infinity are floats of every width, and a number that merely
    rounds is held.  Example: in float32, ``1e300`` is beyond the range,
    ``3.4028235e+38`` (how numpy writes the largest float32) rounds to it.
    """
    fill_kind = resolve_fill_kind(fill_value)
    if fill_kind is None or fill_kind not in "biufc":
        return False
    try:
        # numpy imported here, not at the top: the floats of a dtype are numpy's
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return False
    # (the float of a part: of a complex dtype, the float of its width)
    part_type = np.finfo(np.dtype(dtype)).dtype.type
    number = cast("complex", fill_value)
    parts = (number.real, number.imag) if fill_kind == "c" else (number,)
    for part in parts:
        try:
            value = float(cast("float", part))
        except OverflowError:
            # an integer of python beyond every float of python, float64
            return True
        if value != value or abs(value) == float("inf"):
            continue
        with np.errstate(over="ignore"):
            if np.isinf(part_type(value)):
                return True
    return False


def resolve_result_fill_number(fill_value: AFillValue, dtype: npt.DTypeLike, requested: bool) -> AFillValue:
    """The fill as the number a result of numbers or flags holds it
    (``resolve_fill_number``), refused where the result does not hold it, in every
    backend alike: a fill of another type with a ``TypeError`` - a complex
    number for floats or integers, a string or a byte string for any of them
    - and a number the result cannot hold: one out of the range of an
    integer, a flag or a float, a finite float beyond the largest one of the
    dtype among them (``is_beyond_float_range``) and an infinity among
    integers or flags, with an ``OutOfRangeError``, and a float that is no
    whole number among integers or flags with a ``LossyConversionError``.  A number is
    decided by its value (#344, ``resolve_fill_number``): ``3.0`` among
    integers is the integer 3, ``3+0j`` among floats the float 3.0.  A fill
    is never cut.

    Where the caller asked for no dtype (``requested`` false), the dtype is
    the one derived from the values and widened for the fill
    (``dtypes.widen_for_fill``), which holds every fill but one of another
    kind and one beyond the range of the widest float: a float that is left
    with integers is a whole number of their range.  A sequence, a date, a
    duration and a result of another kind have rules of their own.  The
    dtype is named as numpy names it, whatever spelling the caller chose
    (``"i1"`` is ``int8``).
    """
    fill_kind = resolve_fill_kind(fill_value)
    result_kind = resolve_dtype_kind(dtype)
    if fill_kind is None or fill_kind in TEMPORAL_KINDS or result_kind not in NUMERIC_KINDS:
        return fill_value
    words = {"fill": fill_value, "dtype": name_numpy_dtype(dtype)}
    number = fill_value
    if fill_kind in ("f", "c"):
        # (an integer, a flag and a string are what they are)
        number = resolve_fill_number(fill_value, result_kind)
        fill_kind = cast("str", resolve_fill_kind(number))
    if fill_kind == "f" and result_kind in "b" + INTEGER_KINDS:
        if result_kind in INTEGER_KINDS and not requested:
            return number
        bounds = resolve_integer_range(dtype)
        if is_infinite(number) and bounds is not None:
            raise OutOfRangeError(FILL_OUT_OF_RANGE.format(low=bounds[0], high=bounds[1], **words))
        if is_infinite(number):
            # (the integers of python without numpy have no range to name)
            raise OutOfRangeError(FILL_NOT_WHOLE.format(**words))
        raise LossyConversionError(FILL_NOT_WHOLE.format(**words))
    if fill_kind not in HELD_FILL_KINDS[result_kind]:
        raise TypeError(FILL_NOT_HELD.format(fill_word=FILL_WORDS.get(fill_kind, "a value"), **words))
    if result_kind in "b" + INTEGER_KINDS:
        bounds = resolve_integer_range(dtype)
        if bounds is not None and not bounds[0] <= int(cast("SupportsInt", number)) <= bounds[1]:
            raise OutOfRangeError(FILL_OUT_OF_RANGE.format(low=bounds[0], high=bounds[1], **words))
        return number
    if is_beyond_float_range(number, dtype):
        low, high = cast("tuple[np.floating, np.floating]", resolve_float_range(dtype))
        # (as numpy writes a float of the dtype - formatted, it would be a float64)
        raise OutOfRangeError(FILL_OUT_OF_RANGE.format(low=str(low), high=str(high), **words))
    return number


# ---------------------------------------------------------------------------
# the checks of the exactness of the reductions
#
# The mean and variance of integers can be exact; these checks refuse the
# inputs where float64 or int64 would round silently.


def mean_overflow_message(count: int, bound: int) -> str:
    """The complaint about an integer mean float64 cannot compute exactly,
    built by concatenation so numba can build it too.
    """
    return (
        "cannot compute an exact mean of "
        + str(count)
        + " integer values with magnitude up to "
        + str(bound)
        + ": their sums can exceed +/-"
        + str(EXACT_FLOAT64_INTEGER_LIMIT)
        + ", the range float64 represents exactly - cast the input to a float dtype to accept "
        + "rounding, or use sum and len"
    )


def variance_span_overflow_message(low_text: str, high: int) -> str:
    """The complaint about an integer variance int64 cannot center exactly.

    ``low_text`` comes as text: numba's ``str()`` of the smallest int64 wraps
    and fails to size the string buffer.
    """
    return (
        "cannot compute an exact variance: the integer values span ["
        + low_text
        + ", "
        + str(high)
        + "], wider than +/-"
        + str(INT64_DEVIATION_LIMIT)
        + ", so centering each group on its first value would overflow the signed 64-bit "
        + "deviation - cast the input to a float dtype first"
    )


def check_integer_mean_overflow(count: int, bound: int) -> None:
    """Refuse integer moments float64 cannot compute exactly (no exact integer
    fallback exists; the mean is computed exactly instead).
    """
    if count * bound > EXACT_FLOAT64_INTEGER_LIMIT:
        raise OverflowError(mean_overflow_message(count, bound))


def check_integer_variance_span_overflow(low: int, high: int) -> None:
    """Refuse integer variances whose exact centering would overflow int64."""
    if high - low > INT64_DEVIATION_LIMIT:
        raise OverflowError(variance_span_overflow_message(str(low), high))


# ---------------------------------------------------------------------------
# the checks of the requested dtype of a call


def check_complex_dtype(
    a_dtype: npt.DTypeLike, dtype: npt.DTypeLike | None, func_str: str | Callable[..., AScalar]
) -> None:
    """Complain when a non-complex ``dtype`` is requested for complex input.

    The pure python backend needs this itself, since python numbers carry
    no dtype and would silently ignore the request.
    """
    if (
        dtype is not None
        and is_complex_dtype(a_dtype)
        and not is_complex_dtype(dtype)
        and func_str not in complex_real_result
    ):
        raise TypeError(
            f"function {func_str} cannot aggregate complex values into the non-complex dtype "
            f"{dtype} - pass a complex dtype to keep the imaginary part"
        )


def check_requested_dtype(func: object, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None = None) -> None:
    """Refuse a ``dtype`` of another kind than the answer of the function,
    before anything is computed: a position and a count are integers, a flag
    is a bool, a date and a duration are answered by a function that answers a
    value of temporal values of that kind, and strings where strings come out.

    ``values_dtype`` is the dtype of the values, or the python type of them;
    where it is not known yet (a sequence before its validation), the rules
    of the values are asked again once it is.  A callable of the caller gets
    the dtype it asks for, and the collecting function has an object answer
    of its own - no other function answers objects.  The sort and the topk
    answer in the dtype of the values and take none at all.  A function that
    hands out strings answers in a dtype of strings at least as wide as they
    are.  A float answer takes no integer dtype (#344): no function of float
    or complex values, and none that answers a float of integers or flags
    (``functions.answers_float_of_integers``) - the mean of ``[1, 2]`` in
    int64 is refused, its sum is not.
    """
    spec = function_spec(func)
    if dtype is None or spec is None or spec.result is object:
        return
    kind = resolve_dtype_kind(dtype)
    words = {"func": func, "dtype": name_dtype(dtype)}
    if func in VALUES_DTYPE_FUNCTIONS:
        raise TypeError(DTYPE_NOT_TAKEN.format(**words))
    if kind == "O":
        raise TypeError(DTYPE_OBJECT_NOT_ANSWERED.format(**words))
    if answers_position(func) or answers_count(func):
        if kind not in INTEGER_KINDS:
            raise TypeError((DTYPE_NOT_POSITION if answers_position(func) else DTYPE_NOT_COUNT).format(**words))
        return
    if answers_flag(func):
        if kind != "b":
            raise TypeError(DTYPE_NOT_FLAG.format(**words))
        return
    if kind == "b":
        raise TypeError(DTYPE_BOOL_NOT_HELD.format(**words))
    if values_dtype is None:
        return
    values_kind = resolve_dtype_kind(values_dtype)
    if values_kind == "O":
        # an object column says nothing of what it holds
        return
    values = name_dtype(values_dtype)
    if kind in INTEGER_KINDS and (
        values_kind in "fc" or (values_kind in "b" + INTEGER_KINDS and answers_float_of_integers(func))
    ):
        # (the squared magnitudes of complex values are real)
        answer = "complex number" if values_kind == "c" and func not in complex_real_result else "float"
        raise TypeError(DTYPE_FLOAT_ANSWER_NOT_INTEGER.format(values=values, answer=answer, **words))
    if values_kind in STRING_KINDS and hands_out_values(func):
        # a group is answered with one of its strings: a dtype of strings, as
        # wide as the strings are - python strings have no width
        if kind not in STRING_KINDS:
            raise TypeError(STRING_DTYPE_NEEDED.format(dtype=name_numpy_dtype(dtype)))
        if not isinstance(values_dtype, type) and string_width(dtype) < string_width(values_dtype):
            raise TypeError(
                STRING_DTYPE_TOO_NARROW.format(dtype=name_numpy_dtype(dtype), width=string_width(values_dtype))
            )
    if kind in TEMPORAL_KINDS and values_kind != kind:
        raise TypeError(DTYPE_TEMPORAL_NOT_ANSWERED.format(kind_word=KIND_WORDS[kind], values=values, **words))
    if kind in STRING_KINDS + BYTES_KINDS and values_kind not in STRING_KINDS:
        raise TypeError(DTYPE_STRING_NOT_ANSWERED.format(values=values, **words))


def check_temporal_dtype(func: object, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None) -> None:
    """Refuse a ``dtype`` of an answer of dates or durations other than the
    dtype of the values, before anything is computed (#340): a dtype of
    numbers would hand out their ticks, another unit a conversion the caller
    can make on the answer.  Positions, counts and flags keep their own rule
    (``check_requested_dtype``), the collecting function its objects, and a
    callable of the caller gets the dtype it asks for.

    Example: the ``mean`` of ``datetime64[D]`` values takes
    ``dtype="M8[D]"``, and refuses ``float64`` and ``"M8[s]"``.
    """
    values_kind = _dtype_kind(values_dtype)
    if dtype is None or values_dtype is None or values_kind is None or values_kind not in TEMPORAL_KINDS:
        return
    spec = function_spec(func)
    # (a position, a count, a flag and the collection answer a type of their own)
    if spec is None or isinstance(spec.result, type):
        return
    # (the values are numpy's, so their dtype reads the other one in any
    # spelling - no numpy is imported here, this module runs without it)
    if values_dtype != dtype:
        raise TypeError(
            DTYPE_TEMPORAL_ANSWER_KEPT.format(values=name_dtype(values_dtype), func=func, dtype=name_numpy_dtype(dtype))
        )


def answer_range_refusal(answer: SupportsInt, dtype: npt.DTypeLike) -> OutOfRangeError:
    """The complaint about an integer answer the integer dtype asked for
    cannot hold (#318), in the words compiled code builds as well."""
    low, high = cast("tuple[int, int]", resolve_integer_range(dtype))
    return OutOfRangeError(
        ANSWER_OUT_OF_RANGE.format(answer=int(answer), dtype=name_numpy_dtype(dtype), low=low, high=high)
    )


def check_integer_answers(answers: Iterable[SupportsInt], dtype: npt.DTypeLike) -> None:
    """Refuse the first of the integer answers of a call - in the order of
    the answer, a group after a group, a row after a row - that the integer
    dtype asked for cannot hold (#318): an answer is never wrapped into a
    narrower dtype.  Every implementation names the same one, compiled code
    the one it meets first where it writes the answer.  Without numpy the
    integers of python have no range, and nothing is refused.

    Example: the sums ``[300, 2, -200]`` asked for in int8 are refused for
    the 300; a sum of ``[1, 2, 3]`` is 6, which int8 holds.
    """
    bounds = resolve_integer_range(dtype)
    if bounds is None:
        return
    low, high = bounds
    for answer in answers:
        if not low <= int(answer) <= high:
            raise answer_range_refusal(answer, dtype)


# ---------------------------------------------------------------------------
# the arguments a function has of its own
#
# checked before the input in every backend, the way the compiled backend
# checks them before its driver runs


def check_quantile_arguments(func: str, q: Any, method: Any) -> None:
    """The quantile is a fraction, the percentile a percentage, and the method
    one of numpy's."""
    is_percentile = func.removeprefix("nan") == "percentile"
    if not 0.0 <= q <= (100.0 if is_percentile else 1.0):
        raise ValueError(PERCENTILE_OUT_OF_RANGE if is_percentile else QUANTILE_OUT_OF_RANGE)
    if method not in QUANTILE_METHODS:
        raise ValueError(QUANTILE_METHOD_UNKNOWN.format(method=method, known=sorted(QUANTILE_METHODS)))


def check_function_arguments(func: object, kwargs: dict[str, Any]) -> None:
    """The arguments the function has of its own, as the call names them: the
    quantile and its method, and the ``k`` of the topk."""
    base = func.removeprefix("nan") if isinstance(func, str) else None
    if base in ("quantile", "percentile"):
        check_quantile_arguments(
            base,
            kwargs.get("q", func_argument_default(base, "q")),
            kwargs.get("method", func_argument_default(base, "method")),
        )
    elif base == "topk":
        resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))


# ---------------------------------------------------------------------------
# the rules of the topk
#
# The topk answers a row per group and needs a flat index; both backends run
# their own entry points, so the rules live in one place here.


def check_topk_input(ndim_idx: int) -> None:
    """Refuse a group index of more than one dimension: topk answers a matrix
    with a row per group, leaving no place for such an index.
    """
    if ndim_idx > 1:
        raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)


def resolve_topk_count(k: Any) -> int:
    """``k`` must be a whole, non-negative count of values, asked for itself so
    all backends say the same thing before anything is computed.
    """
    if isinstance(k, bool):
        raise TypeError(TOPK_K_NOT_WHOLE.format(k=k))
    try:
        whole = operator.index(k)
    except TypeError:
        raise TypeError(TOPK_K_NOT_WHOLE.format(k=k)) from None
    if whole < 0:
        raise ValueError(TOPK_K_NEGATIVE.format(k=k))
    return whole


def check_topk_shape(ret: Any, size: int, k: int) -> None:
    """The shape the answer of the topk has: a row per group, k columns."""
    if ret.shape != (size, k):
        raise ValueError(f"the topk of {size} groups with k={k} has the shape {ret.shape}")
