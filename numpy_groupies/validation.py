"""The input checks of the package, in one place: shared messages and checks.

Checks needing numpy live in ``numpy_groupies``, those compiled live where
they are compiled - both use these messages.  This module must not import
numpy: the pure python implementation loads before numpy is known to exist.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, SupportsIndex, SupportsInt, cast

from numpy_groupies.functions import (
    FUNCTIONS,
    QUANTILE_METHODS,
    complex_real_result,
    func_argument_default,
    func_argument_names,
    function_spec,
    hands_out_values,
    has_count_result,
    has_flag_result,
    has_float_result_of_integers,
    has_position_result,
    has_values_result,
    takes_strings,
)
from numpy_groupies.machine import MEMORY_LIMIT_BYTES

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
# the messages of the refusals - one spelling for every path of the package

# the labels of a call
NON_INTEGER_GROUP_IDX = "group_idx must be of integer type"
# a result array larger than the memory of the machine (``check_result_fits_memory``), asked for by a
# label, a size or the groups of a callable of the caller alike
RESULT_BEYOND_MEMORY = (
    "the requested result would not fit the memory of this machine. Use npg.to_labels(group_idx) to compact "
    "sparse labels."
)
# flat labels, or a row of labels per output dimension
GROUP_IDX_TOO_MANY_DIMS = "group_idx must be 1-D, or 2-D with one row of labels per output dimension"
GROUP_IDX_WITHOUT_ROWS = "group_idx of two dimensions needs one row of labels per output dimension, it has none"
NEGATIVE_INDICES = "negative indices not supported - skip_negative_idx=True skips their rows"
TOO_LARGE = "one or more indices are too large"
TOO_LARGE_FOR_SIZE = f"{TOO_LARGE} for size {{size}}"
# the same sentence for the compiled code, which can only concatenate and call ``str()``
TOO_LARGE_SIZE_PREFIX = f"{TOO_LARGE} for size "
# a row of labels of two dimensions beyond its dimension of the size
TOO_LARGE_FOR_DIMENSION = f"{TOO_LARGE} for size {{size}} of dimension {{dim}}"

# the values of a call
LENGTH_MISMATCH = "group_idx and a must be of the same length"
LENGTH_MISMATCH_OR_SCALAR = f"{LENGTH_MISMATCH}, or a can be scalar"

# kind letters, named here so that no numpy import is needed
TEMPORAL_KINDS = "Mm"
# kinds a dtype states itself (an object column does not)
KNOWN_KINDS = "biufcMm"
KIND_WORDS = {
    "M": "date",
    "m": "duration",
    # the word of the values: the fill of a sum of flags is a number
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
# TypeError: a type the result does not hold; OutOfRangeError: out of its range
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
# a float among integers or flags is taken where it is whole
FILL_NOT_WHOLE = "fill_value {fill!r} is no whole number, which a result of {dtype} does not hold"
FILL_NOT_CONVERTIBLE = "fill_value must be convertible into {dtype}"
MOMENTS_NOT_FOR_COMPLEX = "the skewness and the kurtosis are not defined for complex values"
# the fill of a position or a count: TypeError for no number, LossyConversionError for no whole one
FILL_NOT_POSITION = "{func} answers the position of a row - fill_value must be an integer, not {fill!r}"
FILL_NOT_COUNT = "{func} answers a count of rows - fill_value must be an integer, not {fill!r}"
# a date or a duration as the fill of a position or a count
FILL_TEMPORAL_NOT_POSITION_OR_COUNT = (
    "aggregate {func!r} answers the {result} of every group, not a temporal value - "
    "fill_value {fill!r} is a {what}, which names no {result}"
)
# a date or a duration among values of another kind, or among results of a callable of the caller
FILL_NOT_A_VALUE_OF_THESE = (
    "{fill} is a {fill_kind}, {subject} are {value_word}s ({dtype}) - a {fill_kind} is no {value_word}"
)
# the subjects of the fill messages: the fill of a named function is read in the values, the one of a
# callable of the caller in its results
VALUES_SUBJECT = "the values"
CALLABLE_RESULTS_SUBJECT = "the results of the callable"
# the fill of dates or durations: one of their kind, a whole tick of their unit, or a nan
FILL_NOT_A_TEMPORAL_VALUE = (
    "fill_value {fill!r} is {fill_word}, which names no {value_word} of {dtype} - "
    "the fill of {value_word}s is a {value_word}, an integer tick of their unit or a nan"
)
# the results of a callable of the caller of dates or durations: of one kind and one unit
CALLABLE_RESULT_NOT_OF_TEMPORAL_DTYPE = (
    "the callable {func} answers {value_word}s of {dtype}, and a result of {value_word}s holds {value_word}s of "
    "{dtype} alone, not {value!r}"
)
# what numpy refuses of dates or durations, the nan form too
TEMPORAL_FUNCTION_REFUSED = (
    "aggregate {func!r} is not supported for {dtype} input - numpy refuses {base} of {kind} values as well"
)
# a compiled kernel that takes no dates or durations, and why
KERNEL_TEMPORAL_NOT_TAKEN = "the {func} kernel takes no {dtype} values"
KERNEL_TEMPORAL_REFUSED = (
    f"{KERNEL_TEMPORAL_NOT_TAKEN} - numpy refuses {{base}} of datetime64 values as well, and so does aggregate()"
)
KERNEL_TEMPORAL_ON_TICKS = f"{KERNEL_TEMPORAL_NOT_TAKEN} - aggregate() aggregates temporal input on its int64 ticks"
# a longdouble wider than float64, dates and durations of a unit with a count (M8[2s])
KERNEL_NO_NUMBA_TYPE = (
    "the kernels take no {dtype} values - numba has no type of them: aggregate() hands them to the numpy implementation"
)
# the compiled kernels convert no date between years or months and a shorter unit
FILL_CALENDAR_UNIT_NOT_COMPILED = (
    "fill_value {fill!r} is a date of {fill_dtype}, the values are dates of {dtype} - compiled code "
    "reads no date between years or months and a shorter unit: hand over the fill in the unit of the values"
)
FILL_UNIT_RATIO_NOT_COMPILED = (
    "fill_value {fill!r} is of {fill_dtype}, the values are of {dtype} - compiled code reads no tick of the one "
    "unit as ticks of the other where their ratio is beyond int64: hand over the fill in the unit of the values"
)
# a fill in another unit is read in the unit of the values (or of the results) where that is exact
FILL_UNIT_NOT_HELD = (
    "fill_value {fill!r} is no whole number of the ticks of {dtype}, the unit of {subject} - "
    "read in it, the fill would be cut"
)
# a requested dtype of another kind than the result
DTYPE_NOT_POSITION = "{func} answers the position of a row - dtype must be an integer dtype, not {dtype}"
DTYPE_NOT_COUNT = "{func} answers a count of rows - dtype must be an integer dtype, not {dtype}"
DTYPE_NOT_FLAG = "{func} answers a flag - dtype must be bool, not {dtype}"
DTYPE_BOOL_NOT_HELD = "function {func} requires a more complex datatype than bool"
# a complex result takes no real dtype
DTYPE_COMPLEX_NOT_HELD = (
    "function {func} cannot aggregate complex values into the non-complex dtype {dtype} - pass a complex dtype to "
    "keep the imaginary part"
)
# a float or complex result takes no integer dtype
DTYPE_FLOAT_RESULT_NOT_INTEGER = (
    "{func} of {values} values answers a {result} - dtype {dtype} is an integer dtype, which holds no fraction, "
    "no nan and no infinity: cast the values before the call or the answer after it"
)
# a result the requested narrower integer dtype does not hold is refused, not wrapped
RESULT_OUT_OF_RANGE = (
    "the answer {value} is out of the range of {dtype}, {low} to {high} - ask for a wider dtype or for none"
)
DTYPE_TEMPORAL_NOT_TAKEN = (
    "{func} of {values} values answers no {kind_word} - dtype {dtype} is the dtype of a function "
    "that answers a value of temporal values of its kind"
)
# a result of dates or durations keeps their dtype
DTYPE_TEMPORAL_KEPT = (
    "an answer of {values} values keeps their dtype - {func} takes no dtype {dtype}: "
    "cast the answer for their ticks or another unit"
)
DTYPE_STRING_NOT_TAKEN = (
    "{func} of {values} values answers no string - dtype {dtype} is the dtype of a function that hands out strings"
)
# sort and topk take no dtype, like numpy's sort and partition
DTYPE_NOT_TAKEN = (
    "{func} answers in the dtype of the values and takes no dtype, not {dtype} - cast or view the answer instead"
)
# only 'array' and callables answer objects
DTYPE_OBJECT_NOT_TAKEN = (
    "{func} answers no objects - dtype {dtype} is the dtype of func='array' and of a callable of the caller's own"
)
# a dtype of a non-native byte order asked for: no result is computed in it
DTYPE_NOT_NATIVE_ORDER = (
    "dtype {dtype} is of a non-native byte order, in which no result is computed - ask for {native} and cast the "
    "result: result.astype('{dtype}')"
)
# the arguments of the quantile and the percentile
QUANTILE_OUT_OF_RANGE = "Quantiles must be in the range [0, 1]"
PERCENTILE_OUT_OF_RANGE = "Percentiles must be in the range [0, 100]"
QUANTILE_METHOD_UNKNOWN = "unknown interpolation method '{method}' - use one of {known}"
# the fraction of ``interpolate_ticks``, compiled too
INTERPOLATION_FRACTION_OUT_OF_RANGE = "the fraction of the way between two neighbours must be in the range [0, 1]"
OUTPUT_SIZE_NOT_SCALAR = "output size must be scalar or None"
# a size counts groups, as a shape of numpy does: a float is no count, also a whole one
SIZE_NOT_INTEGER = "size must be an integer, or a sequence of integers for labels of two dimensions, not {size!r}"
# an answer per item in a size of another number of cells than items, more or fewer
ONE_PER_ITEM_NO_PLACE = (
    "'{func}' gives one value per input item, so the size needs as many cells as there are values: {n_values} "
    "values for the {n_cells} cells of size {size}"
)
TOPK_NEEDS_FLAT_GROUP_IDX = "the topk needs a flat group index, because its answer is a matrix with a row per group"
TOPK_K_NOT_WHOLE = "k must be a whole number of values, got {k!r}"
TOPK_K_NEGATIVE = "k must not be negative, got {k}"
FILL_NONE_NOT_HELD = (
    "fill_value=None fills an object result, which is what func='array' returns and no other function does "
    "(the default of a function is asked for with DEFAULT_FILL_VALUE)"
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

# the names of the functions, and what an implementation has of them
NO_NAN_VERSION = "{func} does not have a nan-version"
FUNCTION_NOT_AVAILABLE = "No such function available"
FUNCTION_TAKES_NO_ARGUMENT = "{func} takes no argument {argument!r}"
FUNCTIONS_TAKE_NO_ARGUMENT = "{funcs} take no argument {argument!r}"
CALLABLE_TAKES_NO_ARGUMENT = (
    "the callable {func} takes no argument {argument!r}: it is called with the values of a group alone"
)
FUNC_NOT_A_FUNCTION = "func {func} is neither a valid function string nor a callable object"
MODULE_NO_ATTRIBUTE = "module {module!r} has no attribute {name!r}"

# the pure python implementation: flat labels and values, no axis
PUREPY_NO_AXIS = "the pure python implementation takes no axis - use the numpy or the numba implementation"
PUREPY_NO_NDIM_IDX = (
    "the pure python implementation takes flat labels only, no labels of two dimensions - use the numpy or the "
    "numba implementation"
)
PUREPY_NO_NDIM_INDEXED = (
    "the pure python implementation takes one integer label per row, not a label that is a sequence itself - use "
    "the numpy or the numba implementation for labels of two dimensions"
)
PUREPY_NO_SIZE_SEQUENCE = (
    "the pure python implementation takes one integer as the size, no sequence of sizes - use the numpy or the "
    "numba implementation"
)
PUREPY_SIZE_NOT_ARRAY = "the pure python implementation takes no array as the size, not {size!r} - pass an int"
PUREPY_INVALID_LABEL = "invalid value found in group_idx: {value}"
# a python int no float holds, in a column of values computed in floats
PUREPY_INTEGER_BEYOND_FLOATS = (
    "the value {value} is an integer beyond the range of a float, and values with a float or a complex number among "
    "them are computed in floats - keep such integers out of them"
)
PUREPY_DTYPE_NOT_PYTHON_NUMBER = (
    "the pure python implementation answers python numbers: dtype takes int, float, bool or complex, not {dtype!r}"
)

# the array of the caller an answer is written or gathered into
OUT_ONLY_NUMBA = "out= is only supported by the numba implementation"
OUT_ONLY_NAMED = "out= is only supported for named functions"
OUT_SHAPE_OR_DTYPE = "out must have shape {shape} and dtype {dtype}, got shape {out_shape} and dtype {out_dtype}"
UNPACK_OUT_SHAPE = "out with shape {out_shape} does not match the expected shape {shape}"
UNPACK_OUT_DTYPE = "out dtype {out_dtype} does not match the result dtype {dtype}"
# an index of the gather that names no row of the result
UNPACK_INDEX_OUT_OF_RANGE = "one or more indices are out of range for a result of {n_groups} groups"
UAGGREGATE_SKIPS_NO_ROW = (
    "uaggregate answers every item by its group and takes no skip_negative_idx=True - "
    "an item of a skipped negative label has no group"
)
STEPS_NOT_1D = "n is supposed to be 1d array."
MULTI_ARANGE_NEGATIVE_COUNT = "multi_arange takes no negative count, got {count}."

# the labeling of values, and of several label vectors combined
VALUES_NOT_1D = "the values must be a 1d array."
TO_LABELS_VALUES_NOT_1D = f"to_labels: {VALUES_NOT_1D}"
TO_LABELS_REFUSED = "to_labels: {error}"
TO_LABELS_NOT_COMPILED = "to_labels: no labeling of {dtype!r} values in jitted code."
TO_LABELS_DTYPE_NOT_INTEGER = "to_labels: the dtype of the labels must be a numpy integer type, got {dtype}."
LABELS_DTYPE_NOT_INTEGER = "the labels must be of an integer dtype, got {dtype!r}."
LABELS_DO_NOT_FIT = "the labels of {rows} values do not fit into {dtype}."
# the same sentence for the compiled code, which can only concatenate
LABELS_DO_NOT_FIT_PREFIX = "the labels of the values do not fit into "
LABEL_OF_MISSING_NOT_UNSIGNED = (
    "the label -1 of a value in no group does not fit into {dtype}: ask for a signed dtype, or for missing=()."
)
LABEL_NEGATIVE_WITHOUT_VALUE = "the label {label} is in no group and has no value: missing=() labels every value."
TO_LABELS_MISSING_NOT_COMPILED = "to_labels: jitted code takes missing= as its default, () or None, got {missing}."
TO_LABELS_RETURN_UNIQUES_NOT_CONSTANT = (
    "to_labels: jitted code takes return_uniques= as a constant True or False, got {return_uniques}."
)
LABELS_NOT_INTEGER = (
    "{function} takes integer labels, got {dtype!r}: npg.to_labels(values) are the labels of values of any dtype."
)
STRATA_NOT_1D = "the strata must be a 1d array."
MASK_WITHOUT_GROUP_0 = "the mask must have a group 0."
LABEL_VECTORS_NONE = "at least one label vector is needed."
LABEL_VECTORS_NOT_1D = "the label vectors must be 1d arrays."
LABEL_VECTORS_LENGTHS = "the label vectors must have the same lengths."
COMBINED_LABELS_TOO_MANY = "the combined labels do not fit into an int64."
DATETIMES_NOT_1D = "the datetimes must be a 1d array."
DATETIMES_NOT_DATETIME = "the datetimes must be of a datetime dtype, got {dtype!r}."
FREQUENCY_UNKNOWN = "unknown frequency {freq!r}, known are: {known}."

# the labeling functions that run out, each with the line of numpy that does its job
RELABEL_MASKED_DEPRECATED = (
    "{name} is deprecated and will be removed in 1.0 at the latest: np.where(keep_group[group_idx], group_idx, -1) "
    "marks the rows of the dropped groups for aggregate(..., skip_negative_idx=True), or "
    "aggregate(group_idx, a)[keep_group] drops the groups after the aggregation."
)
RELABEL_GROUPS_UNIQUE_DEPRECATED = (
    "relabel_groups_unique is deprecated and will be removed in 1.0 at the latest: use relabel_dense(group_idx)."
)
LABEL_CONTIGUOUS_DEPRECATED = (
    "{name} is deprecated and will be removed in 1.0 at the latest: use np.cumsum(np.r_[False, x[1:] != x[:-1]])."
)
STEP_COUNT_DEPRECATED = (
    "step_count is deprecated and will be removed in 1.0 at the latest: use 1 + np.count_nonzero(np.diff(group_idx))."
)
STEP_INDICES_DEPRECATED = (
    "step_indices is deprecated and will be removed in 1.0 at the latest: use np.flatnonzero(np.diff(group_idx)) + 1."
)
MULTI_ARANGE_DEPRECATED = (
    "multi_arange is deprecated and will be removed in 1.0 at the latest: "
    "use np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)."
)

# the reference: the group loop of the tests, for the functions it knows
REFERENCE_FUNCTION_UNKNOWN = "aggregate_ref does not know {func!r}"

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

# strings are counted, ordered and handed out, never computed with
STRING_KINDS = "U"
BYTES_KINDS = "S"
STRINGS_NOT_TAKEN = "{func} is not defined for strings - they are counted, ordered and handed out, by: {known}"
BYTES_NOT_TAKEN = "byte strings are not taken as values - decode them into strings (numpy's str dtype)"
OBJECT_COLUMN_NOT_STRINGS = (
    "an object column of values is taken as a column of strings only, and this one holds a value of type "
    "{type_name} - cast numbers into a numeric dtype and replace a missing value by a string before the call"
)
STRING_DTYPE_NEEDED = "the dtype of a result of strings is one of strings, not {dtype}"
STRING_DTYPE_TOO_NARROW = "the dtype {dtype} is narrower than the strings of the values ({width} characters)"
FILL_IS_STRING_OF_ARRAY = "the fill value is the element of an array of strings - hand it over as str(value)"
FILL_NOT_A_STRING = "the fill value of a result of strings is a string, not {fill!r}"
CALLABLE_RESULT_NOT_A_STRING = (
    "the callable {func} answers strings, and a result of strings holds strings alone, not {value!r}"
)
FILL_STRING_TOO_LONG = "the fill value {fill!r} is longer than the strings of the result ({width} characters)"

# the kinds of labels and of numeric values
INTEGER_KINDS = "iu"
NUMERIC_KINDS = "iufcb"

# the functions whose result holds a None
NONE_RESULT_FUNCTIONS = frozenset({"array"})
# the functions that answer in the dtype of the values and take no dtype
VALUES_DTYPE_FUNCTIONS = frozenset({"sort", "topk"})
# the functions whose fill is no single value of a group
OWN_FILL_SHAPE_FUNCTIONS = VALUES_DTYPE_FUNCTIONS | NONE_RESULT_FUNCTIONS

# integers beyond 2**53 round in float64 (2**53 itself is exact)
EXACT_FLOAT64_INTEGER_LIMIT = 2**53
# the largest deviation from a group's first value an int64 holds (the variance)
INT64_DEVIATION_LIMIT = 2**63 - 1
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


class DefaultFillMarker:
    """The type of the marker that asks for the default fill value of a
    function, resolved against the dtype of the answer (``fills.resolve_fill_value``)."""

    def __repr__(self) -> str:
        return "DEFAULT_FILL_VALUE"


DEFAULT_FILL_VALUE = DefaultFillMarker()


# ---------------------------------------------------------------------------
# the predicates that go with the messages
#
# every predicate answers its question for numpy dtypes, numpy scalar types, dtype names and python types


def _dtype_kind(dtype: Any) -> str | None:
    """The kind of a numpy dtype, or of what ``np.dtype`` reads as one (``np.float32``, ``"f4"``, ``object``);
    None for ``None``, for what numpy does not read, and without numpy.

    A python class other than the plain numbers, ``str`` and ``bytes`` is an object, as numpy reads it -
    a subclass of ``str`` or ``float`` as well.
    """
    kind = getattr(dtype, "kind", None)
    if kind is not None or dtype is None:
        return kind
    try:
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        # (the predicates read names and python types by themselves)
        return None
    try:
        return str(np.dtype(dtype).kind)
    except (TypeError, ValueError):
        return None


def count_groups(group_idx: npt.NDArray[np.integer] | Sequence[int], itemsize: int | None = None) -> int:
    """The number of groups the labels name: one past the largest label, 0 where all are negative or there
    is none (an array of no element, of shape ``(2, 0)`` as well).

    A python int, also for labels of uint64 beyond int64.  With the bytes of a group of the result,
    ``itemsize`` (its itemsize, ``k`` of them for a topk), a result array that does not fit the machine's
    memory limit is refused (``check_result_fits_memory``): ``count_groups(np.array([0, 2**50]), 8)`` asks
    for 9 PB.
    """
    # (no label counts as the largest label -1: no group)
    if isinstance(group_idx, Sequence):
        largest = int(max(group_idx)) if len(group_idx) else -1
    else:
        largest = int(group_idx.max()) if group_idx.size else -1
    n_groups = max(largest + 1, 0)
    if itemsize is not None:
        check_result_fits_memory(n_groups, itemsize)
    return n_groups


def is_index_out_of_range(index: int, n_groups: int) -> bool:
    """Whether ``index`` names no row of a result of ``n_groups`` rows: it is beyond ``n_groups - 1`` or below
    ``-n_groups``.  Compiled code takes the overload of ``npg_numba.gather``."""
    # a negative index within -n_groups counts from the end, as numpy indexes; what it means as a label is
    # decided with the -1 rule of the labels (#555)
    return not -n_groups <= index < n_groups


def check_indices_in_range(group_idx: npt.NDArray[np.integer] | Sequence[int], n_groups: int) -> None:
    """Refuse indices of which one names no row of a result of ``n_groups`` rows (``is_index_out_of_range``),
    with a ``ValueError``, as ``aggregate`` refuses a label beyond its size.  ``[0, 5]`` and ``[0, -3]`` are
    refused for a result of 2 rows, ``[0, -2]`` is taken.
    """
    if isinstance(group_idx, Sequence):
        if not len(group_idx):
            return
        smallest, largest = int(min(group_idx)), int(max(group_idx))
    else:
        if not group_idx.size:
            return
        smallest, largest = int(group_idx.min()), int(group_idx.max())
    if is_index_out_of_range(smallest, n_groups) or is_index_out_of_range(largest, n_groups):
        raise ValueError(UNPACK_INDEX_OUT_OF_RANGE.format(n_groups=n_groups))


def check_size_fits_memory(group_idx: npt.NDArray[np.integer] | Sequence[int], size: int, itemsize: int) -> None:
    """Refuse a result array of ``size`` groups of ``itemsize`` bytes that does not fit the machine's memory
    limit (``check_result_fits_memory``).

    A label beyond the size is the complaint of such a call, as in every implementation: the labels are
    scanned for it only on the way to the refusal.
    """
    if is_result_beyond_memory(size, itemsize) and count_groups(group_idx) > size:
        raise ValueError(TOO_LARGE_FOR_SIZE.format(size=size))
    check_result_fits_memory(size, itemsize)


def check_size_is_integer(size: object) -> None:
    """Refuse a size that is no integer, or a sequence of sizes with a dimension that is none, with a
    ``TypeError`` before anything is computed, as numpy refuses them for a shape: a float, also a whole one
    (``3.0``, ``(3.0, 2)``, ``np.float64(3)``, a 0-d array of floats), and a flag (``True``).  A python int, a
    numpy integer and an array of them are taken; ``None`` asks for no size.
    """
    if size is None:
        return
    is_sequence = hasattr(size, "__len__") and getattr(size, "ndim", 1) != 0
    for dim in cast("Iterable[SupportsIndex]", size) if is_sequence else (cast("SupportsIndex", size),):
        if isinstance(dim, bool):
            raise TypeError(SIZE_NOT_INTEGER.format(size=size))
        try:
            operator.index(dim)
        except TypeError:
            raise TypeError(SIZE_NOT_INTEGER.format(size=size)) from None


def check_labels_fit_dimensions(group_idx: Iterable[npt.NDArray[np.integer]], size: Sequence[SupportsInt]) -> None:
    """Refuse labels of two dimensions with a row that names a group beyond its dimension of the size, in
    the words of labels of one dimension beyond their size, with the dimension named.  A row of no label
    names no group.  The labels ``[[0, 5], [0, 1]]`` are refused for the size ``(3, 2)``: dimension 0
    holds 3 groups.
    """
    for dim, (row, length) in enumerate(zip(group_idx, size)):
        n_groups = count_groups(row)
        if n_groups and n_groups > int(length):
            raise ValueError(TOO_LARGE_FOR_DIMENSION.format(size=length, dim=dim))


# the bytes a result array may take: the memory of the machine (the smaller of the physical memory and the
# limit of its cgroup), or the bytes an int64 counts where the system names neither; read once, with the
# machine (``machine.MEMORY_LIMIT_BYTES``)
RESULT_BYTES_LIMIT = MEMORY_LIMIT_BYTES if MEMORY_LIMIT_BYTES is not None else INT64_MAX


def count_groups_fitting_memory(itemsize: int) -> int:
    """The most groups of ``itemsize`` bytes a result array may have and still fit the machine's memory
    limit (``RESULT_BYTES_LIMIT``); compiled code compares a label with it before it counts in int64."""
    return RESULT_BYTES_LIMIT // max(itemsize, 1)


def is_result_beyond_memory(n_groups: int, itemsize: int) -> bool:
    """Whether a result array of ``n_groups`` groups of ``itemsize`` bytes does not fit the machine's memory
    limit."""
    return n_groups > count_groups_fitting_memory(itemsize)


def check_result_fits_memory(n_groups: int, itemsize: int) -> None:
    """Refuse a result array of ``n_groups`` groups of ``itemsize`` bytes (``k`` values of a row of a topk)
    that does not fit the machine's memory limit (``RESULT_BYTES_LIMIT``), with an ``OutOfRangeError``
    before anything is allocated: the allocation would fail in other words, or swap."""
    if is_result_beyond_memory(n_groups, itemsize):
        raise OutOfRangeError(RESULT_BEYOND_MEMORY)


def is_integer_dtype(dtype: Any) -> bool:
    """Whether the dtype is an integer dtype (a bool is not: labels index groups)."""
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in INTEGER_KINDS
    if isinstance(dtype, str):
        return dtype.startswith(("int", "uint"))
    return isinstance(dtype, type) and issubclass(dtype, int) and not issubclass(dtype, bool)


def count_dimensions(values: Any) -> int:
    """The ndim of an array, or the nesting depth of a sequence (the pure python path has no arrays)."""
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


def check_callable_results_are_strings(func: Any, results: Iterable[Any]) -> None:
    """Refuse the results of a callable of the caller that answers a string for one group and no string for
    another: numpy would make strings of the others."""
    for value in results:
        if not isinstance(value, str):
            raise TypeError(CALLABLE_RESULT_NOT_A_STRING.format(func=getattr(func, "__name__", func), value=value))


def check_callable_results_are_temporal(func: Any, results: Iterable[Any]) -> None:
    """Refuse the results of a callable of the caller that answers a date or a duration for one group and for
    another no value of its kind and unit: a number, a duration among dates, a date of another unit (numpy
    would make objects, ticks or dates of them, or read them all in the finer unit). Results without a date or
    a duration are not asked.
    """
    dtype = next((value.dtype for value in results if temporal_kind(value) is not None), None)
    if dtype is None:
        return
    for value in results:
        if getattr(value, "dtype", None) != dtype:
            raise TypeError(
                CALLABLE_RESULT_NOT_OF_TEMPORAL_DTYPE.format(
                    func=getattr(func, "__name__", func), value_word=KIND_WORDS[dtype.kind], dtype=dtype, value=value
                )
            )


def check_string_function(func: Any) -> None:
    """Refuse a function that computes with its values for a column of strings; a callable is not asked."""
    if isinstance(func, str) and not takes_strings(func):
        known = ", ".join(name for name, spec in FUNCTIONS.items() if spec.strings)
        raise TypeError(STRINGS_NOT_TAKEN.format(func=func, known=known))


def is_numeric_dtype(dtype: Any) -> bool:
    """Whether the values are numbers (strings and temporal values have rules of their own)."""
    kind = _dtype_kind(dtype)
    if kind is not None:
        return kind in NUMERIC_KINDS
    if isinstance(dtype, str):
        return dtype.startswith(("int", "uint", "float", "complex", "bool"))
    return isinstance(dtype, type) and issubclass(dtype, (int, float, complex))


def is_inexact_dtype(dtype: Any) -> bool:
    """True for everything that can hold nan - by kind where numpy reads the dtype, else names by
    prefix and python types by subclass."""
    kind = _dtype_kind(dtype)
    if kind is not None:  # a numpy dtype
        return kind in "fc"
    if isinstance(dtype, str):
        return dtype.startswith(("float", "complex"))
    return isinstance(dtype, type) and issubclass(dtype, (float, complex))


def is_object_dtype(dtype: Any) -> bool:
    """Whether the dtype is the object dtype of numpy - by kind where numpy reads the dtype, else its names
    (``"O"``, ``"object"``) and the python classes numpy reads as objects (``_dtype_kind``)."""
    kind = _dtype_kind(dtype)
    if kind is not None:  # a numpy dtype
        return kind == "O"
    if isinstance(dtype, str):
        return dtype.lstrip("<>=|").startswith(("O", "object"))
    return isinstance(dtype, type) and dtype not in (bool, int, float, complex, str, bytes)


def holds_nan(dtype: Any) -> bool:
    """Whether a dtype can hold a nan: the inexact ones and object."""
    return is_object_dtype(dtype) or is_inexact_dtype(dtype)


def is_complex_dtype(dtype: Any) -> bool:
    """True for complex numpy dtypes, the complex builtin and complex dtype strings."""
    kind = _dtype_kind(dtype)
    if kind is not None:  # a numpy dtype
        return kind == "c"
    if isinstance(dtype, str):
        return dtype.startswith("complex")
    return isinstance(dtype, type) and issubclass(dtype, complex)


# the functions a single value as ``a`` answers: they need no more than the number of rows
SCALAR_INPUT_FUNCS = ("sum", "prod", "len")
SCALAR_INPUT_REFUSED = "scalar inputs are supported only for 'sum', 'prod' and 'len'"


def check_scalar_input(func: Any) -> None:
    """Refuse a single value as the input of a function that needs the values."""
    if func not in SCALAR_INPUT_FUNCS:
        raise ValueError(SCALAR_INPUT_REFUSED)


def is_scalar_input(a: Any) -> bool:
    """Whether the aggregated data is a single value instead of a sequence (numpy scalars included)."""
    return getattr(a, "ndim", None) == 0 or isinstance(a, (int, float, complex))


TEMPORAL_VALUES_NOT_SUPPORTED = "pure python implementation doesn't accept datetime64 and timedelta64 values."


def temporal_kind(value: Any) -> str | None:
    """The temporal kind (``M`` or ``m``) of a value's dtype, or None."""
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    if isinstance(kind, str) and kind in TEMPORAL_KINDS:
        return kind
    return None


# the numpy kind of a python number type
PYTHON_KINDS = {bool: "b", int: "i", float: "f", complex: "c"}
# the kinds of a python scalar fill, asked in this order: a bool is an int too
_PYTHON_FILL_KINDS = (*PYTHON_KINDS.items(), (str, "U"), (bytes, "S"))


def resolve_dtype_kind(dtype: npt.DTypeLike) -> str:
    """The numpy kind of a dtype, a python type, or anything ``np.dtype`` reads."""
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
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    return str(np.dtype(dtype).kind)


def resolve_python_number_type(dtype: npt.DTypeLike | None) -> type | None:
    """The python number type a dtype of the pure python implementation names, or None without one; anything
    else, a numpy dtype and any spelling of one included, is a TypeError: that implementation answers python
    numbers, which have no width.

    Example: ``float`` is ``float``, ``np.float64`` and ``"f8"`` are refused.
    """
    if dtype is None:
        return None
    # (a numpy dtype compares equal to the python type of its kind: asked by identity)
    for python_type in PYTHON_KINDS:
        if dtype is python_type:
            return python_type
    raise TypeError(PUREPY_DTYPE_NOT_PYTHON_NUMBER.format(dtype=dtype))


def resolve_fill_kind(value: Any) -> str | None:
    """The numpy kind of a scalar fill value, or ``None`` for a sequence, an array, ``None`` or an object."""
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
    """The dtype as numpy names it (``<U3``, ``float64``); without numpy, by ``name_dtype``."""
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
    """The dtype as a complaint names it: a numpy dtype by its string, a type by its name."""
    if getattr(dtype, "kind", None) is not None:
        return str(dtype)
    return str(getattr(dtype, "__name__", dtype))


def object_column_refusal(value: object) -> TypeError:
    """The complaint about an object column of values holding ``value``, which is no string."""
    return TypeError(OBJECT_COLUMN_NOT_STRINGS.format(type_name=type(value).__name__))


def byte_order_refusal(dtype: np.dtype) -> ValueError:
    """The complaint about a dtype asked for of a non-native byte order (``'>f8'`` on a little-endian machine)."""
    return ValueError(DTYPE_NOT_NATIVE_ORDER.format(dtype=dtype, native=dtype.newbyteorder("=")))


# ---------------------------------------------------------------------------
# the checks of the fill value of a call, asked of the implementations and of the reference


def fill_unit_refusal(fill: Any, a_dtype: Any, subject: str = VALUES_SUBJECT) -> LossyConversionError:
    """The complaint about a date or a duration of another unit that is no whole number of ticks
    of the values' unit (``subject``: of the results of a callable); ``fill`` is the value, or its type in
    compiled code."""
    return LossyConversionError(FILL_UNIT_NOT_HELD.format(fill=fill, dtype=a_dtype, subject=subject))


def tick_range_refusal(fill: Any) -> OutOfRangeError:
    """The complaint about a fill whose tick in the unit of the values is beyond int64."""
    low, high = cast("tuple[int, int]", resolve_integer_range("int64"))
    return OutOfRangeError(FILL_OUT_OF_RANGE.format(fill=fill, dtype="int64", low=low, high=high))


def temporal_fill_refusal(fill_value: Any, a_dtype: Any) -> TypeError:
    """The complaint about a fill of dates or durations that names none (a fraction, a string, a sequence)."""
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


def fill_kind_refusal(
    fill: str, fill_kind: str, a_dtype: Any, a_kind: str | None = None, subject: str = VALUES_SUBJECT
) -> TypeError:
    """The complaint about a fill of one kind among values of another (``subject``: among the results of a
    callable).

    ``fill`` is the subject of the sentence; ``a_kind`` the kind of the values where the
    caller had to look it up (a python type has no dtype).
    """
    fill_word = KIND_WORDS[fill_kind]
    kind = a_kind if a_kind is not None else getattr(a_dtype, "kind", None)
    value_word = KIND_WORDS.get(kind if isinstance(kind, str) else "?", "value")
    return TypeError(
        FILL_NOT_A_VALUE_OF_THESE.format(
            fill=fill,
            fill_kind=fill_word,
            subject=subject,
            value_word=value_word,
            dtype=getattr(a_dtype, "name", None) or getattr(a_dtype, "__name__", None) or "no dtype",
        )
    )


def check_fill_kind(fill_value: AFillValue, a_dtype: Any, subject: str = VALUES_SUBJECT) -> None:
    """Refuse a date or a duration as the fill of values that hold neither.

    Asked of the dtype of the values, not of the answer: numpy would cast it into ticks. A callable of the
    caller decides the kind of its results: asked of their dtype, ``subject`` names them.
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
    raise fill_kind_refusal(f"fill_value {fill_value!r}", fill_kind, a_dtype, kind, subject)


def check_filling_with_none(key: str) -> None:
    """Refuse ``None`` as fill except for ``func='array'``; ``key`` is the name in the fill value table."""
    if key not in NONE_RESULT_FUNCTIONS:
        raise TypeError(FILL_NONE_NOT_HELD)


def check_fill_is_one_value(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike) -> None:
    """Refuse a fill that is no single value of a numeric or flag result: a sequence,
    or a date or a duration for a flag.  ``sort``, ``topk``, ``array`` and callables are not asked.

    Example: ``fill_value=[1, 2]`` for ``sum`` is a ``TypeError``.
    """
    if function_spec(func_name) is None or func_name in OWN_FILL_SHAPE_FUNCTIONS:
        return
    is_flag = has_flag_result(func_name)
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
    """The message refusing a non-integer fill of a position or a count; ``None`` for other functions."""
    if has_position_result(func_name):
        return FILL_NOT_POSITION
    if has_count_result(func_name):
        return FILL_NOT_COUNT
    return None


def resolve_fill_number(fill_value: AFillValue, result_kind: str) -> AFillValue:
    """The fill as the number an answer of ``result_kind`` takes it for: a complex with a
    zero imaginary part among reals is real, a whole float among integers or flags an int.
    Every other fill as it is.

    Example: ``3+0j`` among floats is ``3.0``; ``3.0`` among integers is ``3``; ``3.5`` stays.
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
    """The fill of a position or a count as the integer it is; every other fill as it is.
    Example: ``5.0`` fills an absent group of an argmax with 5."""
    if position_or_count_refusal(func_name) is None:
        return fill_value
    return resolve_fill_number(fill_value, "i")


def check_position_or_count_fill(func_name: object, fill_value: AFillValue, is_kernel: bool = False) -> None:
    """Refuse a fill that is no whole number for a position or a count.

    ``5.0`` is 5; ``1.5`` and nan are a ``LossyConversionError``, inf an ``OutOfRangeError``;
    a sequence, a string, a complex with an imaginary part a ``TypeError``.  A date or a duration
    is a ``TypeError`` whatever the values, in the words of the temporal operation of ``aggregate``,
    or of the other fills on a bare kernel (``is_kernel``).
    """
    if fill_value is None or isinstance(fill_value, DefaultFillMarker):
        return
    refusal = position_or_count_refusal(func_name)
    if refusal is None:
        return
    fill_kind = temporal_kind(fill_value)
    if fill_kind is not None and not is_kernel:
        result = "position" if has_position_result(func_name) else "count"
        raise TypeError(
            FILL_TEMPORAL_NOT_POSITION_OR_COUNT.format(
                func=func_name, result=result, fill=fill_value, what=KIND_WORDS[fill_kind]
            )
        )
    # (an array has a length, even of no dimension: no scalar)
    number = resolve_fill_number(fill_value, "i")
    if resolve_fill_kind(number) in ("b", "i", "u") and not hasattr(number, "__len__"):
        return
    if resolve_fill_kind(number) == "f":
        if is_infinite(number):
            raise OutOfRangeError(refusal.format(func=func_name, fill=fill_value))
        raise LossyConversionError(refusal.format(func=func_name, fill=fill_value))
    raise TypeError(refusal.format(func=func_name, fill=fill_value))


def is_infinite(number: AFillValue) -> bool:
    """Whether a float is an infinity, beyond the range of every integer dtype."""
    return abs(float(cast("float", number))) == float("inf")


# the fill kinds a result kind holds (each inside its range)
HELD_FILL_KINDS = {"b": "biu", "i": "biu", "u": "biu", "f": "biuf", "c": "biufc"}


def resolve_integer_range(dtype: npt.DTypeLike) -> tuple[int, int] | None:
    """The smallest and the largest value of an integer dtype; ``None`` without numpy."""
    if resolve_dtype_kind(dtype) == "b":
        return 0, 1
    try:
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return None
    info = np.iinfo(np.dtype(dtype))
    return int(info.min), int(info.max)


def resolve_float_range(dtype: npt.DTypeLike) -> tuple[np.floating, np.floating] | None:
    """The smallest and the largest finite value of a float dtype (of each part of a complex one);
    ``None`` without numpy."""
    try:
        import numpy as np  # noqa: PLC0415 - numpy is optional to this module
    except ImportError:
        return None
    info = np.finfo(np.dtype(dtype))
    return info.min, info.max


def is_beyond_float_range(fill_value: AFillValue, dtype: npt.DTypeLike) -> bool:
    """Whether a finite number becomes an infinity cast to a float dtype (either part of a complex).

    A nan, an infinity and a number that merely rounds are held.
    Example: in float32, ``1e300`` is beyond the range, ``3.4028235e+38`` rounds to its largest.
    """
    fill_kind = resolve_fill_kind(fill_value)
    if fill_kind is None or fill_kind not in "biufc":
        return False
    try:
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
    """The fill as the number a result of ``dtype`` holds, refused where it holds none.

    A number is decided by its value: ``3.0`` among integers is ``3``, ``3+0j`` among floats ``3.0``.
    ``TypeError``: a fill of another type (a complex number for integers or floats, a string).
    ``OutOfRangeError``: out of range, a float beyond the dtype's largest, an infinity among integers or
    flags; ``LossyConversionError``: a non-whole float among integers or flags when ``requested``.
    Without ``requested`` the dtype was widened for the fill (``dtypes.widen_for_fill``), so only
    another kind or a number beyond float64 is refused.
    Sequences, dates and durations have rules of their own.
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
# the checks of the exact integer mean and variance: refused where float64 or int64 would round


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
    """Refuse integer moments float64 cannot compute exactly."""
    if count * bound > EXACT_FLOAT64_INTEGER_LIMIT:
        raise OverflowError(mean_overflow_message(count, bound))


def check_integer_variance_span_overflow(low: int, high: int) -> None:
    """Refuse integer variances whose exact centering would overflow int64."""
    if high - low > INT64_DEVIATION_LIMIT:
        raise OverflowError(variance_span_overflow_message(str(low), high))


# ---------------------------------------------------------------------------
# the checks of the requested dtype of a call: one rule - the dtype asked for holds the kind of the result, which
# the function and the values decide (``check_requested_dtype``), or the results of a callable of the caller once it
# has run (``check_requested_dtype_of_callable_results``)


def resolve_result_kind(func: object, values_kind: str) -> str:
    """The kind of the result of the named function ``func`` of numbers or flags of ``values_kind``: a float of
    integers and flags where the function answers one, a float of the squared magnitudes of complex numbers, an
    integer of flags where the function computes with them, else the kind of the values.

    Example: the mean of ``i`` is ``f``, the sum of ``b`` is ``i``, the var of ``c`` is ``f``, the max of ``c``
    is ``c``.
    """
    if values_kind == "c":
        return "f" if func in complex_real_result else "c"
    if values_kind == "f" or has_float_result_of_integers(func):
        return "f"
    if values_kind == "b" and not has_values_result(func):
        return "i"
    return values_kind


def check_requested_dtype_of_result_kinds(
    func: object, dtype: npt.DTypeLike, result_kinds: set[str], values_dtype: npt.DTypeLike
) -> None:
    """Refuse a dtype of numbers or flags asked for of results that are numbers or flags of ``result_kinds``, as
    ``first`` of values of their kind refuses it: ``bool`` holds flags alone, an integer dtype no float or complex
    number, a real dtype no complex number.  A dtype of numbers takes flags, as of ``first`` of flags, and
    integers; it is wider or narrower than the results as the caller likes (an integer dtype holds every result:
    ``check_integers_fit_dtype``).  The rule of a named function (``check_requested_dtype``), of a callable of the caller once it has run, and of the kind the numba
    implementation infers for one before the loop.

    Example: ``len(x)`` in ``bool``, ``x.mean()`` in ``int8`` and ``x[-1]`` of complex numbers in ``float`` are
    refused; ``x.all()`` in ``int``, ``len(x)`` in ``float32`` and ``x.mean()`` in ``float32`` are taken.
    """
    kind = resolve_dtype_kind(dtype)
    func_name = getattr(func, "__name__", func)
    if kind == "b" and result_kinds != {"b"}:
        raise TypeError(DTYPE_BOOL_NOT_HELD.format(func=func_name))
    if kind in INTEGER_KINDS and result_kinds & {"f", "c"}:
        result = "complex number" if "c" in result_kinds else "float"
        raise TypeError(
            DTYPE_FLOAT_RESULT_NOT_INTEGER.format(
                func=func_name, values=name_dtype(values_dtype), result=result, dtype=name_dtype(dtype)
            )
        )
    if kind == "f" and "c" in result_kinds:
        raise TypeError(DTYPE_COMPLEX_NOT_HELD.format(func=func_name, dtype=dtype))


def _check_dtype_of_another_kind(
    func_name: object, dtype: npt.DTypeLike, values_dtype: npt.DTypeLike, result_kind: str | None
) -> None:
    """Refuse a dtype of strings or of dates or durations asked for of results of another kind, ``result_kind``
    (``None``: numbers or flags)."""
    kind = resolve_dtype_kind(dtype)
    if kind in STRING_KINDS + BYTES_KINDS and (result_kind is None or result_kind not in STRING_KINDS):
        raise TypeError(
            DTYPE_STRING_NOT_TAKEN.format(func=func_name, dtype=name_dtype(dtype), values=name_dtype(values_dtype))
        )
    if kind in TEMPORAL_KINDS and kind != result_kind:
        raise TypeError(
            DTYPE_TEMPORAL_NOT_TAKEN.format(
                kind_word=KIND_WORDS[kind], func=func_name, dtype=name_dtype(dtype), values=name_dtype(values_dtype)
            )
        )


def _check_temporal_dtype_kept(func_name: object, dtype: npt.DTypeLike, temporal_dtype: npt.DTypeLike) -> None:
    """Refuse a dtype asked for of results of dates or durations of ``temporal_dtype`` that is not theirs."""
    # (a numpy dtype compares equal to any spelling of itself)
    if temporal_dtype != dtype:
        raise TypeError(
            DTYPE_TEMPORAL_KEPT.format(values=name_dtype(temporal_dtype), func=func_name, dtype=name_numpy_dtype(dtype))
        )


def check_complex_dtype(
    a_dtype: npt.DTypeLike, dtype: npt.DTypeLike | None, func_str: str | Callable[..., AScalar]
) -> None:
    """Refuse a non-complex ``dtype`` for complex input where the answer is complex.

    Asked right after ``check_requested_dtype``, before the fill is checked against the dtype asked for; the
    squared magnitudes of ``var``, ``std`` and ``sumofsquares`` are real.
    """
    if dtype is None or not is_complex_dtype(a_dtype) or func_str in complex_real_result:
        return
    if not is_complex_dtype(dtype):
        raise TypeError(DTYPE_COMPLEX_NOT_HELD.format(func=func_str, dtype=dtype))


def check_requested_dtype(func: object, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None = None) -> None:
    """Refuse a ``dtype`` of another kind than the answer, before anything is computed.

    - position, count: an integer dtype; flag: ``bool``; ``sort``, ``topk``: no dtype
    - ``bool``: a flag, or values of flags handed out (``has_values_result``: ``first``, ``max``, ``cummin``, ...)
    - strings handed out: a string dtype at least as wide as the values
    - dates and durations: the dtype of the values (``check_temporal_dtype``)
    - temporal values: only a function answering temporal values takes their kind
    - a float answer (``resolve_result_kind``: ``has_float_result_of_integers``, or any function of float/complex
      values) takes no integer dtype: the mean of ``[1, 2]`` in int64 is refused, its sum is not; a real dtype of
      complex values is refused right after (``check_complex_dtype``)

    ``values_dtype`` is None where the values have no dtype yet (a sequence or a number numpy reads as objects):
    only the rules of the function are asked.  A callable and the collecting function are not
    asked.
    """
    spec = function_spec(func)
    if dtype is None or spec is None or spec.result is object:
        return
    kind = resolve_dtype_kind(dtype)
    words = {"func": func, "dtype": name_dtype(dtype)}
    if func in VALUES_DTYPE_FUNCTIONS:
        raise TypeError(DTYPE_NOT_TAKEN.format(**words))
    if kind == "O":
        raise TypeError(DTYPE_OBJECT_NOT_TAKEN.format(**words))
    if has_position_result(func) or has_count_result(func):
        if kind not in INTEGER_KINDS:
            raise TypeError((DTYPE_NOT_POSITION if has_position_result(func) else DTYPE_NOT_COUNT).format(**words))
        return
    if has_flag_result(func):
        if kind != "b":
            raise TypeError(DTYPE_NOT_FLAG.format(**words))
        return
    values_kind = None if values_dtype is None else resolve_dtype_kind(values_dtype)
    # (flags handed out are flags, and dates and durations handed out keep their dtype; other values of no dtype
    # yet are asked again once it is known)
    if kind == "b" and (
        not has_values_result(func) or (values_kind is not None and values_kind not in "b" + TEMPORAL_KINDS)
    ):
        raise TypeError(DTYPE_BOOL_NOT_HELD.format(**words))
    if values_dtype is None or values_kind is None or values_kind == "O":
        # (an object column says nothing of what it holds)
        return
    if kind in INTEGER_KINDS and values_kind in NUMERIC_KINDS:
        check_requested_dtype_of_result_kinds(func, dtype, {resolve_result_kind(func, values_kind)}, values_dtype)
    if values_kind in STRING_KINDS and hands_out_values(func):
        # (python strings have no width)
        check_requested_string_dtype(dtype, None if isinstance(values_dtype, type) else string_width(values_dtype))
    _check_dtype_of_another_kind(func, dtype, values_dtype, values_kind)
    if values_kind in TEMPORAL_KINDS:
        _check_temporal_dtype_kept(func, dtype, values_dtype)


def check_requested_string_dtype(dtype: npt.DTypeLike, width: int | None) -> None:
    """Refuse a dtype asked for of a result of strings that is no dtype of strings, or one narrower than the
    ``width`` of the longest of them: a string is never cut.  ``None`` is the width of strings that have none.
    """
    if resolve_dtype_kind(dtype) not in STRING_KINDS:
        raise TypeError(STRING_DTYPE_NEEDED.format(dtype=name_numpy_dtype(dtype)))
    if width is not None and string_width(dtype) < width:
        raise TypeError(STRING_DTYPE_TOO_NARROW.format(dtype=name_numpy_dtype(dtype), width=width))


def check_requested_dtype_of_callable_results(
    func: Any, dtype: npt.DTypeLike, results: Sequence[Any], values_dtype: npt.DTypeLike
) -> None:
    """Refuse a ``dtype`` asked for of a callable of the caller that is not of the kind of its results, once it has
    run, as ``first`` of values of their kind refuses it: strings take a dtype of strings as wide as the longest of
    them, numbers and flags no dtype of strings, dates or durations and a dtype of numbers as
    ``check_requested_dtype_of_result_kinds`` says, dates and durations their own dtype alone, of no other kind or
    unit.  A conversion is the caller's, before the call or after it.  The results are of one kind as without a
    dtype (``check_callable_results_are_strings``, ``check_callable_results_are_temporal``).  ``object`` is the
    callable's own dtype and takes any result; results of no such kind (arrays, ``None``) are not asked.

    Example: ``str(len(x))`` in ``int``, ``len(x)`` in ``"U5"`` or ``bool``, ``x.mean()`` in ``int`` and ``x[-1]``
    of ``M8[D]`` dates in ``float`` or ``"M8[s]"`` are refused; ``len(x)`` in ``float`` and ``x[-1]`` of strings in
    ``"U5"`` or ``object`` are taken.
    """
    if resolve_dtype_kind(dtype) == "O":
        return
    if any(isinstance(result, str) for result in results):
        check_callable_results_are_strings(func, results)
        check_requested_string_dtype(dtype, max(len(result) for result in results))
        return
    check_callable_results_are_temporal(func, results)
    func_name = getattr(func, "__name__", func)
    temporal_dtype = next((result.dtype for result in results if temporal_kind(result) is not None), None)
    if temporal_dtype is not None:
        _check_dtype_of_another_kind(func_name, dtype, values_dtype, temporal_dtype.kind)
        # dates or durations in a dtype of numbers, flags, another kind or another unit
        _check_temporal_dtype_kept(func_name, dtype, temporal_dtype)
        return
    result_kinds = {resolve_fill_kind(result) for result in results}
    if not result_kinds or not result_kinds <= set(NUMERIC_KINDS):
        return
    _check_dtype_of_another_kind(func_name, dtype, values_dtype, None)
    check_requested_dtype_of_result_kinds(func, dtype, cast("set[str]", result_kinds), values_dtype)


def check_requested_byte_order(dtype: npt.DTypeLike | None) -> None:
    """Refuse a dtype asked for of a non-native byte order (``'>f8'`` on a little-endian machine) with a
    ``ValueError``, before anything is computed: every result is computed in the native byte order, and numba
    compiles no other one.  The native order in any spelling (``'=f8'``, ``'<f8'`` there) and a dtype of no byte
    order (``'|b1'``) are taken; ``None`` and a dtype numpy does not read are left to the other checks.
    """
    if dtype is None or (isinstance(dtype, type) and dtype in PYTHON_KINDS):
        # (a python number type has no byte order, and the pure python implementation may have no numpy)
        return
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    try:
        requested = np.dtype(dtype)
    except (TypeError, ValueError):
        return
    if not requested.isnative:
        raise byte_order_refusal(requested)


def check_temporal_dtype(func: object, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None) -> None:
    """Refuse a ``dtype`` other than the dtype of the values for an answer of dates or durations: the rule of
    them ``check_requested_dtype`` asks, on its own.

    Example: ``mean`` of ``datetime64[D]`` takes ``'M8[D]'``, not ``float64`` or ``'M8[s]'``.
    """
    values_kind = _dtype_kind(values_dtype)
    if dtype is None or values_dtype is None or values_kind is None or values_kind not in TEMPORAL_KINDS:
        return
    spec = function_spec(func)
    # (a position, a count, a flag and the collection answer a type of their own)
    if spec is None or isinstance(spec.result, type):
        return
    _check_temporal_dtype_kept(func, dtype, values_dtype)


def result_range_refusal(value: SupportsInt, dtype: npt.DTypeLike) -> OutOfRangeError:
    """The complaint about an integer answer the requested integer dtype does not hold."""
    low, high = cast("tuple[int, int]", resolve_integer_range(dtype))
    return OutOfRangeError(
        RESULT_OUT_OF_RANGE.format(value=int(value), dtype=name_numpy_dtype(dtype), low=low, high=high)
    )


def check_integers_fit_dtype(values: Iterable[SupportsInt], dtype: npt.DTypeLike) -> None:
    """Refuse the first answer, in the order given, that the integer dtype does not hold;
    never wraps.  Does nothing without numpy.

    Example: sums ``[300, 2, -200]`` in int8 are refused for 300.
    """
    bounds = resolve_integer_range(dtype)
    if bounds is None:
        return
    low, high = bounds
    for value in values:
        if not low <= int(value) <= high:
            raise result_range_refusal(value, dtype)


# ---------------------------------------------------------------------------
# the arguments a function has of its own, checked before the input in every implementation


def check_quantile_arguments(func: str, q: Any, method: Any) -> None:
    """Refuse a quantile outside [0, 1], a percentile outside [0, 100], or an unknown method."""
    is_percentile = func.removeprefix("nan") == "percentile"
    if not 0.0 <= q <= (100.0 if is_percentile else 1.0):
        raise ValueError(PERCENTILE_OUT_OF_RANGE if is_percentile else QUANTILE_OUT_OF_RANGE)
    if method not in QUANTILE_METHODS:
        raise ValueError(QUANTILE_METHOD_UNKNOWN.format(method=method, known=sorted(QUANTILE_METHODS)))


def resolve_function_arguments(func: object, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The keywords of a call with the ``k`` of the topk resolved to its count (``resolve_topk_count``, its
    default as well), once checked: a keyword that is no argument of the function is refused, and an own
    argument it does not take - the quantile and its method, the ``k`` of the topk.  A callable of the caller
    takes no keyword at all, it is called with the values of a group alone.  Every other keyword as it is.

    Example: ``sum`` refuses ``fill_valeu=-1``, ``var`` takes ``ddof=1`` and a callable refuses it; the topk
    with ``k=np.int64(2)`` has ``k=2``.
    """
    if not isinstance(func, str):
        if kwargs:
            raise TypeError(
                CALLABLE_TAKES_NO_ARGUMENT.format(func=getattr(func, "__name__", func), argument=next(iter(kwargs)))
            )
        return kwargs
    if kwargs:
        own = func_argument_names(func)
        if not own.issuperset(kwargs):
            argument = next(argument for argument in kwargs if argument not in own)
            raise TypeError(FUNCTION_TAKES_NO_ARGUMENT.format(func=func, argument=argument))
    base = func.removeprefix("nan")
    if base in ("quantile", "percentile"):
        check_quantile_arguments(
            base,
            kwargs.get("q", func_argument_default(base, "q")),
            kwargs.get("method", func_argument_default(base, "method")),
        )
    elif base == "topk":
        return {**kwargs, "k": resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))}
    return kwargs


def check_function_arguments(func: object, kwargs: dict[str, Any]) -> None:
    """Refuse a keyword that is no argument of the function, and an own argument it does not take
    (``resolve_function_arguments``)."""
    resolve_function_arguments(func, kwargs)


# ---------------------------------------------------------------------------
# the rules of the topk


def check_topk_input(ndim_idx: int) -> None:
    """Refuse labels of more than one dimension: the topk answers a matrix with a row per group."""
    if ndim_idx > 1:
        raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)


def check_group_idx_rows(idx_shape: Sequence[int]) -> None:
    """Refuse labels of two dimensions with no row: they name no dimension of the result.  The labels of
    shape ``(0, 3)`` are refused, ``(2, 0)`` and ``(0,)`` are taken."""
    if len(idx_shape) == 2 and idx_shape[0] == 0:
        raise ValueError(GROUP_IDX_WITHOUT_ROWS)


def resolve_topk_count(k: Any) -> int:
    """``k`` as a whole, non-negative count; refused otherwise."""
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
    """Refuse a topk result whose shape is not ``(size, k)``: a row per group, k columns."""
    if ret.shape != (size, k):
        raise ValueError(f"the topk of {size} groups with k={k} has the shape {ret.shape}")
