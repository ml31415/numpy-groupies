"""The input checks of the package, in one place: shared messages and checks.

Checks needing numpy live in ``numpy_groupies``, those compiled live where
they are compiled - both use these messages.  This module must not import
numpy: the pure python implementation loads before numpy is known to exist.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from numpy_groupies.functions import FUNCTIONS, complex_real_result, takes_strings

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AScalar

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
FILL_NOT_CONVERTIBLE = "fill_value must be convertible into {dtype}"
MOMENTS_NOT_FOR_COMPLEX = "the skewness and the kurtosis are not defined for complex values"
FILL_NOT_INTEGER = "fill_value must be convertible into an integer"
# the fill of a position and of a count: an integer, as the position of a row
# and the number of rows are one
FILL_NOT_POSITION = "{func} answers the position of a row - fill_value must be an integer, not {fill!r}"
FILL_NOT_COUNT = "{func} answers a count of rows - fill_value must be an integer, not {fill!r}"
# a date and a duration are values of a kind of their own: no number, flag,
# position or count is one, and the one kind is no value of the other
FILL_NOT_A_VALUE_OF_THESE = (
    "{fill} is a {fill_kind}, the values are {value_word}s ({dtype}) - a {fill_kind} is no {value_word}"
)
# a size that is no number of groups; only topk's flat rule refuses it otherwise
OUTPUT_SIZE_NOT_SCALAR = "output size must be scalar or None"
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

# bounds of exact reductions: integers beyond these magnitudes round silently
# in float64 (2**53 itself is still exact, hence the inclusive limit)
EXACT_FLOAT64_INTEGER_LIMIT = 2**53
# largest magnitude int64 deviations represent exactly (variance centers on
# each group's first value)
INT64_DEVIATION_LIMIT = 2**63 - 1
INT64_MIN = -(2**63)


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


def check_topk_k(k: Any) -> int:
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
