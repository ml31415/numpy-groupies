"""The entry point of the pure python implementation: ``aggregate``."""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, cast

from numpy_groupies.entry import resolve_call_arguments, resolve_operation
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_result_fill_value,
    nan_of,
    resolve_fill_value,
)
from numpy_groupies.functions import (
    aggregate_common_doc,
    forced_real_float_types,
    func_argument_default,
    hands_out_values,
    has_count_result,
    has_flag_result,
    has_float_result_of_integers,
    has_one_result_per_item,
    has_position_result,
)
from numpy_groupies.npg_purepy.compose import apply_to_groups
from numpy_groupies.npg_purepy.dispatching import dispatch
from numpy_groupies.npg_purepy.helpers import round_to_complex
from numpy_groupies.npg_purepy.ops import (
    _ONE_PER_ITEM,
    ARITHMETIC_WARNINGS,
    _array,
    _sort,
    _std,
    _topk,
    _var,
)
from numpy_groupies.python_arithmetic import round_to_float
from numpy_groupies.registry import (
    FuncName,
    call_on_no_values,
    resolve_numpy_function,
)
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    MOMENTS_NOT_FOR_COMPLEX,
    NEGATIVE_INDICES,
    NON_INTEGER_GROUP_IDX,
    NUMERIC_KINDS,
    OUT_ONLY_NUMBA,
    OUTPUT_SIZE_NOT_SCALAR,
    PUREPY_INTEGER_BEYOND_FLOATS,
    PUREPY_INVALID_LABEL,
    PUREPY_NO_AXIS,
    PUREPY_NO_NDIM_IDX,
    PUREPY_NO_NDIM_INDEXED,
    PUREPY_NO_SIZE_SEQUENCE,
    PUREPY_SIZE_NOT_ARRAY,
    PYTHON_KINDS,
    TEMPORAL_KINDS,
    TEMPORAL_VALUES_NOT_SUPPORTED,
    TOO_LARGE_FOR_SIZE,
    TOPK_NEEDS_FLAT_GROUP_IDX,
    UNPACK_FILL_MISSING,
    VALUES_NOT_ONE_DIMENSIONAL,
    LossyConversionError,
    OutOfRangeError,
    check_callable_results_are_strings,
    check_complex_dtype,
    check_fill_kind,
    check_filling_with_none,
    check_group_idx_rows,
    check_indices_in_range,
    check_integer_variance_span_overflow,
    check_requested_dtype,
    check_requested_dtype_of_callable_results,
    check_result_fits_memory,
    check_scalar_input,
    check_size_is_integer,
    check_string_function,
    count_dimensions,
    count_groups,
    is_integer_dtype,
    is_scalar_input,
    object_column_refusal,
    resolve_fill_kind,
    resolve_fill_number,
    resolve_python_number_type,
    resolve_result_fill_number,
    temporal_kind,
)

try:
    import numpy as np

    from numpy_groupies.dtypes import resolve_output_dtype, widen_for_fill
    from numpy_groupies.inputs import resolve_value_column

    HAS_NUMPY = True
except ImportError:  # numpy is optional to this implementation
    HAS_NUMPY = False

if TYPE_CHECKING:
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder


# the python type of every numeric kind: a number of numpy is read as the python number of its kind
_PYTHON_TYPE_OF_KIND: dict[str, type] = {kind: python_type for python_type, kind in PYTHON_KINDS.items()} | {"u": int}
# the kinds of answers among which a string makes numpy read them all as strings (None, a date or an object
# makes it read objects)
_KINDS_NUMPY_READS_AS_STRINGS = frozenset(_PYTHON_TYPE_OF_KIND) | {"U", "S"}
# the python numbers, each holding the values of the ones before it
_WIDENING_ORDER: tuple[type, ...] = (bool, int, float, complex)
# the functions that compute a number of flags rather than hand one out (and their nan forms): an integer
_INTEGER_OF_FLAGS = frozenset({"sum", "prod", "cumsum", "cumprod", "sumofsquares"})
RESULT_NOT_HELD_BY_INTEGER = (
    "the answer {value!r} of a group is no number an integer dtype holds - ask for a float dtype"
)
# the bytes of a group of the answer: the list holds a reference to a python number per group
_LIST_ITEM_BYTES = 8
# the python values numpy reads into a dtype of their own kind; a value of another type (a ``Decimal``, a
# ``Fraction``, ``None``) makes numpy read a sequence as an object column
_VALUE_TYPES_OF_A_KIND = (bool, int, float, complex, str, bytes)
# the values of a sequence that need no reading into python numbers
_PYTHON_VALUE_TYPES = frozenset(_VALUE_TYPES_OF_A_KIND)


def unpack(
    group_idx: npt.NDArray[np.integer] | Sequence[Any],
    ret: AResult | list[Any],
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
) -> list[Any]:
    """The result of the group of every value, and ``fill_value`` for a negative index, a row in no group.

    As ``npg_numpy.gather.unpack`` takes it: without ``fill_value`` a row in no group holds the nan of floats and
    complex numbers, and among integers, flags and strings a negative index is refused (a
    ``ValueError``); a fill the results do not hold widens them, ``0.5`` among integers makes them floats.
    An index beyond the results is refused (``check_indices_in_range``), one that is no integer with a
    ``TypeError``.  Example: ``unpack([1, -1, 0], [5, 7], fill_value=0.5)`` is ``[7.0, 0.5, 5.0]``.
    """
    # (an array of numpy is a sequence as well)
    results = cast("Sequence[Any]", ret)
    values_type = _infer_values_type(results)
    fill_type, fill = _resolve_unpack_fill(results, values_type, fill_value)
    indices = list(group_idx)
    for ix in indices:
        if isinstance(ix, bool) or not isinstance(ix, numbers.Integral):
            raise TypeError(NON_INTEGER_GROUP_IDX)
    check_indices_in_range(indices, len(results))
    gathered = [results[ix] if ix >= 0 else fill for ix in indices]
    if fill is DEFAULT_FILL_VALUE and any(ix < 0 for ix in indices):
        # (the dtype of an array of numpy, as the other implementations name it)
        dtype = getattr(ret, "dtype", None)
        raise ValueError(UNPACK_FILL_MISSING.format(dtype=values_type.__name__ if dtype is None else dtype))
    if fill_value is DEFAULT_FILL_VALUE:
        return gathered
    return _cast_into_python_type(fill_type, gathered)


def _resolve_unpack_fill(ret: Sequence[Any], values_type: type, fill_value: AFillValue) -> tuple[type, Any]:
    """The python type of a gather from the results ``ret`` of ``values_type`` and the fill of its rows in no group;
    ``DEFAULT_FILL_VALUE`` for the fill where none is given and the type has no missing value. A fill of the caller
    is read as the fill of ``first`` (``_check_fill_of_derived_result``, by numpy's rules where numpy is there)."""
    if any(isinstance(value, list) for value in ret):
        # the lists of ``array`` and ``topk``, which hold any fill, a nan by default
        return list, nan_of(float) if fill_value is DEFAULT_FILL_VALUE else fill_value
    if fill_value is DEFAULT_FILL_VALUE:
        return values_type, nan_of(values_type) if values_type in (float, complex) else DEFAULT_FILL_VALUE
    if fill_value is None:
        check_filling_with_none("first")
    if values_type is str:
        if not isinstance(fill_value, str):
            raise ValueError(FILL_NOT_A_STRING.format(fill=fill_value))
        return str, fill_value
    # (against the dtype of an array of numpy, as the other implementations name it)
    check_fill_kind(fill_value, getattr(ret, "dtype", values_type))
    fill_type = _widen_type_for_fill(values_type, fill_value)
    resolve_result_fill_number(fill_value, fill_type, requested=False)
    _check_fill_of_derived_result("first", ret, fill_value, len(ret))
    return fill_type, resolve_fill_number(fill_value, PYTHON_KINDS[fill_type])


def _infer_python_type(a: Sequence[Any]) -> type:
    # an array says its kind itself, also without a value, and an empty list is read as numpy reads it, as
    # floats; complex64 is no subclass of complex: numpy scalars are read by their dtype
    array_kind = getattr(getattr(a, "dtype", None), "kind", None)
    if array_kind in ("U", "c", "f"):
        return {"U": str, "c": complex, "f": float}[array_kind]
    if array_kind is None and len(a) == 0:
        return float
    dtype: type = int
    for v in a:
        if isinstance(v, str):
            return str
        kind = getattr(getattr(v, "dtype", None), "kind", None)
        if isinstance(v, complex) or kind == "c":
            return complex
        if isinstance(v, float) or kind == "f":
            dtype = float
    return dtype


def _infer_values_type(a: Sequence[Any]) -> type:
    """The python type numpy reads the values as: flags where every value is one (an array of flags, also
    empty), else ``_infer_python_type``. Example: ``[True, False]`` are flags, ``[True, 2]`` integers."""
    python_type = _infer_python_type(a)
    if python_type is not int:
        return python_type
    array_kind = getattr(getattr(a, "dtype", None), "kind", None)
    is_flags = array_kind == "b" if array_kind is not None else all(_is_flag(value) for value in a)
    return bool if is_flags else int


def _resolve_result_type(funcname: str | Callable[..., AScalar], values_type: type) -> type:
    """The python type of the answer where no dtype is asked for: the kind numpy derives from the function and
    the values (``dtypes.resolve_output_dtype``), without its width; strings for strings. A callable of the
    caller answers the type of its answers (``_resolve_callable_result``); before they are known, its absent
    groups take the fill of floats (of complex numbers for complex values).
    Example: the mean of integers is a float, the sum of flags an integer, the variance of complex values a float.
    """
    if not isinstance(funcname, str):
        return values_type if values_type in (float, complex, str) else float
    if has_flag_result(funcname):
        return bool
    if has_position_result(funcname) or has_count_result(funcname):
        return int
    if values_type is complex and funcname in forced_real_float_types:
        return float
    if values_type in (bool, int) and has_float_result_of_integers(funcname):
        return float
    if values_type is bool and funcname.removeprefix("nan") in _INTEGER_OF_FLAGS:
        return int
    return values_type


def _widen_type_for_fill(result_type: type, fill_value: AFillValue) -> type:
    """The python type of an answer of ``result_type`` whose absent groups hold ``fill_value``: ``result_type``
    where it holds the fill, else the type of the fill, as ``dtypes.widen_for_fill`` widens a dtype, without
    its width. A type of no number and a fill of no number leave it as it is.
    Example: integers with the fill ``2.5`` are floats, with ``2**70`` integers; flags with the fill ``1`` flags.
    """
    fill_type = _PYTHON_TYPE_OF_KIND.get(resolve_fill_kind(fill_value) or "")
    if result_type not in _WIDENING_ORDER or fill_type is None:
        return result_type
    if result_type is bool and fill_value in (0, 1):
        return bool
    return max(result_type, fill_type, key=_WIDENING_ORDER.index)


def _find_values_dtype(a: Sequence[Any]) -> Any:
    """The dtype of the sequence, or of its first value that has one; None without either."""
    dtype = getattr(a, "dtype", None)
    if dtype is not None:
        return dtype
    for value in a:
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            return dtype
    return None


def _check_integer_precision(a: Sequence[Any]) -> None:
    """Refuse integer values whose var or std would leave the exact float64 range, as every implementation does."""
    if _infer_python_type(a) is not int or len(a) == 0:
        return
    values = [int(val) for val in a]
    check_integer_variance_span_overflow(min(values), max(values))


def _is_flat(values: Sequence[Any]) -> bool:
    """Whether ``values`` is a flat sequence (no mapping, set, generator or nested rows)."""
    if getattr(values, "ndim", 0) > 1:
        return False
    if isinstance(values, (dict, set, frozenset)):
        return False
    try:
        length = len(values)
    except TypeError:
        return False
    if length == 0:
        return True
    first = values[0]
    return not isinstance(first, (list, tuple)) and getattr(first, "ndim", 0) == 0


def _check_values_of_a_kind(vals: Sequence[Any]) -> None:
    """Refuse a sequence numpy reads as an object column of no strings, as numpy and the reference refuse it,
    also without numpy: a value of no type numpy reads into a kind of its own refuses it, by the first value
    that is no string (``validation.object_column_refusal``). An array has been read by its dtype. A python
    int beyond int64, which numpy reads as an object too, is taken: python computes integers exactly.
    Example: ``[Decimal("1.5"), 1]`` and ``["pear", None]`` are refused, ``[1.5, np.int8(1), 2**70]`` is not.
    """
    if hasattr(vals, "dtype"):
        return
    if all(isinstance(value, _VALUE_TYPES_OF_A_KIND) or hasattr(value, "dtype") for value in vals):
        return
    raise object_column_refusal(next(value for value in vals if not isinstance(value, str)))


def _resolve_numpy_dtype(vals: Sequence[Any]) -> Any:
    """The dtype numpy makes of the values, of a sequence or a python number; their python type without numpy."""
    if not HAS_NUMPY:
        return type(vals) if is_scalar_input(vals) else _infer_python_type(vals)
    return np.asarray(vals).dtype


def _resolve_sequence_dtype(funcname: str | Callable[..., AScalar], vals: Sequence[Any]) -> Any:
    """The dtype the entry of the call asks a sequence or a python number for (``entry.resolve_call_arguments``):
    the one numpy reads of it (``_resolve_numpy_dtype``), as of its array.  ``None`` for a sequence or a number
    numpy reads as objects or not at all, and the values of a callable of the caller, which the entry does not
    ask.
    """
    if not isinstance(funcname, str):
        return None
    try:
        numpy_dtype = _resolve_numpy_dtype(vals)
    except (TypeError, ValueError):
        return None
    return None if getattr(numpy_dtype, "kind", None) == "O" else numpy_dtype


def _as_integer(value: Any) -> int:
    """``int(value)``, cut towards zero; a nan is a LossyConversionError, an infinity an OutOfRangeError."""
    try:
        return int(value)
    except (ValueError, OverflowError):
        if value != value:
            raise LossyConversionError(RESULT_NOT_HELD_BY_INTEGER.format(value=value)) from None
        if value in (math.inf, -math.inf):
            raise OutOfRangeError(RESULT_NOT_HELD_BY_INTEGER.format(value=value)) from None
        raise


def _as_python_value(value: Any) -> Any:
    """A numpy number as the python number of its kind (``np.float32(1.5)`` is ``1.5``), the numbers of a
    list (of ``array``, ``topk``) alike; any other value as it is."""
    if isinstance(value, list):
        return [_as_python_value(item) for item in value]
    if getattr(value, "ndim", None) == 0 and value.dtype.kind in NUMERIC_KINDS:
        return value.item()
    return value


def _check_integers_held_by_floats(vals: Sequence[Any]) -> None:
    """Refuse a python int beyond the range of a float, which a column computed in floats does not hold, with an
    OutOfRangeError: ``[2**1100, 1.5]`` is refused, ``[2**70, 1.5]`` is not."""
    for value in vals:
        if type(value) is int:
            try:
                float(value)
            except OverflowError:
                raise OutOfRangeError(PUREPY_INTEGER_BEYOND_FLOATS.format(value=value)) from None


def _as_python_numbers(vals: Sequence[Any], values_type: type) -> Sequence[Any]:
    """The values as the python numbers of their kind, which the operations compute on: the numbers of an
    array and the numpy numbers of a sequence (``np.float16(0.1)`` is ``0.0999755859375``); a long double,
    wider than a python float, a string and any other value as it is. The real numbers of a sequence holding
    a complex number are read as complex numbers, so that a sequence gives what the same values give in every
    implementation: ``[2.0, 1j]`` is ``[2+0j, 1j]``. A python int beyond the floats among floats or complex
    numbers has no number of their kind: an OutOfRangeError."""
    dtype = getattr(vals, "dtype", None)
    if dtype is not None:
        return cast(Any, vals).tolist() if dtype.kind in NUMERIC_KINDS else vals
    value_types = set(map(type, vals))
    if not value_types <= _PYTHON_VALUE_TYPES:
        vals = [_as_python_value(value) for value in vals]
    if int in value_types and values_type in (float, complex):
        _check_integers_held_by_floats(vals)
    if values_type is complex:
        return [complex(value) if isinstance(value, (int, float)) else value for value in vals]
    return vals


# the conversion of a result into the python number type asked for: a python int beyond the floats is the
# infinity of its sign in a float or a complex number
_CONVERT_INTO_PYTHON_TYPE: dict[type, Callable[[Any], Any]] = {
    int: _as_integer,
    float: round_to_float,
    complex: round_to_complex,
}


def _cast_into_python_type(python_type: type | None, ret: list[Any]) -> list[Any]:
    """The answers of the groups as the python numbers of ``python_type``, the numbers in the rows of a
    ``topk`` alike; without one as the python values they are."""
    if python_type not in PYTHON_KINDS:
        return [_as_python_value(value) for value in ret]
    convert: Callable[[Any], Any] = _CONVERT_INTO_PYTHON_TYPE.get(python_type, python_type)
    return [[convert(item) for item in value] if isinstance(value, list) else convert(value) for value in ret]


def _resolve_callable_result(
    func: Callable[..., AScalar],
    ret: list[Any],
    groups_with_values: set[int],
    fill_value: AFillValue,
    values_type: type,
) -> tuple[list[Any], type | None]:
    """The answers of a callable of the caller with its absent groups filled, and the python type they are
    brought to: the kind of the answers together, as numpy gives them a dtype, widened for a fill of the caller
    as for a named function and refused where numpy refuses it (``_check_fill_of_callable_result``). The
    default fill is the one of that kind, as of a named function whose default is a nan: a nan among floats, 0
    among integers, False among flags. Where no group answers, the answer of the callable for an empty list
    tells the kind, as numpy asks it for no values; where the callable refuses an empty list (``x[0]``), float
    and complex values keep their kind and other values give floats, with a fill of the caller or without.
    Strings are the answers of every group or of none (``validation.check_callable_results_are_strings``),
    filled with the empty string or a string of the caller. Answers that are no numbers keep the fill they
    were answered with, and no type.
    Example: ``x[0]`` of the integers ``[1, 2, 3]`` in the groups ``[0, 0, 2]`` answers ``[1, 0, 3]``, with
    ``fill_value=np.nan`` the floats ``[1.0, nan, 3.0]``; of no integers with ``fill_value=1`` the floats
    ``[1.0, 1.0]``; of the strings ``["a", "bb", "ccc"]`` it answers ``["a", "", "ccc"]``.
    """
    results = [ret[group] for group in sorted(groups_with_values)]
    if not results:
        results = call_on_no_values(func, [])
    kinds = {resolve_fill_kind(value) for value in results}
    if "U" in kinds and kinds <= _KINDS_NUMPY_READS_AS_STRINGS:
        # a string among the answers, the others strings too or numbers numpy would make strings of
        check_callable_results_are_strings(func, results)
        if fill_value is not DEFAULT_FILL_VALUE:
            resolve_result_fill_number(fill_value, _resolve_numpy_dtype(results), requested=False)
        fill = "" if fill_value is DEFAULT_FILL_VALUE else fill_value
        return [value if group in groups_with_values else fill for group, value in enumerate(ret)], None
    if not kinds <= _PYTHON_TYPE_OF_KIND.keys():
        return ret, None
    if results:
        kind = max((_PYTHON_TYPE_OF_KIND[cast("str", one)] for one in kinds), key=_WIDENING_ORDER.index)
    else:
        kind = values_type if values_type in (float, complex) else float
    if fill_value is DEFAULT_FILL_VALUE:
        fill = kind(resolve_fill_value(func, DEFAULT_FILL_VALUE, kind))
    else:
        _check_fill_of_callable_result(func, results, kind, fill_value)
        fill = resolve_fill_number(fill_value, PYTHON_KINDS[kind])
    filled = [value if group in groups_with_values else fill for group, value in enumerate(ret)]
    return filled, _widen_type_for_fill(kind, fill)


def _check_fill_of_callable_result(
    func: Callable[..., AScalar], results: list[Any], kind: type, fill_value: AFillValue
) -> None:
    """Refuse a fill of the caller that the dtype numpy gives the answers of the callable cannot hold, widened
    for the fill as for a named function: a complex fill of real answers, a nan among flags; without answers
    the dtype of their python ``kind``; nothing without numpy.
    """
    if not HAS_NUMPY:
        return
    results_dtype = np.asarray(results).dtype if results else np.dtype(kind)
    check_result_fill_value(fill_value, widen_for_fill(func, results_dtype, fill_value), func=func, requested=False)


def _is_flag(value: Any) -> bool:
    """Whether the value is a flag of python or of numpy."""
    return isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b"


def _check_fill_of_derived_result(funcname: str, vals: Sequence[Any], fill_value: AFillValue, n: int) -> None:
    """Refuse a fill no dtype numpy derives for these values holds, where no dtype was asked for; nothing
    without numpy. ``n`` is the number of rows of the call, skipped ones included.
    """
    if not HAS_NUMPY:
        return
    values_dtype = np.asarray(vals).dtype
    if values_dtype.kind not in "biufc":
        return
    derived = resolve_output_dtype(None, funcname, values_dtype, n)
    check_result_fill_value(fill_value, widen_for_fill(funcname, derived, fill_value), func=funcname, requested=False)


def _resolve_size(idx: Sequence[Any], size: int | Sequence[int] | None, is_topk: bool) -> int:
    """The number of groups: ``size``, or counted from the labels; labels of two
    dimensions and a sequence of sizes are refused."""
    if size is None:
        try:
            return count_groups(idx)
        except (TypeError, ValueError):
            if is_topk:
                # the matrix of the topk is a rule of every implementation
                raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX) from None
            raise NotImplementedError(PUREPY_NO_NDIM_IDX)
    if isinstance(size, Sequence):
        if is_topk:
            if getattr(idx, "ndim", 1) <= 1 and not hasattr(idx[0], "__len__"):
                raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
            raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)
        # a sequence of sizes is a multidimensional result, which this
        # implementation does not do
        raise NotImplementedError(PUREPY_NO_SIZE_SEQUENCE)
    # a size is a number of groups - anything that counts is one
    return operator.index(size)


def _refuse_label_of_no_number(value: Any, is_topk: bool) -> NoReturn:
    """Refuse a label ``int()`` cannot read: a row of labels, or no label at all."""
    if is_topk:
        raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX) from None
    if isinstance(value, (list, tuple)):
        raise NotImplementedError(PUREPY_NO_NDIM_IDX)
    try:
        len(value)
    except TypeError:
        raise ValueError(PUREPY_INVALID_LABEL.format(value=value)) from None
    raise NotImplementedError(PUREPY_NO_NDIM_INDEXED)


def _check_labels(idx: Sequence[Any], size: int, skip_negative_idx: bool, is_topk: bool) -> None:
    """Refuse a label that names no group of ``size``: no integer, negative
    (unless skipped), or too large."""
    for value in idx:
        try:
            i = int(value)
        except (TypeError, ValueError):
            _refuse_label_of_no_number(value, is_topk)
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            # a whole float names no group, it is not rounded
            raise TypeError(NON_INTEGER_GROUP_IDX)
        if i < 0:
            if skip_negative_idx:
                continue
            raise ValueError(NEGATIVE_INDICES)
        if i >= size:
            raise ValueError(TOO_LARGE_FOR_SIZE.format(size=size))


def _check_form_of_input(idx: Sequence[Any], vals: Sequence[Any], size: int | Sequence[int] | None) -> None:
    """Refuse values that are no flat sequence of one kind, a size that is no integer and labels of more than
    two dimensions or of no integers, in the order of every implementation."""
    if not is_scalar_input(vals):
        if not _is_flat(vals):
            raise ValueError(VALUES_NOT_ONE_DIMENSIONAL)
        _check_values_of_a_kind(vals)
    # the size before the labels, as in every implementation; an array of numpy is none here, of any dimension
    if HAS_NUMPY and isinstance(size, np.ndarray):
        raise TypeError(PUREPY_SIZE_NOT_ARRAY.format(size=size))
    check_size_is_integer(size)
    # labels of more than two dimensions are refused in every implementation in the same words
    if count_dimensions(idx) > 2:
        raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
    # and labels of two dimensions with no row, before this implementation refuses labels of two dimensions
    check_group_idx_rows(getattr(idx, "shape", ()))
    labels_dtype = getattr(idx, "dtype", None)
    if labels_dtype is not None and not is_integer_dtype(labels_dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)


def _check_kinds_of_values_and_fill(
    funcname: str | Callable[..., AScalar],
    vals: Sequence[Any],
    values_dtype: Any,
    fill_value: AFillValue,
    is_array: bool,
) -> None:
    """Refuse dates and durations as the values, and a fill of another kind than the values where the entry of
    the call did not ask it."""
    # dates and durations: this implementation has no numpy to reach their ticks
    kind = getattr(values_dtype, "kind", None)
    if isinstance(kind, str) and kind in TEMPORAL_KINDS:
        raise NotImplementedError(TEMPORAL_VALUES_NOT_SUPPORTED)
    # no number is a date or a duration: asked here of a callable of the caller and of values of no dtype (a
    # python number, a sequence - of the python type of its values as well: a string is no date either)
    if is_array and isinstance(funcname, str):
        return
    if values_dtype is None and temporal_kind(fill_value) is not None:
        check_fill_kind(fill_value, _resolve_numpy_dtype(vals))
    check_fill_kind(fill_value, values_dtype if values_dtype is not None else _infer_python_type(vals))


def _check_values_for_function(
    funcname: str | Callable[..., AScalar], values_type: type, vals: Sequence[Any], fill_value: AFillValue
) -> None:
    """Refuse values a named function does not take: strings of a function of numbers (and a fill of no string
    for a function that hands out strings), bytes among integers, complex values of the moments."""
    if not isinstance(funcname, str):
        return
    if values_type is str:
        check_string_function(funcname)
        if hands_out_values(funcname) and fill_value is not DEFAULT_FILL_VALUE and fill_value is not None:
            resolve_result_fill_number(fill_value, _resolve_numpy_dtype(vals), requested=True)
    elif values_type is int and any(isinstance(value, bytes) for value in vals):
        raise TypeError(BYTES_NOT_TAKEN)
    elif values_type is complex and funcname.removeprefix("nan") in ("skew", "kurt"):
        # by the kind of the values, as the other implementations: also of no value and of a nan
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)


def _drop_skipped_rows(idx: Sequence[Any], vals: Sequence[Any]) -> tuple[Sequence[int], Sequence[Any], Sequence[Any]]:
    """The rows of no negative label: their positions in the input, their labels and their values."""
    pos = [row for row, value in enumerate(idx) if int(value) >= 0]
    return pos, [idx[row] for row in pos], [vals[row] for row in pos]


def aggregate(
    group_idx: npt.NDArray[np.integer] | Sequence[Any],
    a: AValue | Sequence[Any],
    func: FuncName | Callable[..., AScalar] = "sum",
    size: int | Sequence[int] | None = None,
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
    order: RavelOrder = "C",
    dtype: npt.DTypeLike | None = None,
    axis: int | None = None,
    out: AResult | None = None,
    skip_negative_idx: bool = False,
    **kwargs: Any,
) -> list[Any]:
    # both arguments are read as sized sequences; a scalar ``a`` is refused below
    idx: Sequence[Any] = cast(Sequence[Any], group_idx)
    vals: Sequence[Any] = cast(Sequence[Any], a)
    if axis is not None:
        raise NotImplementedError(PUREPY_NO_AXIS)
    if out is not None:
        raise NotImplementedError(OUT_ONLY_NUMBA)

    # the function first, so a refused call speaks in the words of the package; a numpy function is the
    # function it names
    func = cast("FuncName | Callable[..., AScalar]", resolve_numpy_function(func) or func)
    funcname, op, _temporal_op = resolve_operation(dispatch, func)
    # python numbers have no width: a dtype is a python number type, no dtype of numpy - before the dtype is
    # asked against the function, so a dtype of numpy is refused in these words for every function
    python_dtype = resolve_python_number_type(dtype)

    if HAS_NUMPY:
        # an object column is a column of strings, any other one in native byte order, before anything asks
        # for its dtype
        vals = resolve_value_column(vals)
    # fill, dtype and arguments before the input, as in every implementation: of a sequence or a python number,
    # against the dtype numpy reads of it, as of its array, where the entry asks it - for a dtype asked for, and a
    # date or a duration as the fill (a sequence is read by numpy only there).  Each check runs once: the entry
    # asks the values of an array and of such a sequence or number; what it cannot ask - the values of a sequence
    # or a number numpy reads as objects, and the fill kind of a callable of the caller - is asked below, where
    # ``is_array`` and ``values_dtype_at_entry`` say so
    values_dtype_at_entry = getattr(vals, "dtype", None)
    is_array = values_dtype_at_entry is not None
    if not is_array and (dtype is not None or temporal_kind(fill_value) is not None):
        values_dtype_at_entry = _resolve_sequence_dtype(funcname, vals)
    fill_value, kwargs = resolve_call_arguments(funcname, fill_value, dtype, values_dtype_at_entry, kwargs)

    n_rows = len(idx)
    _check_form_of_input(idx, vals, size)
    size = _resolve_size(idx, size, is_topk=op is _topk)
    k = 0
    largest = True
    if op is _topk:
        # (``k`` resolved at the entry)
        k = kwargs["k"]
        largest = kwargs.get("largest", func_argument_default("topk", "largest"))

    _check_labels(idx, size, skip_negative_idx, is_topk=op is _topk)
    if not has_one_result_per_item(funcname):
        # (a topk holds a list of k items per group; a result per row, the sort too, holds none per group)
        check_result_fits_memory(size, _LIST_ITEM_BYTES * max(k, 1))

    if is_scalar_input(vals):
        check_scalar_input(funcname)
        vals = [cast(Any, vals)[()] if hasattr(vals, "shape") else vals] * n_rows
    elif n_rows != len(vals):
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)

    values_dtype = _find_values_dtype(vals)
    _check_kinds_of_values_and_fill(funcname, vals, values_dtype, fill_value, is_array)
    values_type = _infer_values_type(vals)
    _check_values_for_function(funcname, values_type, vals, fill_value)
    result_type = _resolve_result_type(funcname, values_type)
    # a requested dtype is the one of the answer, except for the values of ``array``, kept as they are
    requested_type = None if op is _array else python_dtype
    fill_dtype: Any = requested_type if requested_type is not None else result_type
    is_default_fill = fill_value is DEFAULT_FILL_VALUE
    fill_value = resolve_fill_value(funcname, fill_value, fill_dtype)
    # the kind of a fill is read from its value, whatever its type
    if isinstance(fill_dtype, type) and fill_dtype in PYTHON_KINDS:
        fill_value = resolve_fill_number(fill_value, PYTHON_KINDS[fill_dtype])
    if has_flag_result(funcname):
        # the fill of a flag is a flag (the fill rules accept only 0 and 1)
        fill_value = bool(fill_value)
    if dtype is not None and isinstance(funcname, str):
        if values_dtype_at_entry is None:
            # values the entry asked no dtype of: the dtype asked for against the dtype numpy reads of them and the
            # python type of their numbers
            check_requested_dtype(
                funcname, dtype, values_dtype if values_dtype is not None else _resolve_numpy_dtype(vals)
            )
            check_complex_dtype(_infer_python_type(vals), dtype, funcname)
    elif isinstance(funcname, str) and not is_default_fill and values_type in _WIDENING_ORDER:
        # a pass over the numbers, only for a fill of the caller's own (of strings: ``_check_values_for_function``)
        _check_fill_of_derived_result(funcname, vals, fill_value, n_rows)
    # the python numbers of the answer: of the dtype asked for, else of the derived one widened for the fill
    # (of a callable of the caller: of its answers, below)
    number_type = requested_type
    if dtype is None and op is not _array and isinstance(funcname, str):
        number_type = _widen_type_for_fill(result_type, fill_value)

    if isinstance(funcname, str):
        # the operations compute in python numbers, also on the values of an array of narrow floats and with
        # the numbers of their arguments (a ``dx`` of numpy); a callable of the caller gets the values as they are
        vals = _as_python_numbers(vals, values_type)
        kwargs = {name: _as_python_value(value) for name, value in kwargs.items()}
    # skipped rows leave after the checks; the others keep their input positions
    pos: Sequence[int] = range(n_rows)
    if skip_negative_idx and any(int(value) < 0 for value in idx):
        pos, idx, vals = _drop_skipped_rows(idx, vals)
        if op is _sort and (fill_value is None or isinstance(fill_value, list)):
            # a skipped row of a sort holds an empty string or zero
            fill_value = "" if values_type is str else 0

    # the running nan forms keep the nan rows
    if isinstance(funcname, str) and funcname.startswith("nan") and op not in _ONE_PER_ITEM:
        kept = [(p, ix, val) for p, ix, val in zip(pos, idx, vals) if val == val]
        if not kept:
            return _cast_into_python_type(number_type, [fill_value] * size)
        pos, idx, vals = zip(*kept)
    if op in (_var, _std):
        _check_integer_precision(vals)
    # a nan or an infinity that the arithmetic of a group makes is a result, not a warning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ARITHMETIC_WARNINGS, RuntimeWarning)
        ret = apply_to_groups(pos, idx, vals, op, size, fill_value, kwargs, k, largest, n_rows)
    if not isinstance(funcname, str) and dtype is None:
        callers_fill = DEFAULT_FILL_VALUE if is_default_fill else fill_value
        ret, number_type = _resolve_callable_result(funcname, ret, {int(ix) for ix in idx}, callers_fill, values_type)
    elif not isinstance(funcname, str) and python_dtype is not None:
        # a python number type asked for takes no strings, no float in int and no number in bool: they are the
        # caller's to convert
        results = [ret[group] for group in sorted({int(ix) for ix in idx})]
        check_requested_dtype_of_callable_results(
            funcname, python_dtype, results, values_dtype if values_dtype is not None else _resolve_numpy_dtype(vals)
        )
    return _cast_into_python_type(number_type, ret)


aggregate.__doc__ = (
    """
    The pure python implementation of aggregate: slow, needs no numpy, answers a list of python numbers.
    ``dtype`` takes the python types ``int``, ``float``, ``bool`` and ``complex`` and answers the numbers of
    that type; a numpy dtype is refused with a TypeError, as python numbers have no width. Temporal values,
    labels of two dimensions, ``axis``, ``out``, a sequence of sizes and an array as the size are refused.
    Integers are exact and wrap in no dtype; a float of integers beyond the floats is the infinity of its sign.
    """
    + aggregate_common_doc
)
