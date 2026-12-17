"""The entry point of the pure python implementation: ``aggregate``."""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, cast

from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_fill_kind,
    check_result_fill_value,
    resolve_call_fill_value,
    resolve_fill_value,
    unwrap_scalar_fill,
)
from numpy_groupies.functions import (
    aggregate_common_doc,
    answers_flag,
    answers_float_of_integers,
    func_argument_default,
    hands_out_values,
)
from numpy_groupies.npg_purepy.compose import apply_to_groups
from numpy_groupies.npg_purepy.dispatching import dispatch
from numpy_groupies.npg_purepy.ops import (
    _ONE_PER_ITEM,
    ARITHMETIC_WARNINGS,
    _array,
    _sort,
    _std,
    _topk,
    _var,
)
from numpy_groupies.registry import (
    FuncName,
    missing_impl_error,
    resolve_name,
    resolve_numpy_function,
)
from numpy_groupies.validation import (
    ANSWER_OF_LABEL,
    ANSWER_OF_SIZE,
    BYTES_NOT_TAKEN,
    FILL_NOT_A_STRING,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    NON_INTEGER_GROUP_IDX,
    NUMERIC_KINDS,
    OUT_ONLY_NUMBA,
    OUTPUT_SIZE_NOT_SCALAR,
    PUREPY_INVALID_LABEL,
    PUREPY_NO_AXIS,
    PUREPY_NO_NDIM_IDX,
    PUREPY_NO_NDIM_INDEXED,
    PUREPY_NO_SIZE_SEQUENCE,
    PYTHON_KINDS,
    TEMPORAL_KINDS,
    TEMPORAL_VALUES_NOT_SUPPORTED,
    TOO_LARGE_FOR_SIZE,
    TOPK_NEEDS_FLAT_GROUP_IDX,
    VALUES_NOT_ONE_DIMENSIONAL,
    LossyConversionError,
    OutOfRangeError,
    check_complex_dtype,
    check_function_arguments,
    check_integer_answers,
    check_integer_variance_span_overflow,
    check_requested_dtype,
    check_result_fits_memory,
    check_scalar_input,
    check_string_function,
    count_dimensions,
    count_groups,
    is_integer_dtype,
    is_scalar_input,
    resolve_dtype_kind,
    resolve_fill_number,
    resolve_topk_count,
    temporal_kind,
)

try:
    import numpy as np

    from numpy_groupies.dtypes import resolve_narrowing_dtype, resolve_output_dtype, widen_for_fill
    from numpy_groupies.inputs import resolve_string_column

    HAS_NUMPY = True
except ImportError:  # numpy is optional to this implementation
    HAS_NUMPY = False

if TYPE_CHECKING:
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder


# the python type of every numeric kind: an answer with a dtype is of its kind, not of its width
_PYTHON_TYPE_OF_KIND: dict[str, type] = {kind: python_type for python_type, kind in PYTHON_KINDS.items()} | {"u": int}
NO_INTEGER_OF_ANSWER = "the answer {answer!r} of a group is no number an integer dtype holds - ask for a float dtype"
# the bytes of a group of the answer: the list holds a reference to a python number per group
_LIST_ITEM_BYTES = 8


def unpack(group_idx: npt.NDArray[np.integer] | Sequence[Any], ret: AResult | list[Any]) -> list[Any]:
    """The result of the group of every value."""
    return [ret[int(ix)] for ix in group_idx]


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
    """Refuse integer values whose var or std would leave the exact float64 range, as every backend does."""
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


def _resolve_numpy_dtype(vals: Sequence[Any]) -> Any:
    """The dtype numpy makes of the values; their python type without numpy."""
    if not HAS_NUMPY:
        return _infer_python_type(vals)
    return np.asarray(vals).dtype


def _resolve_answer_type(op: Callable[..., Any], dtype: npt.DTypeLike | None) -> type | None:
    """The python type to answer in for the requested dtype's kind; None without a dtype, for a dtype of no
    number (strings, objects) and for ``array``.
    """
    if dtype is None or op is _array:
        return None
    return _PYTHON_TYPE_OF_KIND.get(resolve_dtype_kind(dtype))


def _as_integer(answer: Any) -> int:
    """``int(answer)``, cut towards zero; a nan is a LossyConversionError, an infinity an OutOfRangeError."""
    try:
        return int(answer)
    except (ValueError, OverflowError):
        if answer != answer:
            raise LossyConversionError(NO_INTEGER_OF_ANSWER.format(answer=answer)) from None
        if answer in (math.inf, -math.inf):
            raise OutOfRangeError(NO_INTEGER_OF_ANSWER.format(answer=answer)) from None
        raise


def _as_python_value(value: Any) -> Any:
    """A numpy number as the python number of its kind (``np.float32(1.5)`` is ``1.5``), the numbers of a
    list (of ``array``, ``topk``) alike; any other value as it is."""
    if isinstance(value, list):
        return [_as_python_value(item) for item in value]
    if getattr(value, "ndim", None) == 0 and value.dtype.kind in NUMERIC_KINDS:
        return value.item()
    return value


def _answer_in(answer_type: type | None, ret: list[Any]) -> list[Any]:
    """The answers of the groups as the python numbers of ``answer_type``; without one as the python numbers
    of the kind of the answers."""
    if answer_type is None:
        return [_as_python_value(value) for value in ret]
    convert = _as_integer if answer_type is int else answer_type
    return [convert(value) for value in ret]


def _fill_absent_groups_of_callable(
    func: Callable[..., AScalar], answer: list[Any], answered_groups: set[int]
) -> list[Any]:
    """The answers of a callable of the caller with the default fill of the kind of its answers in the absent
    groups, as a named function whose default is a nan: a nan among floats, 0 among integers, False among
    flags. Answers that are no numbers, or none at all, keep the fill they were answered with."""
    answers = [answer[group] for group in sorted(answered_groups)]
    if not answers:
        return answer
    kind: type = bool if all(_is_flag(value) for value in answers) else _infer_python_type(answers)
    if kind not in PYTHON_KINDS:
        return answer
    fill = kind(resolve_fill_value(func, DEFAULT_FILL_VALUE, kind))
    return [value if group in answered_groups else fill for group, value in enumerate(answer)]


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


def _check_narrowed_answer(funcname: str, dtype: npt.DTypeLike, vals: Sequence[Any], n: int, ret: list[Any]) -> None:
    """Refuse an integer answer the narrower requested dtype cannot hold, checked on the exact python
    answer; nothing without numpy. ``n`` is the number of rows of the call, skipped ones included.
    """
    if not HAS_NUMPY:
        return
    if not ret or resolve_narrowing_dtype(funcname, dtype, np.asarray(vals).dtype, n) is None:
        return
    check_integer_answers(ret, dtype)


def _resolve_size(idx: Sequence[Any], size: int | Sequence[int] | None, is_topk: bool) -> int:
    """The number of groups: ``size``, or counted of the labels; labels of two
    dimensions and a sequence of sizes are refused."""
    if size is None:
        try:
            return count_groups(idx)
        except (TypeError, ValueError):
            if is_topk:
                # the matrix of the topk is a rule of every backend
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
    try:
        funcname, op, _temporal_op = dispatch[func]
    except TypeError:
        funcname, op, _temporal_op = dispatch.custom(func)
    if op is None:
        raise missing_impl_error(funcname)

    if HAS_NUMPY:
        # an object column is a column of strings before anything asks for its dtype
        vals = resolve_string_column(vals)
    # fill, dtype and arguments before the input, as in every backend
    fill_value = unwrap_scalar_fill(fill_value)
    fill_value = resolve_call_fill_value(funcname, fill_value, dtype, getattr(vals, "dtype", None))
    check_function_arguments(funcname, kwargs)

    n_rows = len(idx)
    if not is_scalar_input(vals) and not _is_flat(vals):
        raise ValueError(VALUES_NOT_ONE_DIMENSIONAL)
    # labels of more than two dimensions are refused in every backend in the same words
    if count_dimensions(idx) > 2:
        raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
    labels_dtype = getattr(idx, "dtype", None)
    if labels_dtype is not None and not is_integer_dtype(labels_dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)

    requested_size = size
    size = _resolve_size(idx, size, is_topk=op is _topk)
    k = 0
    largest = True
    if op is _topk:
        k = resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))
        largest = kwargs.get("largest", func_argument_default("topk", "largest"))

    _check_labels(idx, size, skip_negative_idx, is_topk=op is _topk)
    if op not in _ONE_PER_ITEM:
        # (a list of k a group of a topk)
        if requested_size is None:
            check_result_fits_memory(size, _LIST_ITEM_BYTES * max(k, 1), ANSWER_OF_LABEL, size - 1)
        else:
            check_result_fits_memory(size, _LIST_ITEM_BYTES * max(k, 1), ANSWER_OF_SIZE, requested_size)

    if is_scalar_input(vals):
        check_scalar_input(funcname)
        vals = [cast(Any, vals)[()] if hasattr(vals, "shape") else vals] * n_rows
    elif n_rows != len(vals):
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)

    # dates and durations: this implementation has no numpy to reach their ticks
    values_dtype = _find_values_dtype(vals)
    kind = getattr(values_dtype, "kind", None)
    if isinstance(kind, str) and kind in TEMPORAL_KINDS:
        raise NotImplementedError(TEMPORAL_VALUES_NOT_SUPPORTED)
    # no number is a date or a duration; a sequence of python values is asked now
    if values_dtype is None and temporal_kind(fill_value) is not None:
        check_fill_kind(fill_value, _resolve_numpy_dtype(vals))
    check_fill_kind(fill_value, values_dtype if values_dtype is not None else _infer_python_type(vals))

    result_dtype = _infer_python_type(vals)
    if isinstance(funcname, str):
        if result_dtype is str:
            check_string_function(funcname)
            if (
                hands_out_values(funcname)
                and fill_value is not DEFAULT_FILL_VALUE
                and fill_value is not None
                and not isinstance(fill_value, str)
            ):
                raise ValueError(FILL_NOT_A_STRING.format(fill=fill_value))
        elif result_dtype is int and any(isinstance(value, bytes) for value in vals):
            raise TypeError(BYTES_NOT_TAKEN)
    if result_dtype is int and answers_float_of_integers(resolve_name(funcname)):
        result_dtype = float
    if result_dtype is int and not isinstance(funcname, str) and dtype is None:
        result_dtype = float
    # a requested dtype is the one of the answer
    answer_type = _resolve_answer_type(op, dtype)
    fill_dtype: Any = answer_type if answer_type is not None else result_dtype
    is_default_fill = fill_value is DEFAULT_FILL_VALUE
    fill_value = resolve_fill_value(funcname, fill_value, fill_dtype)
    # a fill is decided by its value (#344)
    if isinstance(fill_dtype, type) and fill_dtype in PYTHON_KINDS:
        fill_value = resolve_fill_number(fill_value, PYTHON_KINDS[fill_dtype])
    if answers_flag(funcname):
        # the fill of a flag is a flag (the rules took only 0 and 1)
        fill_value = bool(fill_value)
    if dtype is not None and isinstance(funcname, str):
        check_requested_dtype(funcname, dtype, values_dtype if values_dtype is not None else _resolve_numpy_dtype(vals))
        check_complex_dtype(_infer_python_type(vals), dtype, funcname)
    elif isinstance(funcname, str) and not is_default_fill:
        # a pass over the values, only for a fill of the caller's own
        _check_fill_of_derived_result(funcname, vals, fill_value, n_rows)

    # skipped rows leave after the checks; the others keep their input positions
    pos: Sequence[int] = range(n_rows)
    if skip_negative_idx and any(int(value) < 0 for value in idx):
        pos = [row for row, value in enumerate(idx) if int(value) >= 0]
        idx = [idx[row] for row in pos]
        vals = [vals[row] for row in pos]
        if op is _sort and (fill_value is None or isinstance(fill_value, list)):
            # a skipped row of a sort holds an empty string or zero
            fill_value = "" if result_dtype is str else 0

    # the running nan forms keep the nan rows
    if isinstance(funcname, str) and funcname.startswith("nan") and op not in _ONE_PER_ITEM:
        kept = [(p, ix, val) for p, ix, val in zip(pos, idx, vals) if val == val]
        if not kept:
            return _answer_in(answer_type, [fill_value] * size)
        pos, idx, vals = zip(*kept)
    if op in (_var, _std):
        _check_integer_precision(vals)
    # no warning about a nan or an infinity the arithmetic makes (#291)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ARITHMETIC_WARNINGS, RuntimeWarning)
        answer = apply_to_groups(pos, idx, vals, op, size, fill_value, kwargs, k, largest, n_rows)
    if not isinstance(funcname, str) and is_default_fill and answer_type is None:
        answer = _fill_absent_groups_of_callable(funcname, answer, {int(ix) for ix in idx})
    ret = _answer_in(answer_type, answer)
    if answer_type is int and isinstance(funcname, str):
        _check_narrowed_answer(funcname, cast("npt.DTypeLike", dtype), vals, n_rows, ret)
    return ret


aggregate.__doc__ = (
    """
    The pure python implementation of aggregate: slow, needs no numpy, answers a list of python numbers
    (with ``dtype``, the python numbers of its kind). Temporal values, ``axis``, ``out`` and a sequence
    of sizes are refused. Integers are exact and wrap in no dtype; a narrower integer dtype is
    range-checked on the exact answer.
    """
    + aggregate_common_doc
)
