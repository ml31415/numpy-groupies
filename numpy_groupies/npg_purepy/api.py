"""The entry point of the pure python implementation: ``aggregate``."""

from __future__ import annotations

import functools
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
    answers_count,
    answers_flag,
    answers_float_of_integers,
    answers_position,
    forced_real_float_types,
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
    resolve_numpy_function,
)
from numpy_groupies.validation import (
    BYTES_NOT_TAKEN,
    FILL_NOT_A_STRING,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    MOMENTS_NOT_FOR_COMPLEX,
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
    check_group_idx_rows,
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
    resolve_fill_kind,
    resolve_fill_number,
    resolve_topk_count,
    temporal_kind,
)

try:
    import numpy as np

    from numpy_groupies.dtypes import resolve_narrowing_dtype, resolve_output_dtype, widen_for_fill
    from numpy_groupies.inputs import resolve_value_column

    HAS_NUMPY = True
except ImportError:  # numpy is optional to this implementation
    HAS_NUMPY = False

if TYPE_CHECKING:
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder


# the python type of every numeric kind: an answer with a dtype is of its kind, not of its width
_PYTHON_TYPE_OF_KIND: dict[str, type] = {kind: python_type for python_type, kind in PYTHON_KINDS.items()} | {"u": int}
# the python numbers, each holding the values of the ones before it
_WIDENING_ORDER: tuple[type, ...] = (bool, int, float, complex)
# the functions that compute a number of flags rather than hand one out (and their nan forms): an integer
_INTEGER_OF_FLAGS = frozenset({"sum", "prod", "cumsum", "cumprod", "sumofsquares"})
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
    groups take the fill of floats, of complex values the one of complex numbers.
    Example: the mean of integers is a float, the sum of flags an integer, the variance of complex values a float.
    """
    if not isinstance(funcname, str):
        return values_type if values_type in (float, complex, str) else float
    if answers_flag(funcname):
        return bool
    if answers_position(funcname) or answers_count(funcname):
        return int
    if values_type is complex and funcname in forced_real_float_types:
        return float
    if values_type in (bool, int) and answers_float_of_integers(funcname):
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


def _as_derived_number(as_type: Callable[[Any], Any], value: Any) -> Any:
    """``as_type(value)`` for a number numpy reads (a python bool, int, float or complex, a numpy number); any
    other value as it is, so that a number numpy has no kind of (a ``Decimal``, a ``Fraction``) is not cut.
    Example: ``Decimal("2.5")`` stays, ``np.int64(2)`` among floats is ``2.0``."""
    if isinstance(value, (int, float, complex)) or hasattr(value, "dtype"):
        return as_type(value)
    return value


def _answer_in(answer_type: type | None, ret: list[Any], is_requested: bool = True) -> list[Any]:
    """The answers of the groups as the python numbers of ``answer_type``, the numbers in the rows of a
    ``topk`` alike; without one as the python values they are. A type derived, not ``is_requested``, converts
    only the numbers numpy reads (``_as_derived_number``)."""
    if answer_type not in PYTHON_KINDS:
        return [_as_python_value(value) for value in ret]
    convert: Callable[[Any], Any] = _as_integer if answer_type is int else answer_type
    if not is_requested:
        convert = functools.partial(_as_derived_number, convert)
    return [[convert(item) for item in value] if isinstance(value, list) else convert(value) for value in ret]


def _resolve_callable_result(
    func: Callable[..., AScalar], answer: list[Any], answered_groups: set[int], fill_value: AFillValue
) -> tuple[list[Any], type | None]:
    """The answers of a callable of the caller with its absent groups filled, and the python type they are
    brought to: the kind of the answers together, as numpy gives them a dtype, widened for a fill of the caller
    as for a named function and refused where numpy refuses it (``_check_fill_of_callable_result``). The
    default fill is the one of that kind, as of a named function whose default is a nan: a nan among floats, 0
    among integers, False among flags. Answers that are no numbers, or none at all, keep the fill they were
    answered with, and no type.
    Example: ``x[0]`` of the integers ``[1, 2, 3]`` in the groups ``[0, 0, 2]`` answers ``[1, 0, 3]``, with
    ``fill_value=np.nan`` the floats ``[1.0, nan, 3.0]``.
    """
    answers = [answer[group] for group in sorted(answered_groups)]
    kinds = {resolve_fill_kind(value) for value in answers}
    if not answers or not kinds <= _PYTHON_TYPE_OF_KIND.keys():
        return answer, None
    kind = max((_PYTHON_TYPE_OF_KIND[cast("str", one)] for one in kinds), key=_WIDENING_ORDER.index)
    if fill_value is DEFAULT_FILL_VALUE:
        fill = kind(resolve_fill_value(func, DEFAULT_FILL_VALUE, kind))
    else:
        _check_fill_of_callable_result(func, answers, fill_value)
        fill = resolve_fill_number(fill_value, PYTHON_KINDS[kind])
    filled = [value if group in answered_groups else fill for group, value in enumerate(answer)]
    return filled, _widen_type_for_fill(kind, fill)


def _check_fill_of_callable_result(func: Callable[..., AScalar], answers: list[Any], fill_value: AFillValue) -> None:
    """Refuse a fill of the caller the dtype numpy gives the answers of a callable does not hold, widened for
    the fill as for a named function: a complex fill of real answers, a nan among flags; nothing without numpy.
    """
    if not HAS_NUMPY:
        return
    answers_dtype = np.asarray(answers).dtype
    check_result_fill_value(fill_value, widen_for_fill(func, answers_dtype, fill_value), func=func, requested=False)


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
        # an object column is a column of strings, any other one in native byte order, before anything asks
        # for its dtype
        vals = resolve_value_column(vals)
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
    check_group_idx_rows(getattr(idx, "shape", ()))
    labels_dtype = getattr(idx, "dtype", None)
    if labels_dtype is not None and not is_integer_dtype(labels_dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)

    size = _resolve_size(idx, size, is_topk=op is _topk)
    k = 0
    largest = True
    if op is _topk:
        k = resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))
        largest = kwargs.get("largest", func_argument_default("topk", "largest"))

    _check_labels(idx, size, skip_negative_idx, is_topk=op is _topk)
    if op not in _ONE_PER_ITEM:
        # (a list of k a group of a topk)
        check_result_fits_memory(size, _LIST_ITEM_BYTES * max(k, 1))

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

    values_type = _infer_values_type(vals)
    if isinstance(funcname, str):
        if values_type is str:
            check_string_function(funcname)
            if (
                hands_out_values(funcname)
                and fill_value is not DEFAULT_FILL_VALUE
                and fill_value is not None
                and not isinstance(fill_value, str)
            ):
                raise ValueError(FILL_NOT_A_STRING.format(fill=fill_value))
        elif values_type is int and any(isinstance(value, bytes) for value in vals):
            raise TypeError(BYTES_NOT_TAKEN)
        elif values_type is complex and funcname.removeprefix("nan") in ("skew", "kurt"):
            # by the kind of the values, as the other implementations: also of no value and of a nan
            raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    result_type = _resolve_result_type(funcname, values_type)
    # a requested dtype is the one of the answer
    answer_type = _resolve_answer_type(op, dtype)
    fill_dtype: Any = answer_type if answer_type is not None else result_type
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
    # the python numbers of the answer: of the dtype asked for, else of the derived one widened for the fill
    # (of a callable of the caller: of its answers, below)
    number_type = answer_type
    if dtype is None and op is not _array and isinstance(funcname, str):
        number_type = _widen_type_for_fill(result_type, fill_value)

    # skipped rows leave after the checks; the others keep their input positions
    pos: Sequence[int] = range(n_rows)
    if skip_negative_idx and any(int(value) < 0 for value in idx):
        pos = [row for row, value in enumerate(idx) if int(value) >= 0]
        idx = [idx[row] for row in pos]
        vals = [vals[row] for row in pos]
        if op is _sort and (fill_value is None or isinstance(fill_value, list)):
            # a skipped row of a sort holds an empty string or zero
            fill_value = "" if values_type is str else 0

    # the running nan forms keep the nan rows
    if isinstance(funcname, str) and funcname.startswith("nan") and op not in _ONE_PER_ITEM:
        kept = [(p, ix, val) for p, ix, val in zip(pos, idx, vals) if val == val]
        if not kept:
            return _answer_in(number_type, [fill_value] * size, is_requested=dtype is not None)
        pos, idx, vals = zip(*kept)
    if op in (_var, _std):
        _check_integer_precision(vals)
    # no warning about a nan or an infinity the arithmetic makes (#291)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ARITHMETIC_WARNINGS, RuntimeWarning)
        answer = apply_to_groups(pos, idx, vals, op, size, fill_value, kwargs, k, largest, n_rows)
    if not isinstance(funcname, str) and dtype is None:
        callers_fill = DEFAULT_FILL_VALUE if is_default_fill else fill_value
        answer, number_type = _resolve_callable_result(funcname, answer, {int(ix) for ix in idx}, callers_fill)
    ret = _answer_in(number_type, answer, is_requested=dtype is not None)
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
