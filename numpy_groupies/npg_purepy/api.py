"""The entry point of the pure python implementation: ``aggregate`` checks its
input, composes the groups and answers them with the operations of the backend.
"""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_fill_kind,
    resolve_call_fill_value,
    resolve_fill_value,
    resolve_result_fill_value,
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
    BYTES_NOT_TAKEN,
    EMPTY_GROUP_IDX,
    FILL_NOT_A_STRING,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    NON_INTEGER_GROUP_IDX,
    OUTPUT_SIZE_NOT_SCALAR,
    PYTHON_KINDS,
    TEMPORAL_KINDS,
    TEMPORAL_VALUES_NOT_SUPPORTED,
    TOO_LARGE_FOR_SIZE,
    TOPK_NEEDS_FLAT_GROUP_IDX,
    LossyConversionError,
    OutOfRangeError,
    check_complex_dtype,
    check_function_arguments,
    check_integer_answers,
    check_integer_variance_span_overflow,
    check_requested_dtype,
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

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder


# the python number of every kind of number a dtype names - the answer of a
# call that asks for a dtype is one of its kind, not of its width
_PYTHON_TYPE_OF_KIND: dict[str, type] = {kind: python_type for python_type, kind in PYTHON_KINDS.items()} | {"u": int}
# a nan and an infinity have no integer to be cut to - the answer of a
# callable of the caller's own, the one float answer an integer dtype takes
NO_INTEGER_OF_ANSWER = "the answer {answer!r} of a group is no number an integer dtype holds - ask for a float dtype"


def unpack(group_idx: npt.NDArray[np.integer] | Sequence[Any], ret: AResult | list[Any]) -> list[Any]:
    """The gather of a result: the result of the group of every value."""
    return [ret[int(ix)] for ix in group_idx]


def _a_dtype(a: Sequence[Any]) -> type:
    # the element types decide what a numpy array of these values would have
    # made of them; numpy scalars are recognised by their dtype, since e.g.
    # complex64 is no subclass of complex
    dtype: type = int
    for v in a:
        if isinstance(v, str):
            # a string of numpy is a python one as well
            return str
        kind = getattr(getattr(v, "dtype", None), "kind", None)
        if isinstance(v, complex) or kind == "c":
            return complex
        if isinstance(v, float) or kind == "f":
            dtype = float
    return dtype


def _values_dtype(a: Sequence[Any]) -> Any:
    """The dtype of the values, as far as it can be told without numpy: the
    dtype of the sequence itself, or the one its first value carries.
    """
    dtype = getattr(a, "dtype", None)
    if dtype is not None:
        return dtype
    for value in a:
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            return dtype
    return None


def _check_integer_precision(a: Sequence[Any]) -> None:
    """The backend-uniform overflow gate of the integer var and std."""
    if _a_dtype(a) is not int or len(a) == 0:
        return
    values = [int(val) for val in a]
    check_integer_variance_span_overflow(min(values), max(values))


def _is_flat(values: Sequence[Any]) -> bool:
    """whether the values are a flat sequence.

    A mapping, a set, a generator and anything with rows of its own is no
    sequence of values - refused like every other path refuses it.
    """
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


def _dtype_of_values(vals: Sequence[Any]) -> Any:
    """The dtype numpy makes of a sequence of values, the one the other
    backends ask the rules of - the python type of the values where numpy is
    not there."""
    try:
        import numpy as np  # noqa: PLC0415 - numpy is optional to this implementation
    except ImportError:
        return _a_dtype(vals)
    return np.asarray(vals).dtype


def _resolve_answer_type(op: Callable[..., Any], dtype: npt.DTypeLike | None) -> type | None:
    """The python type of the numbers a call answers in: the one of the kind
    of the dtype it asks for - ``None`` without a dtype, where the answer
    keeps the numbers of the values, for a dtype of no number (strings,
    objects), and for the collecting function, whose answer is the values of
    a group."""
    if dtype is None or op is _array:
        return None
    return _PYTHON_TYPE_OF_KIND.get(resolve_dtype_kind(dtype))


def _as_integer(answer: Any) -> int:
    """The answer of a group as a python integer - a float of a callable of
    the caller's own cut towards zero, as numpy casts it (a function of the
    package answers no float in an integer dtype, #344); a nan is refused as
    held only with a loss, an infinity as beyond every integer."""
    try:
        return int(answer)
    except (ValueError, OverflowError):
        if answer != answer:
            raise LossyConversionError(NO_INTEGER_OF_ANSWER.format(answer=answer)) from None
        if answer in (math.inf, -math.inf):
            raise OutOfRangeError(NO_INTEGER_OF_ANSWER.format(answer=answer)) from None
        raise


def _answer_in(answer_type: type | None, ret: list[Any]) -> list[Any]:
    """The answers of the groups as the python numbers of ``answer_type``."""
    if answer_type is None:
        return ret
    convert = _as_integer if answer_type is int else answer_type
    return [convert(value) for value in ret]


def _check_fill_of_derived_result(funcname: str, vals: Sequence[Any], fill_value: AFillValue, n: int) -> None:
    """The fill of a result whose dtype no caller asked for, checked against
    the dtype numpy derives for these values and the fill - widened for a fill
    the values alone do not hold, and refused where no dtype holds it (a
    complex number among real values, a number beyond the widest float), as
    the numpy based backends refuse it.  Python numbers have no dtype to
    derive one from without numpy: where numpy is missing, the result holds
    whatever python numbers hold.  ``n`` is the number of the rows the dtype
    of a sum is derived from: the rows of the call, skipped ones included, as
    every backend counts them.
    """
    try:
        # imported here, not at the top: this implementation has to work
        # without numpy, and only asks it where it is there
        import numpy as np  # noqa: PLC0415 - numpy is optional to this implementation

        from numpy_groupies.dtypes import (  # noqa: PLC0415 - the dtypes are numpy's
            resolve_output_dtype,
            widen_for_fill,
        )
    except ImportError:
        return
    values_dtype = np.asarray(vals).dtype
    if values_dtype.kind not in "biufc":
        return
    derived = resolve_output_dtype(None, funcname, values_dtype, n)
    resolve_result_fill_value(fill_value, widen_for_fill(funcname, derived, fill_value), func=funcname, requested=False)


def _check_narrowed_answer(funcname: str, dtype: npt.DTypeLike, vals: Sequence[Any], n: int, ret: list[Any]) -> None:
    """Refuse an integer answer the narrower integer dtype asked for cannot
    hold, by the rule of the numpy based backends (#318): where that dtype
    does not hold the one numpy derives for these values, the answers are
    checked against its range - the exact ones of python integers, which
    wrap in no dtype.  Python numbers have no dtype to derive one from
    without numpy, and no range either: nothing is refused there.  ``n`` is
    the number of the rows of the call, skipped ones included.
    """
    try:
        # imported here, not at the top: this implementation has to work
        # without numpy, and only asks it where it is there
        import numpy as np  # noqa: PLC0415 - numpy is optional to this implementation

        from numpy_groupies.dtypes import resolve_narrowing_dtype  # noqa: PLC0415 - the dtypes are numpy's
    except ImportError:
        return
    if not ret or resolve_narrowing_dtype(funcname, dtype, np.asarray(vals).dtype, n) is None:
        return
    check_integer_answers(ret, dtype)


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
    # both arguments are read purely as sized iterables of values - an array
    # or a plain sequence of them alike; the scalar that the signature of
    # ``a`` also admits is refused below
    idx: Sequence[Any] = cast(Sequence[Any], group_idx)
    vals: Sequence[Any] = cast(Sequence[Any], a)
    if axis is not None:
        raise NotImplementedError("axis arg not supported in purepy implementation.")
    if out is not None:
        raise NotImplementedError("out= is only supported by the numba implementation")

    # the func is resolved before anything is measured of the labels or the
    # sizes, so a refused call speaks in the words of the package, not of
    # what this implementation happened to measure first.  A function of
    # numpy is the function of the package it names, as in every other
    # implementation - np.argmax answers a position in the input, not in the
    # group it would be called with
    func = cast("FuncName | Callable[..., AScalar]", resolve_numpy_function(func) or func)
    try:
        funcname, op, _temporal_op = dispatch[func]
    except TypeError:
        # no key of the table: run as the caller's own callable
        funcname, op, _temporal_op = dispatch.custom(func)
    if op is None:
        raise missing_impl_error(funcname)

    # the fill value, the dtype and the function's own arguments come before
    # the input, in every backend alike - values of a dtype are asked of it
    # here, a sequence of python values below; a fill of no dimension is the
    # scalar it holds
    fill_value = unwrap_scalar_fill(fill_value)
    fill_value = resolve_call_fill_value(funcname, fill_value, dtype, getattr(vals, "dtype", None))
    check_function_arguments(funcname, kwargs)

    if len(idx) == 0:
        raise ValueError(EMPTY_GROUP_IDX)
    if not is_scalar_input(vals) and not _is_flat(vals):
        raise ValueError("a must be scalar or 1 dimensional, use .ravel to flatten. Alternatively specify axis.")
    # the shape of the labels is asked before what they are made of, as in every
    # other path: labels of more than two dimensions name no group in any
    # implementation, so this is the one complaint every backend says in the very
    # same words, while the two-dimensional ones below are a gap of this
    # implementation alone
    if count_dimensions(idx) > 2:
        raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
    # a label that is no index is refused in the words of the package
    labels_dtype = getattr(idx, "dtype", None)
    if labels_dtype is not None and not is_integer_dtype(labels_dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)

    # Check for 2d group_idx
    if size is None:
        try:
            size = count_groups(idx)
        except (TypeError, ValueError):
            if op is _topk:
                # the matrix of the topk is a rule of every backend
                raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX) from None
            raise NotImplementedError("pure python implementation doesn't accept ndim idx input.")
    else:
        if isinstance(size, Sequence):
            if op is _topk:
                if getattr(idx, "ndim", 1) <= 1 and not hasattr(idx[0], "__len__"):
                    raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
                raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX)
            # a sequence of sizes is a multidimensional result, which this
            # implementation does not do
            raise NotImplementedError("pure python implementation doesn't accept a sequence of sizes.")
        # a size is a number of groups - anything that counts is one
        size = operator.index(size)

    k = 0
    largest = True
    if op is _topk:
        k = resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))
        largest = kwargs.get("largest", func_argument_default("topk", "largest"))

    for value in idx:
        try:
            i = int(value)
        except (TypeError, ValueError):
            if op is _topk:
                raise ValueError(TOPK_NEEDS_FLAT_GROUP_IDX) from None
            if isinstance(value, (list, tuple)):
                raise NotImplementedError("pure python implementation doesn't accept ndim idx input.")
            else:
                try:
                    len(value)
                except TypeError:
                    raise ValueError(f"invalid value found in group_idx: {value}")
                else:
                    raise NotImplementedError("pure python implementation doesn't accept ndim indexed input.")
        else:
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                # a whole float names no group, it is not rounded
                raise TypeError(NON_INTEGER_GROUP_IDX)
            if i < 0:
                if skip_negative_idx:
                    continue
                raise ValueError(NEGATIVE_INDICES)
            if i >= size:
                raise ValueError(TOO_LARGE_FOR_SIZE.format(size=size))

    if is_scalar_input(vals):
        check_scalar_input(funcname)
        # [()] is the dtype preserving way to get the value out of a 0d array
        vals = [cast(Any, vals)[()] if hasattr(vals, "shape") else vals] * len(idx)
    elif len(idx) != len(vals):
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)

    # dates and durations are no values this implementation computes with: it
    # reads its values as python objects and has no numpy to reach their ticks
    values_dtype = _values_dtype(vals)
    kind = getattr(values_dtype, "kind", None)
    if isinstance(kind, str) and kind in TEMPORAL_KINDS:
        raise NotImplementedError(TEMPORAL_VALUES_NOT_SUPPORTED)
    # the kind rule of the package, of the values and before the fill is
    # resolved: no number is a date and no number a duration - asked again of
    # a sequence of python values, which had no dtype to ask before
    if values_dtype is None and temporal_kind(fill_value) is not None:
        # a date or a duration is a scalar of numpy, and numpy is there to say
        # what the values are made of, as it says it for the other backends
        check_fill_kind(fill_value, _dtype_of_values(vals))
    check_fill_kind(fill_value, values_dtype if values_dtype is not None else _a_dtype(vals))

    # nan is only a sensible default where the output datatype can hold it;
    # the averaging functions answer floats, the squared sums stay exact
    result_dtype = _a_dtype(vals)
    # the values of an object column are whatever they are: its strings are
    # ordered as python orders them, and no rule of a column of strings holds
    is_object_column = getattr(values_dtype, "kind", None) == "O"
    if isinstance(funcname, str) and not is_object_column:
        if result_dtype is str:
            # strings are counted, ordered and handed out: nothing is computed with them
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
        # a callable of the caller: assume a floating result without a dtype
        result_dtype = float
    # the values of an object column keep the dtype of the column: it holds a
    # nan, and the fill of a group without values is one - the guess of the
    # element types would say otherwise.  A dtype asked for is the one of the
    # answer, and its default fill the one of the kind of that dtype
    answer_type = _resolve_answer_type(op, dtype)
    if answer_type is not None:
        fill_dtype: Any = answer_type
    elif getattr(values_dtype, "kind", None) == "O":
        fill_dtype = values_dtype
    else:
        fill_dtype = result_dtype
    # (the default of a function is one of every result it derives)
    is_default_fill = fill_value is DEFAULT_FILL_VALUE
    fill_value = resolve_fill_value(funcname, fill_value, fill_dtype)
    # a number is decided by its value: a whole float among integers is the
    # integer, a complex number with a zero imaginary part among real values
    # the real one (#344)
    if isinstance(fill_dtype, type) and fill_dtype in PYTHON_KINDS:
        fill_value = resolve_fill_number(fill_value, PYTHON_KINDS[fill_dtype])
    if answers_flag(funcname):
        # the fill of a flag is a flag, as the answers of the groups are - the
        # rules took a whole number of 0 and 1 only (a 1 is True)
        fill_value = bool(fill_value)
    if dtype is not None and isinstance(funcname, str):
        # the rules of the values, asked again of a sequence of python values;
        # the one place where this implementation has to reject a non-complex dtype
        check_requested_dtype(funcname, dtype, values_dtype if values_dtype is not None else _dtype_of_values(vals))
        check_complex_dtype(_a_dtype(vals), dtype, funcname)
    elif isinstance(funcname, str) and not is_object_column and not is_default_fill:
        # (a pass over the values, paid only for a fill of the caller's own:
        # the default fill fits every derived dtype)
        _check_fill_of_derived_result(funcname, vals, fill_value, len(idx))

    # the rows of a skipped negative label are in no group - taken out after
    # the dtypes and the checks are asked of all of the values: the positions
    # the others had in the input are kept, and the rows of an answer per row
    n_rows = len(vals)
    kept_rows: list[int] | None = None
    if skip_negative_idx and any(int(value) < 0 for value in idx):
        kept_rows = [row for row, value in enumerate(idx) if int(value) >= 0]
        idx = [idx[row] for row in kept_rows]
        vals = [vals[row] for row in kept_rows]
        if op is _sort and (fill_value is None or isinstance(fill_value, list)):
            # the sort fills no hole of its own: a skipped row of strings is
            # an empty one, of numbers a zero
            fill_value = "" if result_dtype is str else 0

    # the positions have to be taken before the nan filter shortens the input
    pos: Sequence[int] = range(len(vals)) if kept_rows is None else kept_rows

    # the nan variants of the running values leave the nan in place, so they
    # are not shortened
    if isinstance(funcname, str) and funcname.startswith("nan") and op not in _ONE_PER_ITEM:
        kept = [(p, ix, val) for p, ix, val in zip(pos, idx, vals) if val == val]
        if not kept:
            # a group of nothing but nans takes the fill value
            return _answer_in(answer_type, [fill_value] * size)
        pos, idx, vals = zip(*kept)
    if op in (_var, _std):
        _check_integer_precision(vals)
    # the values of an array are scalars of numpy, whose arithmetic warns
    # about the nan or the infinity it makes: none of them is a fault of the
    # call, and no implementation warns about them
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ARITHMETIC_WARNINGS, RuntimeWarning)
        answer = apply_to_groups(pos, idx, vals, op, size, fill_value, kwargs, k, largest, n_rows)
    ret = _answer_in(answer_type, answer)
    if answer_type is int and isinstance(funcname, str):
        _check_narrowed_answer(funcname, cast("npt.DTypeLike", dtype), vals, len(group_idx), ret)
    return ret


aggregate.__doc__ = (
    """
    This is the pure python implementation of aggregate. It is terribly slow.
    Using the numpy version is highly recommended.

    It computes with python numbers and needs no numpy.  Every function of
    the package is there except the temporal values, the temporal fill
    values of the other kind and the multidimensional output: axis, a
    sequence of sizes, datetime64 and timedelta64 are refused.  It answers
    in a list of python numbers - with ``dtype`` the ones of its kind
    (``bool``, ``int``, ``float``, ``complex``, a python type of them taken
    without numpy).  Its integers are exact and wrap in no dtype: an answer
    a narrower integer dtype cannot hold is refused by the rule of the other
    backends, checked on the exact answer.
    """
    + aggregate_common_doc
)
