"""The entry point of the numpy implementation: ``aggregate`` validates the input, resolves the operation, the
output dtype and the fill value, runs the operation and shapes the answer.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    cast_into_requested,
    compose_result_with_placeholders,
    is_temporal_input,
    resolve_dtype_and_fill,
    resolve_narrowing,
    resolve_output_dtype_for_input,
    scalar_dtype,
    widen_strings,
)
from numpy_groupies.entry import resolve_call_arguments, resolve_operation
from numpy_groupies.fills import DEFAULT_FILL_VALUE, resolve_fill_value
from numpy_groupies.functions import aggregate_common_doc, has_one_result_per_item, has_position_result
from numpy_groupies.inputs import (
    check_call_result_fits_memory,
    drop_skipped_rows,
    fill_after_skipping,
    finish_result,
    position_marker,
    read_values,
    resolve_positions_dtype,
    resolve_values,
    restore_skipped_rows,
    skipped_rows_marker,
    validate_input,
)
from numpy_groupies.npg_numpy.dispatching import dispatch
from numpy_groupies.registry import FuncName
from numpy_groupies.temporal import check_temporal_position_fill
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import (
    NAN_VERSION_SCALAR,
    OUT_ONLY_NUMBA,
    check_complex_dtype,
    check_fill_kind,
    check_requested_dtype,
    check_scalar_input,
    check_size_is_integer,
    check_topk_input,
    is_scalar_input,
    is_string_dtype,
)


def _drop_nans(
    funcname: str,
    a: AValue,
    group_idx: npt.NDArray[np.integer],
) -> tuple[AValue, npt.NDArray[np.integer]]:
    """The input without its nan values; the cumulative functions and the arg reductions keep every row."""
    if is_scalar_input(a):
        raise ValueError(NAN_VERSION_SCALAR)
    if has_position_result(funcname) or has_one_result_per_item(funcname):
        return a, group_idx
    if is_string_dtype(getattr(a, "dtype", None)):
        return a, group_idx
    good = ~np.isnan(a)
    if funcname != "nanlen":
        # (nanlen counts the labels alone)
        a = cast("npt.NDArray[np.generic]", a)[good]
    return a, group_idx[good]


def _aggregate(
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    func: str | Callable[..., AScalar],
    size: int | Sequence[int] | npt.NDArray[np.integer] | None,
    fill_value: AFillValue,
    order: RavelOrder,
    dtype: npt.DTypeLike | None,
    axis: int | None,
    out: AResult | None,
    skip_negative_idx: bool,
    kwargs: dict[str, Any],
) -> AResult:
    """The result of one call of ``aggregate``.

    Rows of a skipped negative label are taken out before the operation and given back after
    (``inputs.drop_skipped_rows``).
    """
    # out= exists for signature parity with the numba implementation
    if out is not None:
        raise NotImplementedError(OUT_ONLY_NUMBA)

    funcname, op, temporal_op = resolve_operation(dispatch, func)
    # an object column is a column of strings, any other one in native byte order, and a sequence the array of
    # it, before anything asks for their dtype; the fill, the dtype and the function's own arguments are checked
    # before the input, as in every implementation
    a = read_values(a)
    values_dtype = getattr(a, "dtype", None)
    fill_value, kwargs = resolve_call_arguments(funcname, fill_value, dtype, values_dtype, kwargs)
    if values_dtype is None:
        # a python number, or a sequence numpy reads as objects
        a = resolve_values(a)
    check_size_is_integer(size)
    requested = dtype is not None

    validated = validate_input(
        group_idx,
        a,
        size=size,
        order=order,
        axis=axis,
        func_name=funcname if isinstance(funcname, str) else None,
        skip_negative_idx=skip_negative_idx,
    )
    call_idx, call_a = group_idx, a
    group_idx, a, flat_size, ndim_idx = validated[:4]
    # rows of the call, skipped ones included: the dtype of a sum counts them (all implementations)
    n_rows = len(group_idx)
    # a narrower dtype: computed in the derived dtype, then cast (an integer one range checked)
    narrowing = None
    if dtype is not None:
        narrowing = resolve_narrowing(funcname, dtype, scalar_dtype(a), n_rows, fill_value)
    if narrowing is not None:
        if not narrowing.holds_fill:

            def compute(computing_dtype: np.dtype, computing_fill: AFillValue) -> AResult:
                return _aggregate(
                    call_idx,
                    call_a,
                    func,
                    size,
                    computing_fill,
                    order,
                    computing_dtype,
                    axis,
                    None,
                    skip_negative_idx,
                    kwargs,
                )

            return compose_result_with_placeholders(compute, narrowing, funcname, fill_value)
        dtype = narrowing.computing
    keep = None
    if skip_negative_idx:
        group_idx, a, keep = drop_skipped_rows(group_idx, a)

    if group_idx.dtype == np.dtype("uint64"):
        # signed labels for bincount
        group_idx = group_idx.astype(int)

    if funcname == "topk":
        # checked first so an unanswerable call says so before other complaints
        check_topk_input(ndim_idx)

    dtype, fill_value, unsigned_positions = resolve_positions_dtype(funcname, dtype, fill_value)

    # temporal values run on their int64 ticks, through the package's own functions only
    if temporal_op is not None and is_temporal_input(a):
        if has_position_result(funcname):
            # resolved here so that absent groups are marked as for numbers
            fill_value = resolve_fill_value(funcname, fill_value, np.dtype(np.intp))
        check_temporal_position_fill(funcname, fill_value, dtype)
        # (an answer of dates or of their positions and counts: a tick a group)
        check_call_result_fits_memory(validated, size, axis, funcname, scalar_dtype(a).itemsize)
        marker = position_marker(validated, fill_value)
        ret, fill_in_result = temporal_op(
            group_idx,
            a,
            flat_size,
            marker if keep is None else skipped_rows_marker(funcname, marker),
            dtype,
            order=order,
            **kwargs,
        )
        if marker is fill_value:
            # the fill as the temporal operation read it; the caller's where a mark stood in for it
            fill_value = fill_after_skipping(funcname, fill_value, fill_in_result, keep)
        ret = restore_skipped_rows(ret, keep, funcname, fill_value, position_marker(validated, fill_value))
    elif not isinstance(funcname, str):
        if is_scalar_input(a):
            # (a callable is handed the values of a group, which one value is not)
            check_scalar_input(funcname)
        # a callable decides the dtype and the fill of its result once it has run (apply_callable_per_group):
        # the groups are collected first, one reference per group, and the result is checked in its dtype
        # once that is known
        check_call_result_fits_memory(validated, size, axis, None, np.dtype(object).itemsize)
        ret = op(group_idx, a, flat_size, fill_value=fill_value, dtype=dtype)
    else:
        if funcname.startswith("nan"):
            a, group_idx = _drop_nans(funcname, a, group_idx)

        a = widen_strings(a, funcname, fill_value, dtype)
        # n_rows, not flat_size: the overflow guess counts rows
        out_dtype = resolve_output_dtype_for_input(dtype, funcname, a, n_rows)
        if not hasattr(a, "dtype"):
            # a python number has no dtype at the entry: the dtype asked for is asked of the one numpy gives it,
            # and the kind of the fill of a value of no dtype
            check_requested_dtype(funcname, dtype, scalar_dtype(a))
            check_complex_dtype(scalar_dtype(a), dtype, funcname)
            check_fill_kind(fill_value, None)
        dtype, fill_value = resolve_dtype_and_fill(funcname, out_dtype, fill_value, requested)
        # (a row of k values a group of a topk)
        check_call_result_fits_memory(
            validated, size, axis, funcname, dtype.itemsize * (kwargs["k"] if funcname == "topk" else 1)
        )
        marker = position_marker(validated, fill_value)
        op_fill = marker if keep is None else skipped_rows_marker(funcname, marker)
        ret = op(group_idx, a, flat_size, fill_value=op_fill, dtype=dtype, **kwargs)
        ret = restore_skipped_rows(ret, keep, funcname, fill_value, marker)

    ret = finish_result(
        ret,
        validated,
        fill_value,
        order,
        axis,
        funcname,
        unsigned_positions=unsigned_positions,
        topk_count=kwargs["k"] if funcname == "topk" else None,
    )
    if narrowing is not None:
        ret = cast_into_requested(ret, narrowing.requested)
    return ret


def aggregate(
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    func: FuncName | Callable[..., AScalar] = "sum",
    size: int | Sequence[int] | None = None,
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
    order: RavelOrder = "C",
    dtype: npt.DTypeLike | None = None,
    axis: int | None = None,
    out: AResult | None = None,
    skip_negative_idx: bool = False,
    **kwargs: Any,
) -> AResult:
    # a nan or an infinity the arithmetic of a group makes is its answer, and
    # no fault of the call: no implementation warns about it
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _aggregate(group_idx, a, func, size, fill_value, order, dtype, axis, out, skip_negative_idx, kwargs)


aggregate.__doc__ = (
    """
    This is the numpy implementation of aggregate.
    """
    + aggregate_common_doc
)
