"""The driver of the numpy implementation: ``aggregate_with`` validates the input, resolves the
operation, the output dtype and the fill value, runs the operation and shapes the answer.

The operation table is the caller's, so the comparison backends of the benchmarks (pandas, polars,
ufuncs) use it too.  The numba implementation validates in its own operations and does not come through here
(``npg_numba.dispatching``).  ``aliasing`` (the numpy aliases) is defined here as well.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    cast_into_requested,
    compose_result_with_placeholders,
    is_temporal_input,
    resolve_held_fill,
    resolve_narrowing,
    resolve_output_dtype_for_input,
    scalar_dtype,
    widen_for_fill,
    widen_strings,
)
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_fill_kind,
    check_result_fill_value,
    resolve_call_fill_value,
    resolve_fill_value,
    unwrap_scalar_fill,
)
from numpy_groupies.functions import func_argument_default, has_one_result_per_item, has_position_result
from numpy_groupies.inputs import (
    cast_unsigned_positions,
    check_call_result_fits_memory,
    drop_skipped_rows,
    fill_after_skipping,
    position_marker,
    resolve_positions_dtype,
    resolve_value_column,
    restore_skipped_rows,
    shape_result,
    skipped_rows_marker,
    validate_input,
)
from numpy_groupies.registry import (
    Registry,
    get_aliasing,
    get_numpy_aliasing,
    missing_impl_error,
)
from numpy_groupies.temporal import check_temporal_position_fill
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import (
    NAN_VERSION_SCALAR,
    OUT_ONLY_NUMBA,
    check_function_arguments,
    check_requested_byte_order,
    check_scalar_input,
    check_topk_input,
    check_topk_shape,
    is_scalar_input,
    is_string_dtype,
    resolve_topk_count,
)

# the aliases with the numpy functions (np.sum is the sum)
aliasing = get_aliasing(get_numpy_aliasing(np))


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


def resolve_dtype_and_fill(
    func: str, dtype: np.dtype, fill_value: AFillValue, requested: bool
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer and the fill value as it holds it: the default
    of the function resolved, the derived dtype widened for the fill where no
    dtype was requested, and the fill refused where the answer does not hold
    it.  A fill is never cut."""
    fill_value = resolve_fill_value(func, fill_value, dtype)
    if not requested:
        dtype = widen_for_fill(func, dtype, fill_value)
    check_result_fill_value(fill_value, dtype, func=func, requested=requested)
    return dtype, resolve_held_fill(dtype, fill_value)


def aggregate_with(
    dispatch: Registry,
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    func: str | Callable[..., AScalar],
    *,
    size: int | Sequence[int] | npt.NDArray[np.integer] | None = None,
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
    order: RavelOrder = "C",
    dtype: npt.DTypeLike | None = None,
    axis: int | None = None,
    out: AResult | None = None,
    skip_negative_idx: bool = False,
    **kwargs: Any,
) -> AResult:
    """The result of one call through the operation table ``dispatch``: the one of the numpy implementation,
    or of a comparison backend of the benchmarks.

    Rows of a skipped negative label are taken out before the operation and given back after
    (``inputs.drop_skipped_rows``).
    """
    # out= exists for signature parity with the numba implementation
    if out is not None:
        raise NotImplementedError(OUT_ONLY_NUMBA)

    try:
        funcname, op, temporal_op = dispatch[func]
    except TypeError:
        # unhashable func: a custom callable
        funcname, op, temporal_op = dispatch.custom(func)

    if op is None:
        raise missing_impl_error(funcname)

    # an object column is a column of strings, any other one in native byte order, before anything asks for
    # its dtype; a dtype asked for of another byte order is refused
    a = resolve_value_column(a)
    check_requested_byte_order(dtype)
    fill_value = unwrap_scalar_fill(fill_value)
    # the fill, the dtype and the function's own arguments are checked before the input, as in every implementation
    fill_value = resolve_call_fill_value(funcname, fill_value, dtype, getattr(a, "dtype", None))
    check_function_arguments(funcname, kwargs)
    if funcname == "topk":
        kwargs["k"] = resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))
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
                return aggregate_with(
                    dispatch,
                    call_idx,
                    call_a,
                    func,
                    size=size,
                    fill_value=computing_fill,
                    order=order,
                    dtype=computing_dtype,
                    axis=axis,
                    skip_negative_idx=skip_negative_idx,
                    **kwargs,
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
        dtype = resolve_output_dtype_for_input(dtype, funcname, a, n_rows)
        # the kind of a fill is asked of the values, not of the answer
        check_fill_kind(fill_value, getattr(a, "dtype", None))
        dtype, fill_value = resolve_dtype_and_fill(funcname, dtype, fill_value, requested)
        # (a row of k values a group of a topk)
        check_call_result_fits_memory(
            validated, size, axis, funcname, dtype.itemsize * (kwargs["k"] if funcname == "topk" else 1)
        )
        marker = position_marker(validated, fill_value)
        op_fill = marker if keep is None else skipped_rows_marker(funcname, marker)
        ret = op(group_idx, a, flat_size, fill_value=op_fill, dtype=dtype, **kwargs)
        ret = restore_skipped_rows(ret, keep, funcname, fill_value, marker)

    if ndim_idx <= 1 and funcname == "topk":
        check_topk_shape(ret, flat_size, kwargs["k"])
    ret = shape_result(ret, validated, fill_value, order, axis, funcname)
    ret = cast_unsigned_positions(ret, unsigned_positions)
    if narrowing is not None:
        ret = cast_into_requested(ret, narrowing.requested)
    return ret
