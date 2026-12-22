"""The entry point of the numba implementation: ``aggregate`` resolves the
function, hands temporal values to the temporal operation and the others to
the operation of the implementation."""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import cast_into_requested, is_temporal_input, resolve_narrowing, scalar_dtype
from numpy_groupies.fills import DEFAULT_FILL_VALUE, resolve_call_fill_value, resolve_fill_value, unwrap_scalar_fill
from numpy_groupies.functions import aggregate_common_doc, has_position_result
from numpy_groupies.inputs import (
    cast_into_native_order,
    check_call_result_fits_memory,
    position_marker,
    resolve_value_column,
    shape_result,
    validate_input,
)
from numpy_groupies.npg_numba.dispatching import dispatch
from numpy_groupies.npg_numba.kernel.checks import has_no_numba_type
from numpy_groupies.npg_numpy import aggregate as aggregate_np
from numpy_groupies.registry import (
    FuncName,
    missing_impl_error,
)
from numpy_groupies.temporal import check_temporal_position_fill
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import (
    OUT_ONLY_NAMED,
    OUT_SHAPE_OR_DTYPE,
    check_function_arguments,
    check_requested_byte_order,
    check_size_is_integer,
    check_topk_input,
    count_groups,
)


def _into_out(ret: AResult, out: AResult | None) -> AResult:
    """The answer of the call, written into the caller's array where one was given."""
    if out is None:
        return ret
    if out.shape != ret.shape or out.dtype != ret.dtype:
        raise TypeError(
            OUT_SHAPE_OR_DTYPE.format(shape=ret.shape, dtype=ret.dtype, out_shape=out.shape, out_dtype=out.dtype)
        )
    out[...] = ret
    return out


def _aggregate_temporal_flat(
    temporal_op: Callable[..., tuple[AResult, AFillValue]],
    funcname: str,
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    size: int | Sequence[int] | None,
    fill_value: AFillValue,
    *,
    order: RavelOrder,
    dtype: npt.DTypeLike | None,
    axis: int | None,
    skip_negative_idx: bool,
    kwargs: dict[str, Any],
) -> AResult:
    """The answer of temporal values along an axis or with labels of more
    dimensions: asked of the flat labels and values (the temporal operation knows
    one row of each) and shaped after.  The rows of a negative label keep it
    and are skipped in the kernels.
    """
    validated = validate_input(
        group_idx,
        a,
        size=size,
        order=order,
        axis=axis,
        func_name=funcname,
        skip_negative_idx=skip_negative_idx,
    )
    flat_idx, flat_a, flat_size, ndim_idx = validated[:4]
    if funcname == "topk":
        # a group index of more dimensions is refused, as in the numpy implementation
        check_topk_input(ndim_idx)
    # a position or a count in a narrower integer dtype: computed in
    # intp and checked once shaped, along the axis
    narrowing = resolve_narrowing(funcname, dtype, scalar_dtype(flat_a), len(flat_idx), fill_value)
    if narrowing is not None:
        dtype = narrowing.computing
    if has_position_result(funcname):
        # the default of a position, resolved here, marks the absent groups
        # for the unraveling along the axis
        fill_value = resolve_fill_value(funcname, fill_value, np.dtype(np.intp))
    check_temporal_position_fill(funcname, fill_value, dtype)
    # (an answer of dates or of their positions and counts: a tick a group)
    check_call_result_fits_memory(validated, size, axis, funcname, scalar_dtype(flat_a).itemsize)
    marker = position_marker(validated, fill_value)
    ret, _ = temporal_op(
        flat_idx,
        flat_a,
        # (an int, as the fast path of the kernels asks)
        int(flat_size),
        marker,
        dtype,
        order=order,
        skip_negative_idx=skip_negative_idx,
        **kwargs,
    )
    ret = shape_result(ret, validated, fill_value, order, axis, funcname)
    return ret if narrowing is None else cast_into_requested(ret, narrowing.requested)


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
    try:
        funcname, op, temporal_op = dispatch[func]
    except TypeError:
        # an unhashable func is a callable of the caller
        funcname, op, temporal_op = dispatch.custom(func)

    if op is None:
        raise missing_impl_error(funcname)

    # an object column is a column of strings, any other one in native byte order, before anything asks for
    # its dtype; the labels in native byte order, which numba compiles alone, and a dtype asked for of
    # another byte order refused
    a = resolve_value_column(a)
    group_idx = cast_into_native_order(group_idx)
    check_requested_byte_order(dtype)
    # the fill, the dtype and the own arguments are checked before the input,
    # as in every implementation; a fill of no dimension is the scalar it holds
    a_dtype = getattr(a, "dtype", None)
    call_fill = unwrap_scalar_fill(fill_value)
    fill_value = resolve_call_fill_value(funcname, call_fill, dtype, a_dtype)
    check_function_arguments(funcname, kwargs)
    if out is not None and not isinstance(funcname, str):
        raise NotImplementedError(OUT_ONLY_NAMED)

    # a sequence is read once, here, and taken as the array of it from then on: its dtype decides
    # the path (dates, strings, a float16, a longdouble)
    if a_dtype is None and isinstance(a, (list, tuple)):
        a = resolve_value_column(np.asanyarray(a))
        a_dtype = a.dtype
    # (here for the flat dates and durations as well, whose operation takes the size as it is)
    check_size_is_integer(size)
    if has_no_numba_type(a_dtype, dtype):
        # a longdouble, a unit with a count: the numpy implementation answers (``out`` is taken here)
        ret = aggregate_np(
            group_idx, a, func, size, call_fill, order, dtype, axis, skip_negative_idx=skip_negative_idx, **kwargs
        )
        return _into_out(ret, out)

    # temporal values run on their int64 ticks
    if temporal_op is not None and is_temporal_input(a):
        if axis is not None or np.ndim(a) > 1 or np.ndim(group_idx) > 1:
            return _into_out(
                _aggregate_temporal_flat(
                    temporal_op,
                    cast("str", funcname),
                    group_idx,
                    a,
                    size,
                    fill_value,
                    order=order,
                    dtype=dtype,
                    axis=axis,
                    skip_negative_idx=skip_negative_idx,
                    kwargs=kwargs,
                ),
                out,
            )
        if size is None:
            # pinned before the nan variants drop their NaT rows; a tick a group
            size = count_groups(group_idx, scalar_dtype(a).itemsize)
        ret, _ = temporal_op(
            group_idx,
            a,
            size,
            fill_value,
            dtype,
            order=order,
            skip_negative_idx=skip_negative_idx,
            **kwargs,
        )
        return _into_out(ret, out)

    if not isinstance(funcname, str):
        return cast(
            "AResult",
            op(group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx=skip_negative_idx),
        )

    ret = op(group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx=skip_negative_idx, **kwargs)
    return _into_out(cast(AResult, ret), out)


aggregate.__doc__ = (
    """
    This is the numba implementation of aggregate.

    This implementation accepts one additional keyword argument:

    out: default=None
        an array the packed result is copied into (matching shape and dtype
        are required).  The array is returned, so calls can be chained.
    """
    + aggregate_common_doc
)
