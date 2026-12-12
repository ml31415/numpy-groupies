"""The entry point of the numba implementation: ``aggregate`` resolves the
function, hands temporal values to the temporal operation and the others to
the operation of the backend."""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_temporal_input
from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.fills import DEFAULT_FILL_VALUE, check_fill_kind
from numpy_groupies.functions import aggregate_common_doc
from numpy_groupies.inputs import (
    drop_skipped_rows,
    fill_after_skipping,
    position_marker,
    restore_skipped_rows,
    shape_answer,
    skipped_rows_marker,
    validate_input,
)
from numpy_groupies.npg_numba.dispatching import dispatch
from numpy_groupies.npg_numpy.api import aggregate as aggregate_np
from numpy_groupies.registry import (
    FuncName,
    missing_impl_error,
)
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import EMPTY_GROUP_IDX, OBJECT_COLUMN_NOT_FOR_NUMBA, is_skipping_negative


def _into_out(ret: AResult, out: AResult | None) -> AResult:
    """The answer of the call, written into the caller's array where one was given."""
    if out is None:
        return ret
    if out.shape != ret.shape or out.dtype != ret.dtype:
        raise TypeError(
            f"out must have shape {ret.shape} and dtype {ret.dtype}, got shape {out.shape} and dtype {out.dtype}"
        )
    out[...] = ret
    return out


def _temporal_skipping(
    temporal_op: Callable[..., tuple[AResult, AFillValue]],
    funcname: str | Callable[..., AScalar],
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    size: int | Sequence[int] | None,
    fill_value: AFillValue,
    order: RavelOrder,
    dtype: npt.DTypeLike | None,
    axis: int | None,
    kwargs: dict[str, Any],
) -> AResult:
    """The temporal answer where a negative label is skipped.

    The temporal engine asks numpy about the NaT of the groups, which takes
    no negative label: the rows of one are taken out of the call and given
    back to the answer after, as the numpy backend does it.
    """
    validated = validate_input(
        group_idx,
        a,
        size=size,
        order=order,
        axis=axis,
        func_name=funcname if isinstance(funcname, str) else None,
        skip_negative=True,
    )
    flat_idx, flat_a, keep = drop_skipped_rows(validated.group_idx, validated.a)
    if keep is not None and not keep.any():
        # no row is left: the operations of this backend refuse labels of no
        # row, the ones of numpy answer the groups of none
        return cast(
            "AResult",
            aggregate_np(
                group_idx,
                a,
                cast("FuncName", funcname),
                size=size,
                fill_value=fill_value,
                order=order,
                dtype=dtype,
                axis=axis,
                negative_idx="skip",
                **kwargs,
            ),
        )
    marker = position_marker(validated, fill_value)
    ret, answered_fill = temporal_op(
        flat_idx,
        flat_a,
        int(validated.flat_size),
        marker if keep is None else skipped_rows_marker(funcname, marker),
        dtype,
        **kwargs,
    )
    if marker is fill_value:
        fill_value = fill_after_skipping(funcname, fill_value, answered_fill, keep)
    # the mark of an absent group, of the fill value the operation resolved
    ret = restore_skipped_rows(ret, keep, funcname, fill_value, position_marker(validated, fill_value))
    return shape_answer(ret, validated, fill_value, order, axis, funcname)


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
    negative_idx: str = "raise",
    **kwargs: Any,
) -> AResult:
    skip_negative = is_skipping_negative(negative_idx)
    try:
        funcname, op, temporal_op = dispatch[func]
    except TypeError:
        # a func that is no key of the table names no function either: the
        # registry answers it as a callable of the caller
        funcname, op, temporal_op = dispatch.custom(func)

    if op is None:
        # this backend implements every function of the package, so the guard
        # is only the table's shape
        raise missing_impl_error(funcname)

    # datetime64/timedelta64 run on their int64 ticks: the temporal operation
    # takes them apart, refuses what numpy refuses and answers a temporal
    # value - only the functions of the package go through it, and their
    # numpy aliases are the same functions, so np.mean gets its answer
    # the kind of a fill value is asked of the values and not of the answer:
    # no count, no position and no tick of another kind is a date, and the
    # kernels behind this call would answer the compiler's TypingError instead
    check_fill_kind(fill_value, getattr(a, "dtype", None))

    a_dtype = getattr(a, "dtype", None)
    if a_dtype is not None and a_dtype.kind == "O" and funcname != "array":
        # the compiled kernels have no dtype for the values of an object
        # column - the collecting function is the one call this backend
        # hands to the numpy implementation
        raise TypeError(OBJECT_COLUMN_NOT_FOR_NUMBA)

    if temporal_op is not None and is_temporal_input(a):
        if skip_negative:
            ret = _temporal_skipping(temporal_op, funcname, group_idx, a, size, fill_value, order, dtype, axis, kwargs)
            return _into_out(ret, out)
        if size is None:
            if not group_idx.size:
                # the kernels of the operations refuse an empty input as well
                raise ValueError(EMPTY_GROUP_IDX)
            # the NaT rows the nan variants drop would shrink the detected
            # group count - pin it before the filter
            size = int(group_idx.max()) + 1
        ret, _ = temporal_op(
            group_idx,
            a,
            cast("int", size),
            fill_value,
            dtype,
            order=order,
            axis=axis,
            **kwargs,
        )
        return _into_out(ret, out)

    if not isinstance(funcname, str):
        # a callable of the caller: no output array of its own, its compiled
        # loop memoized in the bounded LRU of this backend
        if out is not None:
            raise NotImplementedError("out= is only supported for named functions") from None
        return cast(
            "AResult", op(group_idx, a, size, fill_value, order, dtype, axis, negative_idx=negative_idx, **kwargs)
        )

    if funcname in ("mean", "nanmean") and isinstance(a, np.ndarray) and a.dtype.kind in "iu" and a.size:
        # these integer sums can leave the window float64 represents exactly,
        # and the kernel refuses the mean then (it knows the bounds from its
        # own accumulation pass) - the exact answer comes from the limb sums,
        # like the numpy backend computes it
        try:
            ret = cast(
                AResult, op(group_idx, a, size, fill_value, order, dtype, axis, negative_idx=negative_idx, **kwargs)
            )
        except OverflowError:
            # (the labels as the caller gave them - a list is one, too)
            group_idx = np.asarray(group_idx)
            n = max(int(group_idx.max()), -1) + 1 if size is None else cast("int", size)
            if skip_negative:
                # the limb sums of numpy take no negative label
                group_idx, a, _ = drop_skipped_rows(group_idx, a)
            out_dtype = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
            ret = cast(
                AResult,
                exact_integer_group_mean(
                    group_idx,
                    cast("npt.NDArray[np.integer]", a),
                    n,
                    cast("AScalar", fill_value),
                    out_dtype,
                ),
            )
        return _into_out(ret, out)

    ret = op(group_idx, a, size, fill_value, order, dtype, axis, negative_idx=negative_idx, **kwargs)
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
