"""The entry point of the numba implementation: ``aggregate`` resolves the
function, hands temporal values to the temporal operation and the others to
the operation of the backend."""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_temporal_input
from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.fills import DEFAULT_FILL_VALUE, check_fill_kind, check_position_or_count_fill
from numpy_groupies.functions import aggregate_common_doc
from numpy_groupies.inputs import (
    drop_skipped_rows,
)
from numpy_groupies.npg_numba.dispatching import dispatch
from numpy_groupies.registry import (
    FuncName,
    missing_impl_error,
)
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import EMPTY_GROUP_IDX, OBJECT_COLUMN_NOT_FOR_NUMBA, count_groups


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
    check_position_or_count_fill(funcname, fill_value)

    a_dtype = getattr(a, "dtype", None)
    if a_dtype is not None and a_dtype.kind == "O" and funcname != "array":
        # the compiled kernels have no dtype for the values of an object
        # column - the collecting function is the one call this backend
        # hands to the numpy implementation
        raise TypeError(OBJECT_COLUMN_NOT_FOR_NUMBA)

    if temporal_op is not None and is_temporal_input(a):
        if size is None:
            if not group_idx.size:
                # the kernels of the operations refuse an empty input as well
                raise ValueError(EMPTY_GROUP_IDX)
            # the NaT rows the nan variants drop would shrink the detected
            # group count - pin it before the filter
            size = count_groups(group_idx)
        # the engine skips the rows of a negative label in the loops of the
        # kernels, and leaves them out where it asks numpy itself
        ret, _ = temporal_op(
            group_idx,
            a,
            cast("int", size),
            fill_value,
            dtype,
            order=order,
            axis=axis,
            skip_negative_idx=skip_negative_idx,
            **kwargs,
        )
        return _into_out(ret, out)

    if not isinstance(funcname, str):
        # a callable of the caller: no output array of its own, its compiled
        # loop memoized in the bounded LRU of this backend
        if out is not None:
            raise NotImplementedError("out= is only supported for named functions") from None
        return cast(
            "AResult",
            op(group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx=skip_negative_idx, **kwargs),
        )

    if funcname in ("mean", "nanmean") and isinstance(a, np.ndarray) and a.dtype.kind in "iu" and a.size:
        # these integer sums can leave the window float64 represents exactly,
        # and the kernel refuses the mean then (it knows the bounds from its
        # own accumulation pass) - the exact answer comes from the limb sums,
        # like the numpy backend computes it
        try:
            ret = cast(
                AResult,
                op(group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx=skip_negative_idx, **kwargs),
            )
        except OverflowError:
            # (the labels as the caller gave them - a list is one, too)
            group_idx = np.asarray(group_idx)
            n = count_groups(group_idx) if size is None else cast("int", size)
            if skip_negative_idx:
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
