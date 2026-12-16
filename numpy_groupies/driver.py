"""The driver of the numpy implementation, and the aliases resolving numpy
functions to the names of the package.

One call for a backend whose operations take validated input: input
validation, resolution of the operation and output dtype, the answer and its
shape.  What differs per backend is its table of operations, which the caller
feeds in - the numpy implementation, and the comparison backends of the
benchmarks (pandas, polars, the ufuncs).  The numba backend does not come
through here: its operations validate themselves, so that a plain call of one
dimension reaches the compiled driver without the general validation
(``npg_numba.dispatching``).  What the two share is in modules of their own - the
validation and the shape of the answer in ``inputs``, the dtypes in
``dtypes``, the fill values in ``fills``.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    answer_with_placeholders,
    cast_into_requested,
    is_temporal_input,
    object_nan_mask,
    resolve_answer_dtype,
    resolve_held_fill,
    resolve_narrowing,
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
from numpy_groupies.functions import answers_one_per_item, answers_position, func_argument_default
from numpy_groupies.inputs import (
    cast_unsigned_positions,
    drop_skipped_rows,
    fill_after_skipping,
    position_marker,
    resolve_positions_dtype,
    restore_skipped_rows,
    shape_answer,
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
    check_topk_input,
    check_topk_shape,
    is_scalar_input,
    is_string_dtype,
    resolve_topk_count,
)

# the aliases with the numpy functions in it: they name the functions of
# the package as well - np.sum is the sum
aliasing = get_aliasing(get_numpy_aliasing(np))


def _drop_nans(
    funcname: str,
    a: AValue,
    group_idx: npt.NDArray[np.integer],
) -> tuple[AValue, npt.NDArray[np.integer]]:
    """The input of a known nan function without its nan values.
    The cumulative variants and the arg reductions keep every row, the rest
    drops the nans.
    """
    if is_scalar_input(a):
        raise ValueError(NAN_VERSION_SCALAR)
    if answers_position(funcname) or answers_one_per_item(funcname):
        # the operation handles the nans itself: the positions are the ones
        # of the input as it was given, and a running value has every row
        return a, group_idx
    if is_string_dtype(getattr(a, "dtype", None)):
        # a string is no missing value
        return a, group_idx
    if getattr(getattr(a, "dtype", None), "kind", None) == "O":
        # numpy's isnan knows no object dtype: the question is asked of every
        # value of the column
        good = ~object_nan_mask(cast("npt.NDArray[np.object_]", a))
    else:
        good = ~np.isnan(a)
    if funcname != "nanlen":
        # the count of the values that are no nan reads no value: the labels
        # of them are all it counts
        # a scalar a raised a branch above, only columns remain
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
    """The answer of one call of a numpy based backend.

    The operations of numpy cannot skip a negative label in a loop of their
    own: the rows of one are taken out of the call before, and the answer is
    given the rows back after (``inputs.drop_skipped_rows``).
    """
    # taken only so every backend's signature is the same; there is no
    # compiled loop here to write into
    if out is not None:
        raise NotImplementedError(OUT_ONLY_NUMBA)

    try:
        funcname, op, temporal_op = dispatch[func]
    except TypeError:
        # unhashable func: no known name, so answer it as a custom callable
        funcname, op, temporal_op = dispatch.custom(func)

    if op is None:
        # known but not implemented by this backend
        raise missing_impl_error(funcname)

    # (a fill of no dimension is the scalar it holds)
    fill_value = unwrap_scalar_fill(fill_value)
    # the fill value, the dtype and the function's own arguments come before
    # the input, in every backend alike - the kind of the fill is asked of
    # values of a dtype here, of a sequence after its validation below
    fill_value = resolve_call_fill_value(funcname, fill_value, dtype, getattr(a, "dtype", None))
    if funcname == "topk":
        kwargs["k"] = resolve_topk_count(kwargs.get("k", func_argument_default("topk", "k")))
    else:
        check_function_arguments(funcname, kwargs)
    # the caller's dtype is the dtype of the answer, a derived one holds the fill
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
    # the rows of the call, skipped ones included: the dtype of a sum is
    # derived from them, as in every backend - from the arguments, not from
    # the labels
    n_rows = len(group_idx)
    # a narrower integer dtype is cast into, with the range checked: the call
    # is answered in the dtype derived from the values first (#318)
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

            return answer_with_placeholders(compute, narrowing, funcname, fill_value)
        dtype = narrowing.computing
    # the rows of a skipped negative label: in no group, and out of the call
    keep = None
    if skip_negative_idx:
        group_idx, a, keep = drop_skipped_rows(group_idx, a)

    if group_idx.dtype == np.dtype("uint64"):
        # Force conversion to signed int, to avoid issues with bincount etc later
        group_idx = group_idx.astype(int)

    if funcname == "topk":
        # checked before the operation runs, so an unanswerable call says so
        # before other complaints, and the temporal path matches the numeric one
        check_topk_input(ndim_idx)

    # the positions of an unsigned dtype are found in intp, and take the dtype
    # and the fill of the caller once shaped
    dtype, fill_value, unsigned_positions = resolve_positions_dtype(funcname, dtype, fill_value)

    # temporal dtypes run on their int64 ticks; only the package's own
    # functions go through the temporal op, not a caller's callable
    if temporal_op is not None and is_temporal_input(a):
        if answers_position(funcname):
            # the default of a position is no value of the input: resolved
            # here, it marks the absent groups as it does for numbers, and
            # the unraveling of the positions along an axis tells them apart
            fill_value = resolve_fill_value(funcname, fill_value, np.dtype(np.intp))
        check_temporal_position_fill(funcname, fill_value, dtype)
        marker = position_marker(validated, fill_value)
        ret, answered_fill = temporal_op(
            group_idx,
            a,
            flat_size,
            marker if keep is None else skipped_rows_marker(funcname, marker),
            dtype,
            order=order,
            **kwargs,
        )
        if marker is fill_value:
            # the fill value as the temporal operation read it - where the
            # mark of the positions stood in for it, it stays the caller's
            fill_value = fill_after_skipping(funcname, fill_value, answered_fill, keep)
        # the mark of an absent group, of the fill value the operation resolved
        ret = restore_skipped_rows(ret, keep, funcname, fill_value, position_marker(validated, fill_value))
    elif not isinstance(funcname, str):
        # a caller's callable: the requested dtype is the one it gets; the
        # fill assumes a floating result without one, so a nan default does
        # not come out as a 0
        fill_value = resolve_fill_value(funcname, fill_value, dtype)
        ret = op(group_idx, a, flat_size, fill_value=fill_value, dtype=dtype, **kwargs)
    else:
        # a known function: the nan variants drop the nans of the input first
        if funcname.startswith("nan"):
            a, group_idx = _drop_nans(funcname, a, group_idx)

        a = widen_strings(a, funcname, fill_value, dtype)
        # the overflow guess counts the rows of the call - the values of its
        # ladder hold no nan to filter; flat_size counts output groups and
        # can be much smaller
        dtype = resolve_answer_dtype(dtype, funcname, a, n_rows)
        # the kind of a fill value is asked of the values and not of the
        # answer: no count, no position and no tick of another kind is a date
        check_fill_kind(fill_value, getattr(a, "dtype", None))
        dtype, fill_value = resolve_dtype_and_fill(funcname, dtype, fill_value, requested)
        marker = position_marker(validated, fill_value)
        op_fill = marker if keep is None else skipped_rows_marker(funcname, marker)
        ret = op(group_idx, a, flat_size, fill_value=op_fill, dtype=dtype, **kwargs)
        ret = restore_skipped_rows(ret, keep, funcname, fill_value, marker)

    if ndim_idx <= 1 and funcname == "topk":
        # shape is (size, k), not one-out-per-in
        check_topk_shape(ret, flat_size, kwargs["k"])
    ret = shape_answer(ret, validated, fill_value, order, axis, funcname)
    ret = cast_unsigned_positions(ret, unsigned_positions)
    if narrowing is not None:
        ret = cast_into_requested(ret, narrowing.requested)
    return ret
