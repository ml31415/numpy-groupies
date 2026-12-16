"""The shapes of the answers and the validation of the input of a call:
lists, duck arrays and scalars are narrowed to the arrays the signatures
of the package name.
"""

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_duck_array
from numpy_groupies.fills import resolve_fill_value
from numpy_groupies.functions import answers_one_per_item, answers_position
from numpy_groupies.typing import AFillValue, AResult, AScalar, RavelOrder, ValidatedInput
from numpy_groupies.validation import (
    EMPTY_GROUP_IDX,
    GROUP_IDX_TOO_MANY_DIMS,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    NON_INTEGER_GROUP_IDX,
    OUTPUT_SIZE_NOT_SCALAR,
    TOO_LARGE_FOR_SIZE,
    DefaultFillMarker,
    count_groups,
    is_integer_dtype,
)


def check_nton_shape(
    ret: npt.NDArray[np.generic],
    size: int | tuple[int, ...] | npt.NDArray[np.integer],
    func: str | Callable[..., AScalar],
) -> None:
    """Complain early when a one-out-per-in function would have to fill a hole
    (``sort``, ``cumulative``) - otherwise numpy reports a plain reshape error.
    """
    # np.prod takes an int as it is, a tuple or an array of ints
    prod = int(np.prod(size))
    if ret.size != prod:
        name = getattr(func, "__name__", func)
        raise ValueError(
            f"'{name}' gives one value per input item and cannot fill the "
            f"{prod - ret.size} absent group entries of size {_size_tuple(size)}"
        )


def reads_as_position(fill_value: AFillValue) -> bool:
    """Whether a fill value equals some position: an integer that is not
    negative - a bool as well, ``True == 1`` (a float a position refuses,
    ``fills.check_position_or_count_fill``).  Where a position and the fill of an
    absent group come out of the same operation, only a value that is no
    position tells them apart.  A duration is no integer here, though numpy
    counts it among them: the temporal operation refuses it as the fill of a
    position, and it has to reach it as it is."""
    return (
        isinstance(fill_value, (int, np.integer, np.bool_))
        and not isinstance(fill_value, np.timedelta64)
        and bool(fill_value >= 0)
    )


def position_marker(validated: ValidatedInput, fill_value: AFillValue) -> AFillValue:
    """What marks the absent groups of an operation whose positions are
    unraveled afterwards: the fill value itself, unless it could be a position.

    The positions an arg reduction finds along an axis are positions in the
    raveled values, and ``shape_answer`` unravels all of them but the ones of
    the absent groups - which it can only tell apart by their value.  A fill
    value that is a position somewhere (a five, where the values have six
    places, or a bool equal to one - ``reads_as_position``) would
    be taken for the answer of an absent group, so the operation
    marks its absent groups with -1 then, which is no position, and the fill
    value is written behind the unraveling.
    """
    if validated.unravel_shape is not None and reads_as_position(fill_value):
        return -1
    return fill_value


# the unsigned dtype and the fill of the caller of positions found in intp
UnsignedPositions = tuple[np.dtype, AFillValue]


def resolve_positions_dtype(
    func_name: object, dtype: npt.DTypeLike | None, fill_value: AFillValue
) -> tuple[npt.DTypeLike | None, AFillValue, UnsignedPositions | None]:
    """The dtype and the fill the operation of a call answers in, and the
    unsigned dtype and the fill of the caller its positions take once they
    are shaped (``cast_unsigned_positions``) - ``None`` for every other call.

    No unsigned dtype holds -1, the mark of an absent group beside the
    positions (``skipped_rows_marker``, ``position_marker``), and intp holds no
    fill beyond int64: the positions of an unsigned dtype are found in intp,
    with -1 for every absent group (#313, #315).  The fill was checked
    against the dtype of the caller before.
    """
    if dtype is None or not answers_position(func_name) or np.dtype(dtype).kind != "u":
        return dtype, fill_value, None
    return np.dtype(np.intp), -1, (np.dtype(dtype), fill_value)


def cast_unsigned_positions(ret: AResult, unsigned_positions: UnsignedPositions | None) -> AResult:
    """The positions found in intp in the unsigned dtype of the caller, its
    fill where they mark an absent group with -1 (``resolve_positions_dtype``)."""
    if unsigned_positions is None:
        return ret
    positions_dtype, positions_fill = unsigned_positions
    absent = cast("npt.NDArray[np.intp]", ret) < 0
    ret = cast("AResult", ret.astype(positions_dtype))
    ret[absent] = cast("AScalar", positions_fill)
    return ret


def drop_skipped_rows(
    group_idx: npt.NDArray[np.integer], a: Any
) -> tuple[npt.NDArray[np.integer], Any, npt.NDArray[np.bool_] | None]:
    """The rows of the flat labels that are in a group, the values of them,
    and the mask of them - None where every row is in a group.

    For the operations that cannot skip a negative label in their own loop:
    the ones of numpy (``np.bincount`` refuses one) and the numpy parts of the
    temporal engine.  The rows of a skipped label are in no group, so the
    operation is asked about the others alone; ``restore_skipped_rows`` gives
    the answer the rows of the input back.
    """
    keep = group_idx >= 0
    if keep.all():
        return group_idx, a, None
    if is_duck_array(a) and getattr(a, "ndim", 0) > 0:
        a = a[keep]
    return group_idx[keep], a, keep


def skipped_rows_marker(func_name: str | Callable[..., AScalar] | None, fill_value: AFillValue) -> AFillValue:
    """The fill value an operation is asked with where rows were dropped: a
    position is one of the rows that are left, and has to tell an absent
    group apart from every position - so -1 marks them where the fill could
    be a position (the default, or a fill that ``reads_as_position`` - a
    bool equal to one as well).  Every other fill goes as it is, and is
    refused where the operation refuses it (a date or a duration for a
    position)."""
    if (
        isinstance(func_name, str)
        and answers_position(func_name)
        and (isinstance(fill_value, DefaultFillMarker) or reads_as_position(fill_value))
    ):
        return -1
    return fill_value


def fill_after_skipping(
    func_name: str | Callable[..., AScalar] | None,
    fill_value: AFillValue,
    answered_fill: AFillValue,
    keep: npt.NDArray[np.bool_] | None,
) -> AFillValue:
    """The fill value of a temporal answer, as the temporal operation read it.

    Where rows were dropped, a position was asked with the mark -1 instead of
    the fill value (``skipped_rows_marker``), and the operation read that
    mark: the fill is the one of the caller then, its default resolved.
    """
    if keep is not None and isinstance(func_name, str) and answers_position(func_name):
        return resolve_fill_value(func_name, fill_value, np.dtype(np.intp))
    return answered_fill


def restore_skipped_rows(
    ret: AResult,
    keep: npt.NDArray[np.bool_] | None,
    func_name: str | Callable[..., AScalar] | None,
    fill_value: AFillValue,
    absent: AFillValue,
) -> AResult:
    """The answer of an operation asked about the rows ``drop_skipped_rows``
    left, for the rows of the input.

    A position is one among the rows that were left: it becomes the one of
    the input, and an absent group - marked with -1 - takes ``absent``.  An
    answer per row has no value for a dropped row: it takes the fill value -
    of a temporal answer the one the temporal operation answered, the fill as
    the answer holds it.  Every other answer is one per group, the same with
    the rows or without.
    """
    if keep is None or not isinstance(func_name, str):
        return ret
    if answers_position(func_name):
        positions = cast("npt.NDArray[np.integer]", ret)
        found = positions >= 0
        # (a position may be asked of in a float dtype)
        positions[found] = np.flatnonzero(keep)[positions[found].astype(np.intp)]
        positions[~found] = cast("int | np.integer | np.bool_", absent)
        return ret
    if answers_one_per_item(func_name):
        row_fill: Any = fill_value
        if not np.isscalar(row_fill):
            # the sort fills no hole of its own, and resolves no scalar fill:
            # an empty string, the zero of a number
            row_fill = "" if ret.dtype.kind in "US" else 0
        full = np.full(keep.shape[0], row_fill, dtype=ret.dtype)
        full[keep] = ret
        return cast("AResult", full)
    return ret


def shape_answer(
    ret: AResult,
    validated: ValidatedInput,
    fill_value: AFillValue,
    order: RavelOrder,
    axis: int | None,
    func: str | Callable[..., AScalar],
) -> AResult:
    """The flat answer of an operation in the shape the call asked for.

    An answer of one dimension is the flat one.  One of more is reshaped to
    the size of the call, and the positions an arg reduction found along an
    axis are positions in the raveled values first: they are unraveled to the
    ones along the axis, the absent groups set aside - the operation was called
    with ``position_marker`` as its fill value, which is how they are told.
    """
    if validated.ndim_idx <= 1:
        return ret
    if validated.unravel_shape is not None:
        # the mark of an absent group cannot, and should not, be unraveled
        mask = ret == position_marker(validated, fill_value)
        ret[mask] = 0
        # the axis is not None whenever the shape to unravel to is known
        assert axis is not None
        # (in the dtype the operation answered in - the unraveling answers intp)
        ret = cast(
            "AResult",
            np.unravel_index(cast("npt.NDArray[np.integer]", ret), validated.unravel_shape)[axis].astype(
                ret.dtype, copy=False
            ),
        )
        ret[mask] = cast("int | np.integer | np.bool_", fill_value)
    check_nton_shape(ret, validated.size, func)
    # numpy takes the shape as an int, a sequence of ints or an array of them
    return cast("AResult", ret.reshape(validated.size, order=order))


def _size_tuple(size: int | tuple[int, ...] | npt.NDArray[np.integer]) -> tuple[int, ...]:
    """The size as a tuple of its dimensions - an int is one dimension."""
    if isinstance(size, tuple):
        return size
    if isinstance(size, int):
        return (size,)
    return tuple(int(s) for s in size)


def _ravel_group_idx(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    axis: int,
    size: Any,
    order: RavelOrder,
    method: str = "ravel",
    skip_negative_idx: bool = False,
) -> tuple[Any, Any]:
    ndim_a = a.ndim
    # broadcast-ready multidimensional indexing - purely a convenience
    size_in = count_groups(group_idx) if size is None else size
    group_idx_in = group_idx
    # the cells of a skipped negative label: they stay a negative index after
    # the raveling, which would make a label of another row of them
    skipped = _skipped_cells(group_idx, a.shape, axis) if skip_negative_idx else None
    if skipped is not None:
        group_idx_in = np.where(group_idx_in < 0, 0, group_idx_in)
    # the labels are collected per input dimension before ravel_multi_index folds them
    labels: list[npt.NDArray[np.integer]] = []
    size = []
    ravel = method == "ravel"
    for ii, s in enumerate(a.shape):
        if ravel:
            if ii == axis:
                ii_idx = group_idx_in
                if ii_idx.ndim == 1:
                    # 1d labels only carry the axis dimension - reshape so
                    # that ravel_multi_index broadcasts them against the
                    # arange-pieces of the other dimensions
                    ii_shape = [1] * ndim_a
                    ii_shape[ii] = s
                    ii_idx = ii_idx.reshape(ii_shape)
            else:
                ii_shape = [1] * ndim_a
                ii_shape[ii] = s
                ii_idx = np.arange(s).reshape(ii_shape)
            labels.append(ii_idx)
        size.append(size_in if ii == axis else s)
    # ravel or offset the labels, and return
    if ravel and skipped is not None and size_in == 0:
        # every label is skipped: there is no group to ravel into
        group_idx = np.full(a.shape, -1, dtype=np.intp)
    elif ravel:
        group_idx = np.ravel_multi_index(labels, size, order=order, mode="raise")
    elif method == "offset":
        group_idx = _offset_labels(group_idx_in, a.shape, axis, order, size_in)
    if skipped is not None:
        group_idx = np.where(skipped, -1, group_idx)
    return group_idx, size


def _count_groups_per_row(group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.intp]:
    """``validation.count_groups`` of every row of labels - the size of every
    dimension of the answer of a row of labels per dimension."""
    largest = np.max(group_idx, axis=1)
    if group_idx.dtype.kind != "u":
        # (an unsigned label is never negative)
        largest = np.maximum(largest, -1)
    return cast("npt.NDArray[np.intp]", largest.astype(np.intp) + 1)


def _skipped_cells(
    group_idx: npt.NDArray[np.integer], shape: tuple[int, ...], axis: int
) -> npt.NDArray[np.bool_] | None:
    """The cells of the values whose label along the axis is negative, None where none is."""
    negative = group_idx < 0
    if not negative.any():
        return None
    if negative.ndim == 1:
        # the labels of the axis, the same for every cell across it
        cells = [1] * len(shape)
        cells[axis] = negative.shape[0]
        negative = negative.reshape(cells)
    return np.broadcast_to(negative, shape)


def _offset_labels(
    group_idx: npt.NDArray[np.integer], inshape: tuple[int, ...], axis: int, order: RavelOrder, size: int
) -> npt.NDArray[np.integer]:
    """Offset group labels by dimension, for reductions over a subset of the
    dimensions of group_idx (reduction dimensions flattened into the last one).
    From https://stackoverflow.com/questions/46256279
    """

    group_idx = np.broadcast_to(group_idx, inshape)
    if axis not in (-1, len(inshape) - 1):
        group_idx = np.moveaxis(group_idx, axis, -1)
    newshape = group_idx.shape[:-1] + (-1,)

    group_idx = group_idx + np.arange(np.prod(newshape[:-1]), dtype=int).reshape(newshape) * size
    if axis not in (-1, len(inshape) - 1):
        return np.moveaxis(group_idx, -1, axis)
    return group_idx


def validate_input(
    # the unvalidated user input, narrowed down by this function
    group_idx: Any,
    a: Any,
    size: Any = None,
    order: RavelOrder = "C",
    axis: int | None = None,
    check_bounds: bool = True,
    func_name: str | None = None,
    skip_negative_idx: bool = False,
) -> ValidatedInput:
    """Extensive checking of group_idx and a; convert ndim-indexing to 1d.

    ``func_name`` is the resolved name of the function - ``arg``-reductions
    and the one-out-per-item answers (``cumulative``, ``sort``) are special-cased;
    no name (a custom callable) is neither.

    ``skip_negative_idx`` lets a negative label through: its row is in no group.
    The flat labels hold a negative index for it - a row of labels per
    dimension does where any of its labels is negative - and a size that is
    not given is set by the largest label that is not negative.
    """
    if not isinstance(a, (int, float, complex)) and not is_duck_array(a):
        a = np.asanyarray(a)

    if len(group_idx) == 0:
        raise ValueError(EMPTY_GROUP_IDX)
    if not is_duck_array(group_idx):
        group_idx = np.asanyarray(group_idx)

    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)

    # the two shape questions of a call without an axis come before the questions
    # of what the two arguments are made of, and in the same order in every
    # backend: the values are one-dimensional, and the labels reach at most one
    # row per dimension of the answer - a row per dimension is as deep as labels
    # ever go, and a dimension beyond that names no group
    if axis is None:
        if ndim_a > 1:
            raise ValueError("a must be scalar or 1 dimensional, use .ravel to flatten. Alternatively specify axis.")
        if ndim_idx > 2:
            raise ValueError(GROUP_IDX_TOO_MANY_DIMS)

    # equivalent to np.issubdtype(group_idx.dtype, np.integer), just cheaper
    if not is_integer_dtype(group_idx.dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)

    # This check works for multidimensional indexing as well
    if check_bounds and not skip_negative_idx and np.any(group_idx < 0):
        raise ValueError(NEGATIVE_INDICES)

    if axis is not None:
        return _validate_along_axis(group_idx, a, size, order, axis, func_name, skip_negative_idx)
    return _validate_labels(group_idx, a, size, order, check_bounds, skip_negative_idx)


def _validate_along_axis(
    group_idx: Any,
    a: Any,
    size: Any,
    order: RavelOrder,
    axis: int,
    func_name: str | None,
    skip_negative_idx: bool = False,
) -> ValidatedInput:
    """The input of a call with an axis: the labels of one dimension become
    labels of every dimension of the values, the groups along the axis."""
    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)
    if axis >= ndim_a or axis < -ndim_a:
        raise ValueError("axis arg too large for np.ndim(a)")
    axis = axis if axis >= 0 else ndim_a + axis  # negative indexing
    if ndim_idx > 1:
        # multidimensional group labels, e.g. per row - broadcast across
        # the non-axis dimensions of a (issue #74)
        if ndim_idx != ndim_a:
            raise ValueError("when using axis arg, group_idx must be 1d, or of the same dimensionality as a")
        try:
            group_idx = np.broadcast_to(group_idx, a.shape)
        except ValueError as err:
            raise ValueError(
                f"group_idx with shape {group_idx.shape} cannot be broadcast to a with shape {a.shape}"
            ) from err
        ndim_idx = 1
    if group_idx.ndim == 1 and a.shape[axis] != group_idx.shape[0]:
        raise ValueError("a.shape[axis] doesn't match length of group_idx.")
    if size is not None and not np.isscalar(size):
        raise NotImplementedError("when using axis arg, size must be None or scalar.")
    if not skip_negative_idx and np.any(group_idx < 0):
        # asked of every backend, as the one below: the labels of a row are
        # offset into the groups of the row, and a negative one would be a
        # group of the row before, where no kernel can tell it from one
        raise ValueError(NEGATIVE_INDICES)
    if size is not None:
        # asked of every backend: a label beyond the size of its own row
        # would be a group of the next one, where no kernel can tell it from
        # a label that belongs there
        scalar_size = cast("int | float | np.number", size)
        if np.any(group_idx > scalar_size - 1):
            raise ValueError(TOO_LARGE_FOR_SIZE.format(size=scalar_size))
    is_form_3 = ndim_a > 1
    orig_shape = a.shape if is_form_3 else group_idx.shape
    # one-dimensional values have nothing to unravel: a position in the raveled
    # values is the one along the axis, and ``shape_answer`` returns before it
    # writes the fill value behind the mark of an absent group (#241)
    unravel_shape = orig_shape if answers_position(func_name) and is_form_3 else None

    method = "offset" if axis == ndim_a - 1 and order == "C" else "ravel"
    group_idx, size = _ravel_group_idx(
        group_idx, a, axis, size, order, method=method, skip_negative_idx=skip_negative_idx
    )
    flat_size = np.prod(size)
    ndim_idx = ndim_a
    one_to_one = is_form_3 and answers_one_per_item(func_name)
    size = orig_shape if one_to_one else size
    ravel_order = order if one_to_one else "C"
    return ValidatedInput(
        group_idx.ravel(order=ravel_order),
        a.ravel(order=ravel_order),
        flat_size,
        ndim_idx,
        size,
        unravel_shape,
    )


def _validate_labels(
    group_idx: Any,
    a: Any,
    size: Any,
    order: RavelOrder,
    check_bounds: bool,
    skip_negative_idx: bool = False,
) -> ValidatedInput:
    """The input of a call without an axis: flat labels, or a row of labels
    per dimension of the answer, raveled into flat ones."""
    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)
    if ndim_idx == 1:
        if size is None:
            size = count_groups(group_idx)
        else:
            if not np.isscalar(size):
                raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
            # the comparison below needs a number
            scalar_size = cast("int | float | np.number", size)
            if check_bounds and np.any(group_idx > scalar_size - 1):
                raise ValueError(TOO_LARGE_FOR_SIZE.format(size=scalar_size))
        flat_size = size
    else:
        # a value whose label of any dimension is negative is in no group:
        # none of its labels sets a size, nor is checked against one
        skipped = (group_idx < 0).any(axis=0) if skip_negative_idx else None
        if skipped is not None and not skipped.any():
            skipped = None
        if skipped is not None:
            group_idx = np.where(skipped, -1, group_idx)
        if size is None:
            size = _count_groups_per_row(group_idx)
        else:
            if np.isscalar(size):
                raise ValueError(f"output size must be of length {len(group_idx)}")
            if len(size) != len(group_idx):
                raise ValueError(f"{len(size)} sizes given, but {len(group_idx)} output dimensions specified in index")
        if skipped is None:
            group_idx = np.ravel_multi_index(group_idx, size, order=order, mode="raise")
        elif skipped.all():
            # (no value is left to ravel - and a dimension of no group, too)
            group_idx = np.full(group_idx.shape[1], -1, dtype=np.intp)
        else:
            group_idx = np.ravel_multi_index(np.where(skipped, 0, group_idx), size, order=order, mode="raise")
            group_idx[skipped] = -1
        flat_size = np.prod(size)

    if not (ndim_a == 0 or len(a) == group_idx.size):
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)

    return ValidatedInput(group_idx, a, flat_size, ndim_idx, size, None)
