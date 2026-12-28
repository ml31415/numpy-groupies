"""The validation of the input of a call (lists, duck arrays and scalars narrowed to arrays) and the
shapes of the results."""

import math
from collections.abc import Callable, Sequence
from typing import Any, SupportsInt, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_duck_array
from numpy_groupies.fills import resolve_fill_value
from numpy_groupies.functions import has_one_result_per_item, has_position_result
from numpy_groupies.typing import AFillValue, AResult, AScalar, RavelOrder, ValidatedInput
from numpy_groupies.validation import (
    AXIS_GROUP_IDX_NDIM,
    AXIS_GROUP_IDX_NOT_BROADCAST,
    AXIS_LENGTH_MISMATCH,
    AXIS_SIZE_NOT_SCALAR,
    AXIS_TOO_LARGE,
    GROUP_IDX_TOO_MANY_DIMS,
    INT64_MAX,
    LENGTH_MISMATCH_OR_SCALAR,
    NEGATIVE_INDICES,
    NON_INTEGER_GROUP_IDX,
    ONE_PER_ITEM_NO_PLACE,
    OUTPUT_SIZE_DIMENSIONS,
    OUTPUT_SIZE_LENGTH,
    OUTPUT_SIZE_NOT_SCALAR,
    RESULT_BEYOND_MEMORY,
    TOO_LARGE_FOR_SIZE,
    VALUES_MASKED,
    VALUES_NOT_ONE_DIMENSIONAL,
    DefaultFillMarker,
    OutOfRangeError,
    check_group_idx_rows,
    check_labels_fit_dimensions,
    check_result_fits_memory,
    check_size_fits_memory,
    check_topk_shape,
    count_groups,
    has_no_fill,
    is_integer_dtype,
    is_result_beyond_memory,
    object_column_refusal,
)


def is_masked(values: Any) -> bool:
    """Whether the values are a masked array, or a list or a tuple that holds one: ``(labels, np.ma.array(labels))``."""
    if isinstance(values, (list, tuple)):
        # (the first item tells rows from numbers and strings, which are not looked at one by one; of the rows the types
        # are asked for: one pass)
        is_of_rows = len(values) > 0 and hasattr(values[0], "__len__") and not isinstance(values[0], (str, bytes))
        return is_of_rows and any(issubclass(row_type, np.ma.MaskedArray) for row_type in set(map(type, values)))
    return isinstance(values, np.ma.MaskedArray)


def check_not_masked(array: Any, other: Any = None) -> None:
    """Refuse a masked array, whatever its dtype and whether an item of it is masked, also inside a list or a tuple:
    numpy and the kernels compute with what lies below the mask.  Asked of the arrays as the caller gave them (the
    array numpy makes of a list has no mask), of the labels and the values at once: a call for each costs the smallest
    calls."""
    # (an array of numpy itself is none)
    if (type(array) is not np.ndarray and is_masked(array)) or (type(other) is not np.ndarray and is_masked(other)):
        raise NotImplementedError(VALUES_MASKED)


def cast_into_native_order(x: Any) -> Any:
    """An array of a non-native byte order cast into the native one, anything else as it is (a native
    array without a copy).  Numba compiles no other byte order.  ``array([1], dtype='>i8')`` becomes
    ``array([1])``.
    """
    try:
        if x.dtype.isnative:
            return x
    except AttributeError:
        # no array, or a dtype of another library
        return x
    return x.astype(x.dtype.newbyteorder("="))


def are_strings(values: npt.NDArray[np.object_]) -> bool:
    """Whether the objects of an array of one dimension are strings, all of them: one pass that asks for their types."""
    return all(issubclass(value_type, str) for value_type in set(map(type, values)))


def resolve_value_column(a: Any) -> Any:
    """The values of a call in native byte order, an object column cast into numpy's dtype of strings;
    any other values as they are.

    A column of another byte order is cast into the native one, so every implementation answers it as the
    native column of the same values: numba compiles no other byte order, and numpy's ``lexsort``
    misorders strings of it (numpy/numpy#33747).  ``array([2.5], dtype='>f8')`` becomes
    ``array([2.5])``.

    An object column is taken as a column of strings only: one pass over it asks for the types of its
    values, and the first value of another type is refused with a ``TypeError``; a column of strings is
    cast into the width of the longest of them, found by a second pass.  ``["b", "a"]`` as objects
    becomes ``array(['b', 'a'], dtype='<U1')``, ``["b", None]`` is refused.
    """
    dtype = getattr(a, "dtype", None)
    if not getattr(dtype, "isnative", True):
        return cast_into_native_order(a)
    if getattr(dtype, "kind", None) != "O":
        return a
    check_not_masked(a)
    values = np.asarray(a)
    flat = values.ravel()
    if not are_strings(flat):
        raise object_column_refusal(next(value for value in flat if not isinstance(value, str)))
    # (cast into the width of the longest string: faster than numpy's own search for it)
    return values.astype(f"<U{max(map(len, flat), default=1)}")


def read_values(a: Any) -> Any:
    """The values of a call as its entry asks them (``entry.resolve_call_arguments``): values of a dtype as
    ``resolve_value_column`` reads them, a sequence or a python number as the array numpy reads of it - a list
    is the array of it, a python number the array of no dimension.

    A sequence or a number numpy reads as objects, or not at all, stays as it is: it is refused after the fill
    and the arguments are checked (``resolve_values``).  ``[1, 2]`` becomes ``array([1, 2])``, ``5`` becomes
    ``array(5)``, ``[1, None]`` and ``2**70`` stay.
    """
    dtype = getattr(a, "dtype", None)
    if dtype is not None:
        if getattr(dtype, "isnative", True) and getattr(dtype, "kind", None) != "O":
            # (the array of most calls, as it is: no call of ``resolve_value_column`` on every call)
            return a
        return resolve_value_column(a)
    try:
        values = np.asanyarray(a)
    except (TypeError, ValueError):
        return a
    return a if values.dtype.kind == "O" else values


def resolve_values(a: Any) -> Any:
    """The values of a call as an array: a sequence or a number numpy reads as objects follows the rule of an
    object column (``resolve_value_column``); an array and a duck array as they are.
    """
    if is_duck_array(a):
        return a
    return resolve_value_column(np.asanyarray(a))


def check_nton_shape(
    ret: npt.NDArray[np.generic],
    size: int | tuple[int, ...] | npt.NDArray[np.integer],
    func: str | Callable[..., AScalar],
) -> None:
    """Refuse an answer per item (``sort``, ``cumsum``) of more or fewer values than the size has cells, before
    numpy's reshape error."""
    n_cells = int(np.prod(size))
    if ret.size != n_cells:
        name = getattr(func, "__name__", func)
        raise ValueError(
            ONE_PER_ITEM_NO_PLACE.format(func=name, n_values=ret.size, n_cells=n_cells, size=_size_tuple(size))
        )


def reads_as_position(fill_value: AFillValue) -> bool:
    """Whether a fill value could be a position: a non-negative integer, a bool too (``True == 1``),
    never a duration (the temporal operation refuses it as a position fill)."""
    return (
        isinstance(fill_value, (int, np.integer, np.bool_))
        and not isinstance(fill_value, np.timedelta64)
        and bool(fill_value >= 0)
    )


def position_marker(validated: ValidatedInput, fill_value: AFillValue) -> AFillValue:
    """The fill value that marks the absent groups of an operation whose positions are unraveled
    afterwards: ``-1`` where the fill could be a position (``reads_as_position``), the fill itself
    otherwise.  ``shape_result`` tells absent groups by this value and writes the fill after unraveling.
    """
    if validated.unravel_shape is not None and reads_as_position(fill_value):
        return -1
    return fill_value


# the unsigned dtype and the fill of the caller of positions found in intp
UnsignedPositions = tuple[np.dtype, AFillValue]


def resolve_positions_dtype(
    func_name: object, dtype: npt.DTypeLike | None, fill_value: AFillValue
) -> tuple[npt.DTypeLike | None, AFillValue, UnsignedPositions | None]:
    """The dtype and fill an operation answers in, plus ``(dtype, fill)`` of the caller for
    ``cast_unsigned_positions``; ``None`` for every call but positions asked in an unsigned dtype.
    No unsigned dtype holds -1, the mark of an absent group, so those are found in intp.
    """
    if dtype is None or not has_position_result(func_name) or np.dtype(dtype).kind != "u":
        return dtype, fill_value, None
    return np.dtype(np.intp), -1, (np.dtype(dtype), fill_value)


def cast_unsigned_positions(ret: AResult, unsigned_positions: UnsignedPositions | None) -> AResult:
    """The positions found in intp cast into the caller's unsigned dtype, -1 replaced by its fill."""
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
    """The labels of the rows in a group, their values, and the mask of them (None where all are).

    For operations that cannot skip a negative label themselves: numpy's (``np.bincount``) and the
    numpy parts of the temporal operation (``temporal.build_temporal_op``).  ``restore_skipped_rows`` gives the
    result the rows back.
    """
    keep = group_idx >= 0
    if keep.all():
        return group_idx, a, None
    if is_duck_array(a) and getattr(a, "ndim", 0) > 0:
        a = a[keep]
    return group_idx[keep], a, keep


def skipped_rows_marker(func_name: str | Callable[..., AScalar] | None, fill_value: AFillValue) -> AFillValue:
    """The fill an operation is asked with where rows were dropped: ``-1`` for a position whose fill
    could be a position (the default, or ``reads_as_position``), every other fill as it is."""
    if (
        isinstance(func_name, str)
        and has_position_result(func_name)
        and (isinstance(fill_value, DefaultFillMarker) or reads_as_position(fill_value))
    ):
        return -1
    return fill_value


def fill_after_skipping(
    func_name: str | Callable[..., AScalar] | None,
    fill_value: AFillValue,
    fill_in_result: AFillValue,
    keep: npt.NDArray[np.bool_] | None,
) -> AFillValue:
    """The fill of a temporal result: the caller's fill, its default resolved, where a position was asked
    with the mark -1 (``skipped_rows_marker``), else ``fill_in_result``, the fill the operation read."""
    if keep is not None and isinstance(func_name, str) and has_position_result(func_name):
        return resolve_fill_value(func_name, fill_value, np.dtype(np.intp))
    return fill_in_result


def restore_skipped_rows(
    ret: AResult,
    keep: npt.NDArray[np.bool_] | None,
    func_name: str | Callable[..., AScalar] | None,
    fill_value: AFillValue,
    absent: AFillValue,
    values: Any,
) -> AResult:
    """The answer for the rows of the input, after ``drop_skipped_rows`` of ``values``.

    A position becomes the one of the input, an absent group (-1) takes ``absent``; an answer per row
    takes the fill value for dropped rows, and the sort, which takes no fill, their own values; every other
    answer is unchanged.
    """
    if keep is None or not isinstance(func_name, str):
        return ret
    if has_position_result(func_name):
        positions = cast("npt.NDArray[np.integer]", ret)
        found = positions >= 0
        # (a position may be asked of in a float dtype)
        positions[found] = np.flatnonzero(keep)[positions[found].astype(np.intp)]
        positions[~found] = cast("int | np.integer | np.bool_", absent)
        return ret
    if has_one_result_per_item(func_name):
        if has_no_fill(func_name):
            full = np.array(values, dtype=ret.dtype)
        else:
            full = np.full(keep.shape[0], fill_value, dtype=ret.dtype)
        full[keep] = ret
        return cast("AResult", full)
    return ret


def shape_result(
    ret: AResult,
    validated: ValidatedInput,
    fill_value: AFillValue,
    order: RavelOrder,
    axis: int | None,
    func: str | Callable[..., AScalar],
) -> AResult:
    """The flat answer of an operation in the shape the call asked for.

    Positions found along an axis are unraveled to the ones along the axis; the absent groups,
    marked by ``position_marker``, take the fill value.
    """
    if validated.ndim_idx <= 1:
        return ret
    if validated.unravel_shape is not None:
        mask = ret == position_marker(validated, fill_value)
        found = ~mask
        # the axis is not None whenever the shape to unravel to is known
        assert axis is not None
        # the positions found alone: an absent group names none, and empty values have none to unravel
        # into (written in the dtype the operation answered in - the unraveling answers intp)
        ret[found] = np.unravel_index(cast("npt.NDArray[np.integer]", ret[found]), validated.unravel_shape)[axis]
        ret[mask] = cast("int | np.integer | np.bool_", fill_value)
    check_nton_shape(ret, validated.size, func)
    return cast("AResult", ret.reshape(validated.size, order=order))


def finish_result(
    ret: AResult,
    validated: ValidatedInput,
    fill_value: AFillValue,
    order: RavelOrder,
    axis: int | None,
    func: str | Callable[..., AScalar],
    *,
    unsigned_positions: UnsignedPositions | None = None,
    topk_count: int | None = None,
) -> AResult:
    """The flat answer of an operation as the call returns it, before a cast into a narrower dtype asked for:
    a topk of flat labels checked for a row of ``topk_count`` values a group (``validation.check_topk_shape``),
    the answer shaped (``shape_result``), and positions found in intp cast into the unsigned dtype of the caller
    (``cast_unsigned_positions``).
    """
    if topk_count is not None and validated.ndim_idx <= 1:
        check_topk_shape(ret, validated.flat_size, topk_count)
    ret = shape_result(ret, validated, fill_value, order, axis, func)
    return cast_unsigned_positions(ret, unsigned_positions)


def _size_tuple(size: int | tuple[int, ...] | npt.NDArray[np.integer]) -> tuple[int, ...]:
    """The size as a tuple of its dimensions - an int is one dimension."""
    if isinstance(size, tuple):
        return size
    if isinstance(size, int):
        return (size,)
    return tuple(int(s) for s in size)


def _check_cells_fit_memory(
    dims: Sequence[SupportsInt], func_name: str | None, group_idx: npt.NDArray[np.integer] | None = None
) -> None:
    """Refuse a result of the dimensions ``dims`` whose cells would not fit the machine's memory limit at one
    byte each, and so in no dtype, before ``np.ravel_multi_index`` counts them in intp and refuses them in
    numpy's words; ``check_call_result_fits_memory`` asks again with the bytes of the answer.  Labels
    ``[[0, 2**63], [0, 1]]`` of uint64 ask for ``2**64 + 2`` cells.

    A result per row has no cell per group, but its labels are numbered in the cells as well: it is refused
    the same way only where intp does not number them, as the numbering would fail or wrap.  With the labels
    of two dimensions ``group_idx`` and a size of the caller, a label beyond its dimension is refused first.
    """
    # (counted in python: numpy's product of the dimensions wraps)
    n_cells = math.prod(int(dim) for dim in dims)
    if has_one_result_per_item(func_name):
        is_beyond = n_cells > INT64_MAX
    else:
        is_beyond = is_result_beyond_memory(n_cells, 1)
    if not is_beyond:
        return
    if group_idx is not None:
        # (the labels are scanned for it only on the way to the refusal)
        check_labels_fit_dimensions(group_idx, dims)
    raise OutOfRangeError(RESULT_BEYOND_MEMORY)


def _ravel_labels_of_two_dimensions(
    group_idx: npt.NDArray[np.integer], size: Sequence[int], order: RavelOrder
) -> npt.NDArray[np.intp]:
    """The labels of two dimensions, a row per dimension of the size, raveled to flat ones in ``order``.
    A label beyond its dimension is refused in the words of the package, not numpy's.
    """
    try:
        return cast("npt.NDArray[np.intp]", np.ravel_multi_index(group_idx, size, order=order, mode="raise"))
    except ValueError:
        # (the labels are scanned for it only where numpy refused them: a scan before would cost every call)
        check_labels_fit_dimensions(group_idx, size)
        raise


def _shape_labels_of_dimension(
    group_idx: npt.NDArray[np.integer], dim: int, length: int, axis: int, ndim: int
) -> npt.NDArray[np.integer]:
    """The labels of one dimension of the values, shaped to broadcast against the others: the group labels along
    the axis, the positions along every other dimension."""
    shape = [1] * ndim
    shape[dim] = length
    if dim != axis:
        return np.arange(length).reshape(shape)
    if group_idx.ndim == 1:
        # broadcast 1d labels against the other dimensions
        return group_idx.reshape(shape)
    return group_idx


def _ravel_group_idx(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    axis: int,
    n_groups: Any,
    order: RavelOrder,
    is_offset: bool = False,
    skip_negative_idx: bool = False,
) -> tuple[Any, Any]:
    # the cells of a skipped negative label, which raveling would put into another row
    skipped = _skipped_cells(group_idx, a.shape, axis) if skip_negative_idx else None
    group_idx_in = group_idx if skipped is None else np.where(group_idx < 0, 0, group_idx)
    size = [n_groups if dim == axis else length for dim, length in enumerate(a.shape)]
    if is_offset:
        group_idx = _offset_labels(group_idx_in, a.shape, n_groups)
    elif skipped is not None and n_groups == 0:
        # every label is skipped: there is no group to ravel into
        group_idx = np.full(a.shape, -1, dtype=np.intp)
    else:
        # the labels are collected per input dimension before ravel_multi_index folds them
        labels = [
            _shape_labels_of_dimension(group_idx_in, dim, length, axis, a.ndim) for dim, length in enumerate(a.shape)
        ]
        group_idx = np.ravel_multi_index(labels, size, order=order, mode="raise")
    if skipped is not None:
        group_idx = np.where(skipped, -1, group_idx)
    return group_idx, size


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


def _offset_labels(group_idx: npt.NDArray[np.integer], inshape: tuple[int, ...], size: int) -> npt.NDArray[np.integer]:
    """The group labels offset by dimension, for reductions along the last axis
    of the values (the other dimensions flattened in front of it).
    From https://stackoverflow.com/questions/46256279
    """

    group_idx = np.broadcast_to(group_idx, inshape)
    # (the length 1 of the last dimension spelled out: numpy cannot infer -1 for an empty input)
    newshape = group_idx.shape[:-1] + (1,)
    return group_idx + np.arange(np.prod(newshape[:-1]), dtype=int).reshape(newshape) * size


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
    """The checked input of a call (``ValidatedInput``), with labels of more dimensions raveled to flat ones.

    ``func_name`` is the resolved name (None for a callable); positions and answers per item are
    shaped by it.  ``skip_negative_idx`` keeps a row with a negative label out of every group (a row
    of labels per dimension where any is negative); without ``size`` the largest other label sets it.
    The values are read already (``resolve_values``), and ``size`` checked for an integer
    (``validation.check_size_is_integer``).
    """
    if not is_duck_array(group_idx):
        # an empty sequence holds no label to take a dtype from: it is the empty labels, not floats
        group_idx = np.asanyarray(group_idx) if len(group_idx) else np.empty(0, dtype=np.intp)

    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)

    # shape checks of a call without axis, same order in every implementation: values 1-D, labels at most 2-D
    if axis is None:
        if ndim_a > 1:
            raise ValueError(VALUES_NOT_ONE_DIMENSIONAL)
        if ndim_idx > 2:
            raise ValueError(GROUP_IDX_TOO_MANY_DIMS)
        check_group_idx_rows(group_idx.shape)

    # equivalent to np.issubdtype(group_idx.dtype, np.integer), just cheaper
    if not is_integer_dtype(group_idx.dtype):
        raise TypeError(NON_INTEGER_GROUP_IDX)

    if check_bounds and not skip_negative_idx and np.any(group_idx < 0):
        raise ValueError(NEGATIVE_INDICES)

    if axis is not None:
        return _validate_along_axis(group_idx, a, size, order, axis, func_name, skip_negative_idx, check_bounds)
    return _validate_labels(group_idx, a, size, order, check_bounds, func_name, skip_negative_idx)


def _validate_along_axis(
    group_idx: Any,
    a: Any,
    size: Any,
    order: RavelOrder,
    axis: int,
    func_name: str | None,
    skip_negative_idx: bool = False,
    negatives_checked: bool = False,
) -> ValidatedInput:
    """The input of a call with an axis: the labels of one dimension become
    labels of every dimension of the values, the groups along the axis.
    ``negatives_checked``: ``validate_input`` refused a negative label already."""
    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)
    if axis >= ndim_a or axis < -ndim_a:
        raise ValueError(AXIS_TOO_LARGE)
    axis = axis if axis >= 0 else ndim_a + axis  # negative indexing
    if ndim_idx > 1:
        # labels per row, broadcast across the other dimensions
        if ndim_idx != ndim_a:
            raise ValueError(AXIS_GROUP_IDX_NDIM)
        try:
            group_idx = np.broadcast_to(group_idx, a.shape)
        except ValueError as err:
            raise ValueError(AXIS_GROUP_IDX_NOT_BROADCAST.format(idx_shape=group_idx.shape, a_shape=a.shape)) from err
    if group_idx.ndim == 1 and a.shape[axis] != group_idx.shape[0]:
        raise ValueError(AXIS_LENGTH_MISMATCH)
    if size is not None and not np.isscalar(size):
        raise NotImplementedError(AXIS_SIZE_NOT_SCALAR)
    if not skip_negative_idx and not negatives_checked and np.any(group_idx < 0):
        # a negative label would be a group of the previous row
        raise ValueError(NEGATIVE_INDICES)
    if size is not None:
        # a label beyond size would be a group of the next row
        scalar_size = cast("int | float | np.number", size)
        if np.any(group_idx > scalar_size - 1):
            raise ValueError(TOO_LARGE_FOR_SIZE.format(size=scalar_size))
    is_multidim_values = ndim_a > 1
    orig_shape = a.shape if is_multidim_values else group_idx.shape
    # 1-D values have nothing to unravel
    unravel_shape = orig_shape if has_position_result(func_name) and is_multidim_values else None

    n_groups = count_groups(group_idx) if size is None else cast("int | float | np.number", size)
    # the groups along the axis in every cell across it
    _check_cells_fit_memory((*a.shape[:axis], n_groups, *a.shape[axis + 1 :]), func_name)
    is_offset = axis == ndim_a - 1 and order == "C"
    group_idx, size = _ravel_group_idx(
        group_idx, a, axis, n_groups, order, is_offset=is_offset, skip_negative_idx=skip_negative_idx
    )
    flat_size = np.prod(size)
    ndim_idx = ndim_a
    one_to_one = is_multidim_values and has_one_result_per_item(func_name)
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
    func_name: str | None,
    skip_negative_idx: bool = False,
) -> ValidatedInput:
    """The input of a call without an axis: flat labels, or a row of labels per output dimension raveled."""
    ndim_idx = group_idx.ndim
    ndim_a = getattr(a, "ndim", 0)
    if ndim_idx == 1:
        size = flat_size = _resolve_size_of_flat_labels(group_idx, size, check_bounds)
    else:
        group_idx, size = _ravel_rows_of_labels(group_idx, size, order, func_name, skip_negative_idx)
        flat_size = np.prod(size)

    if not (ndim_a == 0 or len(a) == group_idx.size):
        raise ValueError(LENGTH_MISMATCH_OR_SCALAR)

    return ValidatedInput(group_idx, a, flat_size, ndim_idx, size, None)


def _resolve_size_of_flat_labels(group_idx: npt.NDArray[np.integer], size: Any, check_bounds: bool) -> Any:
    """The number of groups of flat labels: ``size``, or counted from the labels."""
    if size is None:
        return count_groups(group_idx)
    if not np.isscalar(size):
        raise ValueError(OUTPUT_SIZE_NOT_SCALAR)
    scalar_size = cast("int | float | np.number", size)
    if check_bounds and np.any(group_idx > scalar_size - 1):
        raise ValueError(TOO_LARGE_FOR_SIZE.format(size=scalar_size))
    return size


def _ravel_rows_of_labels(
    group_idx: npt.NDArray[np.integer], size: Any, order: RavelOrder, func_name: str | None, skip_negative_idx: bool
) -> tuple[npt.NDArray[np.intp], Any]:
    """A row of labels per output dimension raveled to flat labels, and the size of every dimension."""
    # a value with a negative label in any dimension is in no group
    skipped = (group_idx < 0).any(axis=0) if skip_negative_idx else None
    if skipped is not None and not skipped.any():
        skipped = None
    if skipped is not None:
        group_idx = np.where(skipped, -1, group_idx)
    size = _resolve_size_of_each_dimension(group_idx, size, func_name)
    if skipped is None:
        return _ravel_labels_of_two_dimensions(group_idx, size, order), size
    if skipped.all():
        return np.full(group_idx.shape[1], -1, dtype=np.intp), size
    raveled = _ravel_labels_of_two_dimensions(np.where(skipped, 0, group_idx), size, order)
    raveled[skipped] = -1
    return raveled, size


def _resolve_size_of_each_dimension(group_idx: npt.NDArray[np.integer], size: Any, func_name: str | None) -> Any:
    """The size of every output dimension of a row of labels per dimension: ``size``, or counted from the rows."""
    if size is None:
        # the size of every output dimension, in python ints: a uint64 label beyond int64 wraps in intp
        size = tuple(count_groups(row) for row in group_idx)
        _check_cells_fit_memory(size, func_name)
        return size
    if np.isscalar(size):
        raise ValueError(OUTPUT_SIZE_LENGTH.format(n_dims=len(group_idx)))
    if len(size) != len(group_idx):
        raise ValueError(OUTPUT_SIZE_DIMENSIONS.format(n_sizes=len(size), n_dims=len(group_idx)))
    _check_cells_fit_memory(size, func_name, group_idx)
    return size


def check_call_result_fits_memory(
    validated: ValidatedInput,
    size: Any,
    axis: int | None,
    func: str | Callable[..., AScalar] | None,
    itemsize: int,
) -> None:
    """Refuse the result array of a validated call that does not fit the machine's memory limit
    (``validation.check_result_fits_memory``): its groups - the cells of every dimension of the result - of
    ``itemsize`` bytes (``k`` values of a row of a topk).  A result per row has no cell per group and is not
    refused here; the drivers of the Numba kernels refuse it all the same, as their state holds a cell per
    group (``count_groups`` with the bytes of a group).
    ``size=2**50`` of float64 asks for 9 PB.
    """
    is_flat = axis is None and validated.ndim_idx <= 1
    # (counted in python: numpy's product of the dimensions wraps)
    n_groups = int(validated.flat_size) if is_flat else math.prod(int(dim) for dim in np.ravel(validated.size))
    if not is_result_beyond_memory(n_groups, itemsize) or has_one_result_per_item(func):
        return
    if size is not None and is_flat:
        # (a label beyond the size first, also where the caller left the bounds to the kernels)
        check_size_fits_memory(validated.group_idx, n_groups, itemsize)
    check_result_fits_memory(n_groups, itemsize)
