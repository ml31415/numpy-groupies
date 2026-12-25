"""Gather aggregated results back onto the input positions."""

from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import resolve_dtype_and_fill
from numpy_groupies.fills import nan_of, unwrap_scalar_fill
from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.temporal import resolve_temporal_fill
from numpy_groupies.typing import AFillValue, AResult
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    INTEGER_KINDS,
    NON_INTEGER_GROUP_IDX,
    TEMPORAL_KINDS,
    UNPACK_FILL_MISSING,
    LossyConversionError,
    check_fill_kind,
    check_indices_in_range,
    holds_nan,
)


def resolve_gather_dtype_and_fill(
    dtype: np.dtype, fill_value: AFillValue, *, requested: bool
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the gather from a result of ``dtype`` and the fill of its rows in no group (of a negative
    index); ``DEFAULT_FILL_VALUE`` for the fill where none is given and the dtype has no missing value.

    Without ``fill_value`` the fill is the missing value of the dtype: a nan of floats, complex numbers and objects,
    the NaT of dates and durations; integers, flags and strings have none.  A ``fill_value`` is read as ``first``
    reads it, as a value of the result: a dtype that does not hold it widens for it (``300`` among ``int8`` gives
    ``int32``, a nan among integers ``float64``), and with ``requested`` (the dtype of the caller's ``out``) it is
    refused as by a ``dtype=`` of ``aggregate``; a date among numbers is a ``TypeError``.  An object result holds any
    fill.
    """
    fill_value = unwrap_scalar_fill(fill_value)
    if dtype.kind in TEMPORAL_KINDS:
        # NaT by default, a nan as NaT, an integer as a tick, a date or a duration in the unit of the result; the
        # scalar of the native byte order, which an array of the other one takes as its value
        native = dtype.newbyteorder("=")
        return dtype, resolve_temporal_fill(fill_value, native, default_is_nat=True)
    if fill_value is DEFAULT_FILL_VALUE:
        return dtype, nan_of(dtype) if holds_nan(dtype) else DEFAULT_FILL_VALUE
    if dtype.hasobject:
        return dtype, fill_value
    check_fill_kind(fill_value, dtype)
    return resolve_dtype_and_fill("first", dtype, fill_value, requested)


def check_rows_in_no_group_filled(fill: AFillValue, dtype: np.dtype) -> None:
    """Refuse a gather with a negative index, a row in no group, where there is no fill for it
    (``DEFAULT_FILL_VALUE``, ``resolve_gather_dtype_and_fill``)."""
    if fill is DEFAULT_FILL_VALUE:
        raise LossyConversionError(UNPACK_FILL_MISSING.format(dtype=dtype))


def resolve_gather_labels(group_idx: npt.ArrayLike) -> npt.NDArray[np.integer]:
    """The indices of a gather as an array of integers: labels of another dtype are refused with a ``TypeError``,
    except an empty array of any dtype (a list of none is of floats)."""
    labels = np.asarray(group_idx)
    if labels.dtype.kind in INTEGER_KINDS:
        return labels
    if labels.size == 0:
        return labels.astype(np.intp)
    raise TypeError(NON_INTEGER_GROUP_IDX)


def gather_rows(ret: npt.NDArray[np.generic], group_idx: npt.ArrayLike, fill: AFillValue) -> npt.NDArray[np.generic]:
    """``ret[group_idx]``, the rows of a negative index (in no group) holding ``fill``; an index beyond the rows of
    ``ret`` is refused (``check_indices_in_range``), and so is a negative one where there is no fill
    (``check_rows_in_no_group_filled``)."""
    labels = resolve_gather_labels(group_idx)
    if not ret.ndim:
        # (numpy's IndexError: a result of no dimension has no rows)
        gathered_of_scalar: npt.NDArray[np.generic] = ret[labels]
        return gathered_of_scalar
    n_groups = ret.shape[0]
    if labels.dtype == np.uint64:
        # (take reads a uint64 beyond int64 as a negative intp, which it would count from the end)
        check_indices_in_range(labels, n_groups)
    if labels.dtype.kind == "u" or not labels.size or labels.min() >= 0:
        try:
            # (take checks the bounds as it gathers, and gathers faster than fancy indexing)
            return ret.take(labels, axis=0)
        except IndexError:
            check_indices_in_range(labels, n_groups)
            raise
    check_indices_in_range(labels, n_groups)
    check_rows_in_no_group_filled(fill, ret.dtype)
    # the fill as the last row, which every negative index names as -1 (a gather by a mask is ten times slower)
    fill_row = np.empty((1, *ret.shape[1:]), dtype=ret.dtype)
    # (an object fill as it is, a sequence too)
    fill_row.fill(fill)
    gathered: npt.NDArray[np.generic] = np.concatenate([ret, fill_row]).take(np.maximum(labels, -1), axis=0)
    return gathered


def unpack(
    group_idx: npt.NDArray[np.integer], ret: AResult | list[Any], fill_value: AFillValue = DEFAULT_FILL_VALUE
) -> AResult:
    """The result of the group of every value, ``ret[group_idx]``; a negative index is a row in no group and holds
    ``fill_value``.

    Without ``fill_value`` a row in no group holds the missing value of ``ret``: a nan of floats, complex numbers and
    objects, the NaT of dates and durations.  Integers, flags and strings have none, and a negative index among them
    is refused without a ``fill_value`` (a ``LossyConversionError``); an index beyond the rows of ``ret`` is refused
    with a ``ValueError``.  A ``fill_value`` that ``ret`` does not hold widens the result as ``aggregate`` widens it
    (``resolve_gather_dtype_and_fill``).

        >>> unpack(np.array([1, -1, 0]), np.array([0.5, 2.0]))
        array([2. , nan, 0.5])
        >>> unpack(np.array([1, -1, 0]), np.array([5, 7]), fill_value=-1)
        array([ 7, -1,  5])
    """
    # the pure python result is a list, gathered like any other sequence
    ret_array = ret if isinstance(ret, np.ndarray) else np.asarray(ret)
    # the result in native byte order, as the values of aggregate()
    ret_array = cast_into_native_order(ret_array)
    dtype, fill = resolve_gather_dtype_and_fill(ret_array.dtype, fill_value, requested=False)
    return gather_rows(ret_array.astype(dtype, copy=False), group_idx, fill)
