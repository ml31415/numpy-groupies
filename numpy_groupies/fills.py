"""The fill values of the package: the per-function defaults and the resolution of a fill value
(``DEFAULT_FILL_VALUE``, defined in ``validation``, among them) against a dtype.

This module must not import numpy at import time: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, cast

from numpy_groupies.functions import (
    default_fill_values,
    forced_float_types,
    forced_real_float_types,
    has_flag_result,
    nan,
)
from numpy_groupies.registry import FuncName, fill_value_key
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    FILL_NOT_A_STRING,
    FILL_NOT_BOOLEAN,
    FILL_NOT_CONVERTIBLE,
    FILL_STRING_TOO_LONG,
    LossyConversionError,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_position_or_count_fill,
    check_requested_dtype,
    check_temporal_dtype,
    # (re-exported for the kernels of the numba implementation)
    fill_kind_refusal,  # noqa: F401
    holds_nan,
    is_complex_dtype,
    is_integer_dtype,
    is_string_dtype,
    position_or_count_refusal,  # noqa: F401
    resolve_position_or_count_fill,
    resolve_result_fill_number,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AScalar


def nan_of(dtype: npt.DTypeLike | None) -> AScalar:
    """A nan of ``dtype``: ``nan+nanj`` for complex (nan in both parts), ``nan`` otherwise."""
    return nan + nan * 1j if is_complex_dtype(dtype) else nan


def default_fill_value(func: FuncName | Callable[..., AScalar], dtype: npt.DTypeLike | None = None) -> AFillValue:
    """The value ``aggregate`` uses for groups missing from ``group_idx``, in an answer of ``dtype``.

    ``dtype`` is the dtype of the answer, not of the values: the default has to fit the answer, so
    the answer's dtype is decided first (``min`` of ``int32`` values answers ``int32`` and fills
    ``0``, ``mean`` of them answers ``float64`` and fills a nan).  ``dtype=None`` assumes a float
    answer.  The dtype is not checked against the function: ``mean`` with ``int32`` answers ``0``,
    the fill of an integer answer, although ``aggregate`` refuses that dtype for ``mean``.  ``func``
    may be a name, an alias or a callable.
    """
    return resolve_fill_value(func, DEFAULT_FILL_VALUE, float if dtype is None else dtype)


def unwrap_scalar_fill(fill_value: AFillValue) -> AFillValue:
    """The scalar a 0-d array holds (``np.array(300)`` is the ``300`` of its dtype); every
    other fill as it is.  Asked once at the entry of every implementation.
    """
    # (a numpy scalar has no dimension either, and keeps its type)
    if getattr(fill_value, "ndim", None) != 0:
        return fill_value
    import numpy as np

    if isinstance(fill_value, np.ndarray):
        return cast("AFillValue", fill_value[()])
    return fill_value


def resolve_fill_value(
    func: str | Callable[..., AScalar], fill_value: AFillValue, dtype: npt.DTypeLike | None
) -> AFillValue:
    """The fill value with ``DEFAULT_FILL_VALUE`` replaced by the default of ``func`` against ``dtype``
    (``0`` where a nan default does not fit); ``None`` is refused except for ``array``.
    """
    if fill_value is None:
        check_filling_with_none(fill_value_key(func))
    if fill_value is not DEFAULT_FILL_VALUE:
        return fill_value
    key = fill_value_key(func)
    # (an object output holds a nan, an integer one none)
    fits = not is_integer_dtype(dtype) and (
        dtype is None or key in forced_float_types or key in forced_real_float_types or holds_nan(dtype)
    )
    value = default_fill_values.get(key)
    if is_string_dtype(dtype) and value is not None and value != value:
        # the nan default of strings is the empty string
        return ""
    if value is None:
        # a custom callable has no function specific default
        value = nan if fits else 0
    elif value != value and not fits:
        value = 0
    if (
        isinstance(value, float)
        and value != value
        and dtype is not None
        and is_complex_dtype(dtype)
        and key not in forced_real_float_types
    ):
        # a nan of a complex output has to be a nan in both parts, so the
        # implementations agree with the numpy kernels (nan+nanj for an empty sum)
        value = nan_of(dtype)
    return list(value) if isinstance(value, list) else value


# ---------------------------------------------------------------------------
# the checks of the fill value of a call


def check_boolean(x: AFillValue) -> None:
    """Refuse a fill value that is not one of the two booleans."""
    if x not in (0, 1):
        raise ValueError(FILL_NOT_BOOLEAN)


def resolve_dtype_fill_value(
    fill_value: AFillValue, dtype: npt.DTypeLike
) -> AFillValue | np.generic | npt.NDArray[np.generic]:
    """The fill value as the scalar of the output dtype (a sequence as its array); refused where
    the dtype does not take it.  No function-specific rule.
    """
    import numpy as np

    out_dtype: np.dtype = np.dtype(dtype)
    if is_string_dtype(out_dtype) and isinstance(fill_value, (list, tuple, np.ndarray)) and len(fill_value):
        # numpy would make the one string of the whole sequence
        raise ValueError(FILL_NOT_A_STRING.format(fill=fill_value))
    if is_string_dtype(out_dtype) and not isinstance(fill_value, (list, tuple, np.ndarray)):
        # numpy makes a string of anything, a nan as well - a fill that is
        # none is refused, and one the result would cut short
        if not isinstance(fill_value, str):
            raise ValueError(FILL_NOT_A_STRING.format(fill=fill_value))
        width = out_dtype.itemsize // np.dtype("U1").itemsize
        if len(fill_value) > width:
            raise LossyConversionError(FILL_STRING_TOO_LONG.format(fill=fill_value, width=width))
        return str(fill_value)
    if issubclass(out_dtype.type, np.bool_) and not isinstance(fill_value, (list, tuple, np.ndarray)):
        # a sequence fill (the sorting function) is no boolean and need not be one
        check_boolean(fill_value)
        return np.bool_(fill_value)
    try:
        held: AFillValue | np.generic | npt.NDArray[np.generic] = out_dtype.type(fill_value)
    except (ValueError, TypeError, OverflowError) as err:
        raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=out_dtype.type.__name__)) from err
    return held


def check_requested_fill(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None) -> None:
    """Refuse a fill the requested dtype does not hold, and a fill of a flag that is no flag:
    the two results known before the input.  Callables are held to their requested dtype too."""
    target = dtype if dtype is not None else (bool if has_flag_result(func_name) else None)
    if target is None or (dtype is None and fill_value is DEFAULT_FILL_VALUE):
        return
    key = cast("str | Callable[..., AScalar]", func_name)
    resolve_result_fill_number(resolve_fill_value(key, fill_value, target), target, requested=True)


def resolve_call_fill_value(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None
) -> AFillValue:
    """The fill value as the call takes it, after the checks that need no input: ``None``, the kind of the
    fill against the values (where they have a dtype), the integer rule of positions and counts, the
    requested dtype against the function, and the fill against the requested dtype.

    Positions and counts take the integer the fill is decided to be
    (``validation.resolve_position_or_count_fill``).  Memoized for hashable arguments, the type of the fill
    in the key (``5 == 5.0``); refusals are not cached.
    """
    fill_key: Hashable = fill_value
    if is_temporal_fill_type(type(fill_value)):
        # a date or a duration is keyed by its exact ticks, not by itself: hashing and comparing
        # one converts units, which overflows (a date near the int64 limit, a duration of years
        # against another unit)
        temporal_key = temporal_fill_key(fill_value)
        if temporal_key is None:
            # a date or a duration of numpy's generic unit (#333): no memo
            return _resolve_call_fill_value(func_name, fill_value, dtype, values_dtype)
        fill_key = temporal_key
    key = (func_name, fill_key, type(fill_value), dtype, values_dtype)
    try:
        hash(key)
    except (TypeError, ValueError, OverflowError):
        # an unhashable fill or dtype, or a date or a duration that does not hash
        # (an OverflowError): no memo
        return _resolve_call_fill_value(func_name, fill_value, dtype, values_dtype)
    return _resolve_call_fill_value_cached(*cast("tuple[Hashable, ...]", key))


def is_temporal_fill_type(fill_type: type) -> bool:
    """Whether ``fill_type`` is numpy's date or duration (asked without importing numpy)."""
    return fill_type.__module__ == "numpy" and fill_type.__name__ in ("datetime64", "timedelta64")


def temporal_fill_key(fill_value: AFillValue) -> tuple[str, int] | None:
    """The exact identity of a date or a duration: its dtype string and its int64 ticks (a NaT is
    the smallest tick, so it never shares a key with a value; two units never share one).  ``None``
    for a date or a duration of numpy's generic unit, which stays out of the memo (#333).
    """
    import numpy as np

    held = cast("np.datetime64 | np.timedelta64", fill_value)
    if np.datetime_data(held.dtype)[0] == "generic":
        return None
    return held.dtype.str, int(held.view(np.int64))


def temporal_fill_from_key(fill_key: tuple[str, int]) -> AFillValue:
    """The date or the duration a ``temporal_fill_key`` stands for."""
    import numpy as np

    dtype_str, ticks = fill_key
    return cast("AFillValue", np.array(ticks, dtype=np.int64).view(dtype_str)[()])


@functools.lru_cache(maxsize=256)
def _resolve_call_fill_value_cached(
    func_name: Hashable, fill_value: Hashable, fill_type: Hashable, dtype: Hashable, values_dtype: Hashable
) -> AFillValue:
    if is_temporal_fill_type(cast("type", fill_type)):
        fill_value = temporal_fill_from_key(cast("tuple[str, int]", fill_value))
    return _resolve_call_fill_value(
        func_name,
        cast("AFillValue", fill_value),
        cast("npt.DTypeLike | None", dtype),
        cast("npt.DTypeLike | None", values_dtype),
    )


def _resolve_call_fill_value(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None
) -> AFillValue:
    if fill_value is None:
        check_filling_with_none(fill_value_key(cast("str | Callable[..., AScalar]", func_name)))
    if values_dtype is not None:
        check_fill_kind(fill_value, values_dtype)
    check_position_or_count_fill(func_name, fill_value)
    if has_flag_result(func_name):
        check_fill_is_one_value(func_name, fill_value, bool)
    check_requested_dtype(func_name, dtype, values_dtype)
    check_temporal_dtype(func_name, dtype, values_dtype)
    check_requested_fill(func_name, fill_value, dtype)
    return resolve_position_or_count_fill(func_name, fill_value)


def check_result_fill_value(
    fill_value: AFillValue,
    dtype: npt.DTypeLike,
    func: str | Callable[..., AScalar] | None = None,
    *,
    requested: bool,
) -> None:
    """Refuse a fill value the result of ``dtype`` does not hold (``resolve_result_fill_number``);
    a flag's fill is checked against ``bool``.  ``requested``: the dtype is the caller's."""
    check_fill_is_one_value(func, fill_value, dtype)
    if has_flag_result(func):
        resolve_result_fill_number(fill_value, bool, requested=True)
        return
    resolve_dtype_fill_value(resolve_result_fill_number(fill_value, dtype, requested), dtype)
