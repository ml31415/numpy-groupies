"""The fill values of the package: the per-function defaults and the resolution of a fill value
(``DEFAULT_FILL_VALUE``, defined in ``validation``, among them) against a dtype.

This module must not import numpy at import time: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sized
from typing import TYPE_CHECKING, ParamSpec, TypeVar, cast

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
    TEMPORAL_KINDS,
    LossyConversionError,
    check_complex_dtype,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_position_or_count_fill,
    check_requested_dtype,
    holds_nan,
    is_complex_dtype,
    is_integer_dtype,
    is_string_dtype,
    resolve_dtype_kind,
    resolve_position_or_count_fill,
    resolve_result_fill_number,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AScalar

P = ParamSpec("P")
R = TypeVar("R")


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
    may be a name, an alias or a callable.  ``sort`` has no empty group: its ``[]`` is a placeholder,
    a skipped row of it holds ``0``, an empty string or NaT.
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
    if not isinstance(func, str) and dtype is not None and resolve_dtype_kind(dtype) in TEMPORAL_KINDS:
        # a callable of the caller in dates or durations is filled as first of them
        import numpy as np

        return cast("AFillValue", np.array("NaT", dtype=dtype)[()])
    key = fill_value_key(func)
    # (an object output holds a nan, an integer one none)
    fits = not is_integer_dtype(dtype) and (
        dtype is None or key in forced_float_types or key in forced_real_float_types or holds_nan(dtype)
    )
    value = default_fill_values.get(key)
    if is_string_dtype(dtype) and (not isinstance(func, str) or value != value):
        # the nan default of strings is the empty string, as the one of a callable of the caller (also of one
        # named like a function of the package)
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


def check_requested_fill(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None) -> None:
    """Refuse a fill the requested dtype does not hold, and a fill of a flag that is no flag:
    the two results known before the input.  Callables are held to their requested dtype too."""
    target = dtype if dtype is not None else (bool if has_flag_result(func_name) else None)
    if target is None or (dtype is None and fill_value is DEFAULT_FILL_VALUE):
        return
    key = cast("str | Callable[..., AScalar]", func_name)
    resolve_result_fill_number(resolve_fill_value(key, fill_value, target), target, requested=True)


def memoize_by_fill(resolve: Callable[P, R]) -> Callable[P, R]:
    """``resolve``, a resolution of positional arguments only (``/``) among them a ``fill_value``, memoized for
    hashable arguments with the type of the fill (of each item of a tuple fill) in the key: ``5 == 5.0`` and
    ``1 == True`` hash alike.

    A call whose arguments do not hash - an unhashable fill or dtype, a duration of numpy's generic unit (a
    ``ValueError``), a date of a unit with a count whose hash overflows (an ``OverflowError``) - is resolved
    without the memo; a refusal is never memoized.
    """
    fill_index = list(inspect.signature(resolve).parameters).index("fill_value")
    resolve_positional = cast("Callable[..., R]", resolve)

    def resolve_keyed(fill_types: object, *args: object) -> R:
        # (``fill_types`` is a part of the key alone)
        return resolve_positional(*args)

    resolve_cached = cast("Callable[..., R]", functools.lru_cache(maxsize=256)(resolve_keyed))

    def resolve_memoized(*args: object) -> R:
        fill_value = args[fill_index]
        fill_types = tuple(map(type, fill_value)) if isinstance(fill_value, tuple) else type(fill_value)
        try:
            return resolve_cached(fill_types, *args)
        except (TypeError, ValueError, OverflowError):
            # an argument that does not hash, or a refusal of the resolution: raised anew below, without the memo
            pass
        return resolve_positional(*args)

    return cast("Callable[P, R]", functools.wraps(resolve)(resolve_memoized))


@memoize_by_fill
def resolve_call_fill_value(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None, /
) -> AFillValue:
    """The fill value as the call takes it, after the checks that need no input, in this order: ``None``, the
    kind of the fill against the values (where they have a dtype, of a named function), the integer rule of
    positions and counts, a flag's fill of one value, the requested dtype against the function and the values
    (``validation.check_requested_dtype``, ``validation.check_complex_dtype``), and the fill against the
    requested dtype.

    Positions and counts take the integer the fill is decided to be
    (``validation.resolve_position_or_count_fill``).  Memoized (``memoize_by_fill``).
    """
    if fill_value is None:
        check_filling_with_none(fill_value_key(cast("str | Callable[..., AScalar]", func_name)))
    if values_dtype is not None and not callable(func_name):
        # (a callable of the caller decides the kind of its results: the fill is asked of them once it has run,
        # ``dtypes.resolve_callable_dtype_and_fill``)
        check_fill_kind(fill_value, values_dtype)
    check_position_or_count_fill(func_name, fill_value)
    if has_flag_result(func_name):
        check_fill_is_one_value(func_name, fill_value, bool)
    check_requested_dtype(func_name, dtype, values_dtype)
    if values_dtype is not None and not callable(func_name):
        check_complex_dtype(values_dtype, dtype, cast("str", func_name))
    check_requested_fill(func_name, fill_value, dtype)
    return resolve_position_or_count_fill(func_name, fill_value)


def check_result_fill_value(
    fill_value: AFillValue,
    dtype: npt.DTypeLike,
    func: str | Callable[..., AScalar] | None = None,
    *,
    requested: bool,
) -> None:
    """Refuse a fill value the result of ``dtype`` does not hold: a number by ``resolve_result_fill_number``,
    a flag's fill against ``bool``; among strings anything but a string no longer than they are; in any other
    dtype a fill numpy does not convert into it.  ``requested``: the dtype is the caller's."""
    check_fill_is_one_value(func, fill_value, dtype)
    if has_flag_result(func):
        resolve_result_fill_number(fill_value, bool, requested=True)
        return
    number = resolve_result_fill_number(fill_value, dtype, requested)
    import numpy as np

    out_dtype: np.dtype = np.dtype(dtype)
    is_sequence = isinstance(number, (list, tuple, np.ndarray))
    if is_string_dtype(out_dtype) and is_sequence and len(cast("Sized", number)):
        # numpy would make the one string of the whole sequence
        raise ValueError(FILL_NOT_A_STRING.format(fill=number))
    if is_string_dtype(out_dtype) and not is_sequence:
        # numpy makes a string of anything, a nan as well - a fill that is
        # none is refused, and one the result would cut short
        if not isinstance(number, str):
            raise ValueError(FILL_NOT_A_STRING.format(fill=number))
        width = out_dtype.itemsize // np.dtype("U1").itemsize
        if len(number) > width:
            raise LossyConversionError(FILL_STRING_TOO_LONG.format(fill=number, width=width))
        return
    if issubclass(out_dtype.type, np.bool_) and not is_sequence:
        # a sequence fill (the sorting function) is no boolean and need not be one
        check_boolean(number)
        return
    try:
        out_dtype.type(number)
    except (ValueError, TypeError, OverflowError) as err:
        raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=out_dtype.type.__name__)) from err
