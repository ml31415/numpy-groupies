"""The fill values of the package: the per-function defaults and the resolution of a fill value
(``DEFAULT_FILL_VALUE``, defined in ``validation``, among them) against a dtype.

This module must not import numpy at import time: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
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
    FILL_NOT_TAKEN_FUNCTIONS,
    FILL_STRING_TOO_LONG,
    NONE_RESULT_FUNCTIONS,
    OWN_FILL_SHAPE_FUNCTIONS,
    TEMPORAL_KINDS,
    LossyConversionError,
    check_complex_dtype,
    check_fill_held,
    check_position_or_count_fill,
    check_requested_dtype,
    holds_nan,
    is_complex_dtype,
    is_integer_dtype,
    is_placeholder_fill,
    is_string_dtype,
    resolve_dtype_kind,
    resolve_fill_result,
    resolve_position_or_count_fill,
    resolve_result_fill_number,
    resolve_untaken_fill,
    string_width,
)

if TYPE_CHECKING:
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
    may be a name, an alias or a callable.  ``sort`` takes no fill: its ``[]`` is a placeholder, and a
    skipped row of it keeps its own value.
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
    (``0`` where a nan default does not fit); any other fill as it is.
    """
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
    if is_string_dtype(dtype) and (not isinstance(func, str) or not isinstance(value, list)):
        # the default of strings is the empty string, as the one of a callable of the caller (also of one named
        # like a function of the package) - but the placeholder of sort and array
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


def check_requested_fill(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None) -> None:
    """Refuse a fill the requested dtype does not hold, and a fill of a flag that is no flag:
    the two results known before the input.  Callables are held to their requested dtype too."""
    target = dtype if dtype is not None else (bool if has_flag_result(func_name) else None)
    if target is None or (dtype is None and fill_value is DEFAULT_FILL_VALUE):
        return
    fill = resolve_fill_value(cast("str | Callable[..., AScalar]", func_name), fill_value, target)
    if not _is_no_value_of_result(func_name, fill, requested=True):
        resolve_result_fill_number(fill, target, requested=True)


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
    """The fill value as the call takes it, after the checks that need no input, in this order: a fill of a
    function that takes none (``validation.resolve_untaken_fill``), the kind of the fill against the result the function, the dtype asked for and the values decide (``validation.check_fill_held``
    of ``validation.resolve_fill_result``; of a callable of the caller and of values of no dtype yet, against what
    any result but the collection of ``array`` holds), a position or a count that is no whole number, the
    requested dtype against the function and the values (``validation.check_requested_dtype``,
    ``validation.check_complex_dtype``), and the fill against the requested dtype.

    Positions and counts take the integer the fill is decided to be
    (``validation.resolve_position_or_count_fill``).  Memoized (``memoize_by_fill``).
    """
    fill_value = resolve_untaken_fill(func_name, fill_value)
    check_fill_held(fill_value, resolve_fill_result(func_name, dtype, values_dtype))
    check_position_or_count_fill(func_name, fill_value)
    check_requested_dtype(func_name, dtype, values_dtype)
    if values_dtype is not None and not callable(func_name):
        check_complex_dtype(values_dtype, dtype, cast("str", func_name))
    check_requested_fill(func_name, fill_value, dtype)
    return resolve_position_or_count_fill(func_name, fill_value)


def _is_no_value_of_result(func: object, fill_value: AFillValue, requested: bool) -> bool:
    """Whether the fill of ``func`` is no value of its result, asked of no dtype: a function that takes no fill
    has none (``FILL_NOT_TAKEN_FUNCTIONS``), the collection of ``array`` holds any fill
    (``validation.ARRAY_RESULT``) where the dtype of its items is not asked for, and the empty sequence of a
    function whose fill has a shape of its own (``OWN_FILL_SHAPE_FUNCTIONS``) is its placeholder."""
    if not isinstance(func, str):
        return False
    return (
        func in FILL_NOT_TAKEN_FUNCTIONS
        or (func in NONE_RESULT_FUNCTIONS and not requested)
        or (func in OWN_FILL_SHAPE_FUNCTIONS and is_placeholder_fill(fill_value))
    )


def check_result_fill_value(
    fill_value: AFillValue,
    dtype: npt.DTypeLike,
    func: object = None,
    *,
    requested: bool,
) -> None:
    """Refuse a fill value the result of ``dtype`` does not hold: its kind and a number by
    ``resolve_result_fill_number`` (a flag's fill against ``bool``), among strings a string longer than they are.
    ``requested``: the dtype is the caller's.  The empty sequence of a function whose fill has a shape of its own
    (``OWN_FILL_SHAPE_FUNCTIONS``) is its placeholder, no value of the result; the collection of ``array`` holds any
    fill (``validation.ARRAY_RESULT``), asked here of the dtype of its items where one is asked for."""
    if _is_no_value_of_result(func, fill_value, requested):
        return
    number = resolve_result_fill_number(fill_value, bool if has_flag_result(func) else dtype, requested)
    if is_string_dtype(dtype):
        # (its kind asked above) a string longer than the strings of the result would be cut short
        width = string_width(dtype)
        if len(cast("str", number)) > width:
            raise LossyConversionError(FILL_STRING_TOO_LONG.format(fill=number, width=width))
