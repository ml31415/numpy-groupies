"""The fill values of the package: the ``DEFAULT_FILL_VALUE`` sentinel, the
per-function defaults and the resolution of a fill value against a dtype.

This module must not import numpy: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, cast

from numpy_groupies.functions import (
    answers_flag,
    default_fill_values,
    forced_float_types,
    forced_real_float_types,
    nan,
)
from numpy_groupies.registry import FuncName, fill_value_key
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    FILL_NOT_A_STRING,
    FILL_NOT_BOOLEAN,
    FILL_NOT_CONVERTIBLE,
    FILL_STRING_TOO_LONG,
    NUMERIC_KINDS,
    PYTHON_KINDS,
    LossyConversionError,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_position_or_count_fill,
    check_requested_dtype,
    check_temporal_dtype,
    # (the kernels of the numba backend ask the words of a fill of another kind here)
    fill_kind_refusal,  # noqa: F401
    holds_nan,
    is_complex_dtype,
    is_integer_dtype,
    is_string_dtype,
    position_or_count_refusal,  # noqa: F401
    resolve_dtype_kind,
    resolve_position_or_count_fill,
    resolve_result_fill_number,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AScalar


def nan_of(dtype: npt.DTypeLike | None) -> AScalar:
    """A nan shaped like ``dtype``: ``nan+nanj`` for complex, plain ``nan``
    otherwise - a poisoned group never stated anything about its parts, so
    ``nan+0j`` would be wrong.
    """
    return nan + nan * 1j if is_complex_dtype(dtype) else nan


def default_fill_value(func: FuncName | Callable[..., AScalar], dtype: npt.DTypeLike | None = None) -> AFillValue:
    """The value ``aggregate`` uses for groups missing from ``group_idx``.

    ``func`` may be a name, an alias or a callable; ``dtype=None`` assumes a
    floating result.
    """
    return resolve_fill_value(func, DEFAULT_FILL_VALUE, float if dtype is None else dtype)


def unwrap_scalar_fill(fill_value: AFillValue) -> AFillValue:
    """The fill value as the scalar a 0-d array holds - ``np.array(300)`` is
    the ``300`` of the dtype of the array, and widens an answer or is refused
    as that one is (#304).  Every other fill is handed back as it is.

    Asked once at the entry of every implementation, before the fill is
    checked.
    """
    # a scalar of numpy has no dimension either, and keeps its type
    if getattr(fill_value, "ndim", None) != 0:
        return fill_value
    # numpy imported here, not at the top: an array of no dimension is one
    # of numpy's, so numpy is there
    import numpy as np

    if isinstance(fill_value, np.ndarray):
        return cast("AFillValue", fill_value[()])
    return fill_value


def resolve_fill_value(
    func: str | Callable[..., AScalar], fill_value: AFillValue, dtype: npt.DTypeLike | None
) -> AFillValue:
    """Replace the ``DEFAULT_FILL_VALUE`` sentinel with the default of ``func``;
    anything else is returned untouched, except a ``None``, which is refused
    where no result can hold it. ``nan`` only fits where ``dtype`` can hold
    it, otherwise the value falls back to ``0``.
    """
    if fill_value is None:
        check_filling_with_none(fill_value_key(func))
    if fill_value is not DEFAULT_FILL_VALUE:
        return fill_value
    key = fill_value_key(func)
    # nan only fits where the output can hold it - an explicitly requested
    # integer output holds no nan, whatever the default is, and an object
    # output holds everything
    fits = not is_integer_dtype(dtype) and (
        dtype is None or key in forced_float_types or key in forced_real_float_types or holds_nan(dtype)
    )
    value = default_fill_values.get(key)
    if is_string_dtype(dtype) and value is not None and value != value:
        # no value of a group of strings: the string of nothing, which a
        # result of strings holds where it holds no nan.  A callable of the
        # caller keeps the fill of every other column: what it answers for
        # strings is its own business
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
        # backends agree with the numpy kernels (nan+nanj for an empty sum)
        value = nan_of(dtype)
    return list(value) if isinstance(value, list) else value


# ---------------------------------------------------------------------------
# the checks of the fill value of a call
#
# A fill value is the one argument every function takes; these checks say what
# a result can hold, without knowing the result itself.


def check_boolean(x: AFillValue) -> None:
    """Refuse a fill value that is not one of the two booleans."""
    if x not in (0, 1):
        raise ValueError(FILL_NOT_BOOLEAN)


def resolve_dtype_fill_value(
    fill_value: AFillValue, dtype: npt.DTypeLike
) -> AFillValue | np.generic | npt.NDArray[np.generic]:
    """The fill value as the output dtype holds it - a kernel's check, without
    the function-specific part (a nan does not fit an integer output).  A
    scalar fill is the scalar of the dtype - among objects the fill itself -
    and a sequence the array of it.
    """
    # numpy imported here, not at the top: the module must be importable
    # without numpy, but a dtype is one of numpy's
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
    """Refuse a fill the requested dtype does not hold, and one of a flag that
    is no flag - the two results whose dtype is no derivation, and that are
    known before the input is.  The default fill of the function is the one
    of that dtype, and the one of a flag a flag.  A callable of the caller is
    held to the dtype it asks for like a function of the package."""
    target = dtype if dtype is not None else (bool if answers_flag(func_name) else None)
    if target is None or (dtype is None and fill_value is DEFAULT_FILL_VALUE):
        return
    if not (isinstance(target, type) and target in PYTHON_KINDS) and resolve_dtype_kind(target) in NUMERIC_KINDS:
        # the default of a numpy dtype is resolved against the dtype itself:
        # its name and its scalar type tell no integer from a float to the
        # resolution, which knows the dtypes and the types of python
        import numpy as np

        target = np.dtype(target)
    key = cast("str | Callable[..., AScalar]", func_name)
    resolve_result_fill_number(resolve_fill_value(key, fill_value, target), target, requested=True)


def resolve_call_fill_value(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None
) -> AFillValue:
    """The fill value as the call takes it, the fill value and the dtype of
    the call checked before its input in every backend - the compiled one refuses a fill of the wrong type at
    typing, before it sees any data, so the others do so too.

    The kind of the fill is asked of the values where they have a dtype
    already (a sequence has none before its validation, and is asked after
    it), the integer rule of a position and of a count, the kind of the
    requested dtype against the answer of the function, and the fill against
    the requested dtype - and ``None`` first, where the result holds none.
    The fill of a position or a count is the integer it is decided to be
    (``validation.resolve_position_or_count_fill``), every other one as it is.

    Every call asks it, the plain one of the compiled backend too, so the
    answer is memoized for the hashable arguments (a refusal is not, and is
    raised anew); the type of the fill is part of the key, as ``5 == 5.0``.
    """
    key = (func_name, fill_value, type(fill_value), dtype, values_dtype)
    try:
        hash(key)
    except (TypeError, ValueError):
        # a sequence of a fill, a dtype of a list, a duration of numpy's
        # generic unit (whose hash raises a ValueError, #333): asked without
        # the memo
        return _resolve_call_fill_value(func_name, fill_value, dtype, values_dtype)
    return _resolve_call_fill_value_cached(*cast("tuple[Hashable, ...]", key))


@functools.lru_cache(maxsize=256)
def _resolve_call_fill_value_cached(
    func_name: Hashable, fill_value: Hashable, fill_type: Hashable, dtype: Hashable, values_dtype: Hashable
) -> AFillValue:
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
    if answers_flag(func_name):
        # the result of a flag is known before the input: a flag
        check_fill_is_one_value(func_name, fill_value, bool)
    check_requested_dtype(func_name, dtype, values_dtype)
    check_temporal_dtype(func_name, dtype, values_dtype)
    check_requested_fill(func_name, fill_value, dtype)
    return resolve_position_or_count_fill(func_name, fill_value)


def resolve_result_fill_value(
    fill_value: AFillValue,
    dtype: npt.DTypeLike,
    func: str | Callable[..., AScalar] | None = None,
    *,
    requested: bool,
) -> AFillValue | np.generic | npt.NDArray[np.generic]:
    """The fill value as the result holds it, refused where it holds none of it
    (``resolve_result_fill_number``) - ``requested`` says the dtype is the caller's.
    A number is the one it is decided to be (``resolve_fill_number``): ``3.0``
    among integers is the integer 3.  A flag holds a flag, whatever the dtype,
    and no result of numbers or flags holds a sequence
    (``check_fill_is_one_value``)."""
    check_fill_is_one_value(func, fill_value, dtype)
    if answers_flag(func):
        resolve_result_fill_number(fill_value, bool, requested=True)
        return None
    return resolve_dtype_fill_value(resolve_result_fill_number(fill_value, dtype, requested), dtype)
