"""The fill values of the package: the ``DEFAULT_FILL_VALUE`` sentinel, the
per-function defaults and the resolution of a fill value against a dtype.

This module must not import numpy: the pure python implementation is loaded
before numpy is known to be available, and has to work without it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Any, SupportsInt, cast

from numpy_groupies.functions import (
    answers_count,
    answers_flag,
    answers_position,
    default_fill_values,
    forced_float_types,
    forced_real_float_types,
    nan,
)
from numpy_groupies.registry import FuncName, fill_value_key
from numpy_groupies.validation import (
    FILL_NONE_NOT_HELD,
    FILL_NOT_A_STRING,
    FILL_NOT_A_VALUE_OF_THESE,
    FILL_NOT_BOOLEAN,
    FILL_NOT_CONVERTIBLE,
    FILL_NOT_COUNT,
    FILL_NOT_HELD,
    FILL_NOT_POSITION,
    FILL_OUT_OF_RANGE,
    FILL_STRING_TOO_LONG,
    FILL_WORDS,
    INTEGER_KINDS,
    KIND_WORDS,
    KNOWN_KINDS,
    NONE_RESULT_FUNCTIONS,
    NUMERIC_KINDS,
    PYTHON_KINDS,
    TEMPORAL_KINDS,
    check_requested_dtype,
    holds_nan,
    is_complex_dtype,
    is_integer_dtype,
    is_string_dtype,
    name_dtype,
    resolve_dtype_kind,
    resolve_fill_kind,
    temporal_kind,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from numpy_groupies.typing import AFillScalar, AFillValue, AScalar


class DefaultFillMarker:
    """The type of the marker that asks for the default fill value of a
    function, resolved against the dtype of the answer (see
    ``resolve_fill_value``).
    """

    def __repr__(self) -> str:
        return "DEFAULT_FILL_VALUE"


DEFAULT_FILL_VALUE = DefaultFillMarker()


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


def check_filling_with_none(key: str) -> None:
    """Refuse ``None`` as fill where no result can hold it (``DEFAULT_FILL_VALUE``
    asks for a function's default; ``None`` is only the fill of ``func='array'``).

    ``key`` is the caller-resolved name in the fill value table.
    """
    if key not in NONE_RESULT_FUNCTIONS:
        raise TypeError(FILL_NONE_NOT_HELD)


def fill_kind_refusal(fill: str, fill_kind: str, a_dtype: Any, a_kind: str | None = None) -> TypeError:
    """The complaint about a fill of one kind among values of another.

    ``fill`` is the subject of the sentence, as far as the caller reaches the
    value: the python call names it, the typing function of a kernel knows its
    type only and says "the fill value".  ``a_kind`` is the kind of the values
    where the caller had to look it up itself - of a python type, say, which
    carries no dtype of its own.
    """
    fill_word = KIND_WORDS[fill_kind]
    kind = a_kind if a_kind is not None else getattr(a_dtype, "kind", None)
    value_word = KIND_WORDS.get(kind if isinstance(kind, str) else "?", "value")
    return TypeError(
        FILL_NOT_A_VALUE_OF_THESE.format(
            fill=fill,
            fill_kind=fill_word,
            value_word=value_word,
            dtype=getattr(a_dtype, "name", None) or getattr(a_dtype, "__name__", None) or "no dtype",
        )
    )


def check_fill_kind(fill_value: AFillValue, a_dtype: Any) -> None:
    """Refuse a date and a duration as the fill of values that hold neither.

    Asked of the dtype of the *values* and not of the answer: the answer of a
    function is often no temporal value (a count, a position, the ticks of a
    duration) and takes a number, while the fill of a temporal column is a
    value of that column's kind and unit.  NumPy casts the one into the other
    anyway - five seconds into the number five, a date into its seconds since
    the epoch - which fills no group with what the caller named.
    """
    fill_kind = temporal_kind(fill_value)
    kind = getattr(a_dtype, "kind", None)
    if not isinstance(kind, str):
        # no dtype: the python type of the values, where one exists
        a_type = a_dtype if isinstance(a_dtype, type) else None
        kind = PYTHON_KINDS.get(a_type, "") if a_type is not None else ""
    if fill_kind is None or not isinstance(kind, str):
        # neither the fill a date and a duration, nor the dtype a kind
        return
    if kind not in KNOWN_KINDS or kind == fill_kind:
        return
    raise fill_kind_refusal(f"fill_value {fill_value!r}", fill_kind, a_dtype, kind)


def position_or_count_refusal(func_name: object) -> str | None:
    """The words a function refuses a fill with that is no integer: the ones of
    a position or of a count, ``None`` for every other function."""
    if answers_position(func_name):
        return FILL_NOT_POSITION
    if answers_count(func_name):
        return FILL_NOT_COUNT
    return None


def check_position_or_count_fill(func_name: object, fill_value: AFillValue, refuses_temporal: bool = False) -> None:
    """Refuse a fill an arg reduction answers no position with, or a count no
    count, in every backend alike: the position of a row and the number of
    rows are integers, and so is the fill of a group without one.  A float
    names neither - ``5.0`` no more than a nan or ``1.5``, which the backends
    took apart each in a way of its own - and neither does a sequence, a
    string or a complex number.  A bool is the integer it is; the default is
    the package's own, ``None`` is refused where nothing can hold it.

    A date and a duration are refused by the rules of their kind, in the
    words of the temporal operation - unless ``refuses_temporal``: a kernel
    called on its own has no such operation, and would read the tick.
    """
    if fill_value is None or isinstance(fill_value, DefaultFillMarker):
        return
    refusal = position_or_count_refusal(func_name)
    if refusal is None:
        return
    if temporal_kind(fill_value) is not None and not refuses_temporal:
        return
    # (a python int is one, a bool among them; a scalar of numpy tells its
    # kind by its dtype and has no length - an array has one, even of no
    # dimension, and is no scalar the compiled backend could take.  Another
    # Integral of python is no integer numpy or the compiler know)
    if isinstance(fill_value, int):
        return
    kind = getattr(getattr(fill_value, "dtype", None), "kind", None)
    if kind in ("b", "i", "u") and not hasattr(fill_value, "__len__"):
        return
    raise TypeError(refusal.format(func=func_name, fill=fill_value))


def check_fill_value_for_dtype(fill_value: AFillValue, dtype: npt.DTypeLike) -> AFillScalar:
    """The fill value as the output dtype holds it - a kernel's check, without
    the function-specific part (a nan does not fit an integer output).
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
            raise ValueError(FILL_STRING_TOO_LONG.format(fill=fill_value, width=width))
        return str(fill_value)
    if issubclass(out_dtype.type, np.bool_) and not isinstance(fill_value, (list, tuple, np.ndarray)):
        # a sequence fill (the sorting function) is no boolean and need not be one
        check_boolean(fill_value)
        return np.bool_(fill_value)
    try:
        return cast("AFillScalar", out_dtype.type(fill_value))
    except (ValueError, TypeError, OverflowError) as err:
        raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=out_dtype.type.__name__)) from err


# the kinds of the fill a result of numbers or flags holds - an integer one
# only inside its range, a flag only the two of them
HELD_FILL_KINDS = {"b": "biu", "i": "biu", "u": "biu", "f": "biuf", "c": "biufc"}


def resolve_integer_range(dtype: Any) -> tuple[int, int] | None:
    """The smallest and the largest value of an integer dtype - ``None`` for the
    integers of python without numpy, which have no range."""
    if resolve_dtype_kind(dtype) == "b":
        return 0, 1
    try:
        # numpy imported here, not at the top: the module must be importable
        # without numpy, but the range of an integer dtype is numpy's
        import numpy as np
    except ImportError:
        return None
    info = np.iinfo(np.dtype(dtype))
    return int(info.min), int(info.max)


def check_fill_of_result(fill_value: AFillValue, dtype: Any, requested: bool) -> None:
    """Refuse a fill a result of numbers or flags does not hold, in every
    backend alike: a fill of another type with a ``TypeError`` - a float for
    integers, a complex number for floats, a float for a flag, a string or a
    byte string for any of them - and a fill of an integer or a flag outside its range with a
    ``ValueError``.

    Where the caller asked for no dtype (``requested`` false), the result of
    integers is derived from the values and the fill: a float takes it to
    floats where the operation widens (``dtypes.widen_for_fill``), and is
    refused where it is no number of the integers (a nan, an infinity).  A
    sequence, a date, a duration and a result of another kind have rules of
    their own.
    """
    fill_kind = resolve_fill_kind(fill_value)
    result_kind = resolve_dtype_kind(dtype)
    if fill_kind is None or fill_kind in TEMPORAL_KINDS or result_kind not in NUMERIC_KINDS:
        return
    if fill_kind == "f" and result_kind in INTEGER_KINDS and not requested:
        return
    words = {"fill": fill_value, "dtype": name_dtype(dtype)}
    if fill_kind not in HELD_FILL_KINDS[result_kind]:
        raise TypeError(FILL_NOT_HELD.format(fill_word=FILL_WORDS.get(fill_kind, "a value"), **words))
    if result_kind not in "b" + INTEGER_KINDS:
        return
    bounds = resolve_integer_range(dtype)
    if bounds is not None and not bounds[0] <= int(cast("SupportsInt", fill_value)) <= bounds[1]:
        raise ValueError(FILL_OUT_OF_RANGE.format(low=bounds[0], high=bounds[1], **words))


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
    check_fill_of_result(resolve_fill_value(key, fill_value, target), target, requested=True)


def check_fill_and_dtype(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None
) -> None:
    """The fill value and the dtype of a call, checked before its input in
    every backend - the compiled one refuses a fill of the wrong type at
    typing, before it sees any data, so the others do so too.

    The kind of the fill is asked of the values where they have a dtype
    already (a sequence has none before its validation, and is asked after
    it), the integer rule of a position and of a count, the kind of the
    requested dtype against the answer of the function, and the fill against
    the requested dtype - and ``None`` first, where the result holds none.

    Every call asks it, the plain one of the compiled backend too, so the
    answer is memoized for the hashable arguments (a refusal is not, and is
    raised anew); the type of the fill is part of the key, as ``5 == 5.0``.
    """
    key = (func_name, fill_value, type(fill_value), dtype, values_dtype)
    try:
        hash(key)
    except TypeError:
        # a sequence of a fill, a dtype of a list: asked without the memo
        _check_fill_and_dtype(func_name, fill_value, dtype, values_dtype)
        return
    _check_fill_and_dtype_cached(*cast("tuple[Hashable, ...]", key))


@functools.lru_cache(maxsize=256)
def _check_fill_and_dtype_cached(
    func_name: Hashable, fill_value: Hashable, fill_type: Hashable, dtype: Hashable, values_dtype: Hashable
) -> None:
    _check_fill_and_dtype(
        func_name,
        cast("AFillValue", fill_value),
        cast("npt.DTypeLike | None", dtype),
        cast("npt.DTypeLike | None", values_dtype),
    )


def _check_fill_and_dtype(
    func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None, values_dtype: npt.DTypeLike | None
) -> None:
    if fill_value is None:
        check_filling_with_none(fill_value_key(cast("str | Callable[..., AScalar]", func_name)))
    if values_dtype is not None:
        check_fill_kind(fill_value, values_dtype)
    check_position_or_count_fill(func_name, fill_value)
    check_requested_dtype(func_name, dtype, values_dtype)
    check_requested_fill(func_name, fill_value, dtype)


def check_fill_value(
    fill_value: AFillValue,
    dtype: npt.DTypeLike,
    func: str | Callable[..., AScalar] | None = None,
    *,
    requested: bool,
) -> AFillValue | None:
    """The fill value as the result holds it, refused where it holds none of it
    (``check_fill_of_result``) - ``requested`` says the dtype is the caller's.
    A flag holds a flag, whatever the dtype."""
    if answers_flag(func):
        check_fill_of_result(fill_value, bool, requested=True)
        return None
    check_fill_of_result(fill_value, dtype, requested)
    return check_fill_value_for_dtype(fill_value, dtype)
