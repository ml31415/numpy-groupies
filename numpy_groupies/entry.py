"""The entry step of ``aggregate()``, shared by the implementations: the operation of the function, then the
fill, the dtype asked for and the own arguments of the function, checked before the input.

This module must not import numpy at import time: the pure python implementation enters through it, and has to
work without numpy.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from numpy_groupies.fills import resolve_call_fill_value, unwrap_scalar_fill
from numpy_groupies.registry import Registry, missing_impl_error
from numpy_groupies.validation import check_requested_byte_order, resolve_function_arguments

if TYPE_CHECKING:
    import numpy.typing as npt

    from numpy_groupies.typing import AFillValue, AScalar


def resolve_operation(
    dispatch: Registry, func: str | Callable[..., object]
) -> tuple[str | Callable[..., AScalar], Callable[..., Any], Callable[..., Any] | None]:
    """The canonical name (or the callable of the caller), the operation and the temporal operation of ``func``
    in the table of an implementation (``registry.Resolved``): of a name, an alias or a callable of the caller,
    one that is no key of a dict as well; refused where the implementation has no operation for the function
    (``registry.missing_impl_error``).
    """
    try:
        resolved = dispatch[func]
    except TypeError:
        # an unhashable func is a callable of the caller
        resolved = dispatch.custom(func)
    if resolved.op is None:
        raise missing_impl_error(resolved.funcname)
    # (the tuple as it is: its operation is one)
    return resolved  # type: ignore[return-value]


def resolve_call_arguments(
    funcname: str | Callable[..., AScalar],
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None,
    values_dtype: npt.DTypeLike | None,
    kwargs: dict[str, Any],
) -> tuple[AFillValue, dict[str, Any]]:
    """The fill and the keywords of a call with values of ``values_dtype``, checked before the input, in this
    order:

    - a dtype asked for of another byte order is refused (``validation.check_requested_byte_order``)
    - the fill, one of no dimension the scalar it holds, against the values, the function and the dtype asked for
      (``fills.resolve_call_fill_value``): the kind of the fill against the values, the dtype asked for against
      the function and the values, the fill against the dtype asked for
    - the own arguments of the function, the ``k`` of the topk resolved to its count
      (``validation.resolve_function_arguments``)

    The values are read before, a sequence or a python number as the array of it (``inputs.read_values``): its
    dtype is the one of that array.  Values of no dtype (a sequence or a number numpy reads as objects) are asked
    by the rules of the function alone here, and by their own once they are read.
    """
    if dtype is not None:
        check_requested_byte_order(dtype)
    fill_value = resolve_call_fill_value(funcname, unwrap_scalar_fill(fill_value), dtype, values_dtype)
    return fill_value, resolve_function_arguments(funcname, kwargs)
