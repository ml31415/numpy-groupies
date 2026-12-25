"""The aggregation broadcast back to the items: ``uaggregate`` answers every
item with the result of its group."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import has_one_result_per_item
from numpy_groupies.registry import resolve_name, resolve_numpy_function
from numpy_groupies.validation import DEFAULT_FILL_VALUE, OUT_ONLY_NUMBA, TEMPORAL_KINDS

# the dtype kinds of a result whose skipped rows the gather fills with the missing value of its own
OBJECT_OR_TEMPORAL_KINDS = "O" + TEMPORAL_KINDS

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.registry import FuncName
    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue


class UAggregate(Protocol):
    """The signature of ``uaggregate``."""

    def __call__(
        self,
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        out: AResult | None = None,
        **kwargs: Any,
    ) -> AResult | list[Any]: ...


def resolve_skipped_row_fill(
    func: FuncName | Callable[..., AScalar], ret: AResult | list[Any], fill_value: AFillValue
) -> AFillValue:
    """The fill of a skipped row of ``uaggregate``: the fill of the call, by default the one ``aggregate`` gives a
    group of no row in the dtype of its result ``ret`` (the NaT of dates and durations, ``0`` of a sum of integers),
    as a function of a value per item fills its skipped rows; a result of objects (of ``array``) the nan ``unpack``
    gives it.  A result of the pure python implementation is a list of one python type, floats where it is empty,
    lists of ``array``."""
    if fill_value is not DEFAULT_FILL_VALUE:
        return fill_value
    dtype = getattr(ret, "dtype", None)
    if dtype is None:
        result_type = type(ret[0]) if len(ret) else float
        return DEFAULT_FILL_VALUE if result_type is list else default_fill_value(func, result_type)
    # (the gather fills dates and durations with their NaT by default, objects with a nan)
    return DEFAULT_FILL_VALUE if dtype.kind in OBJECT_OR_TEMPORAL_KINDS else default_fill_value(func, dtype)


def bind_uaggregate(
    aggregate: Callable[..., Any],
    unpack: Callable[..., Any],
    gather_into: Callable[..., Any] | None,
) -> UAggregate:
    """The ``uaggregate`` of an implementation: its aggregate gathered by ``unpack``, or by
    ``gather_into`` where the implementation has one: into the caller's array, and without a second check
    of the labels, which ``aggregate`` checked against the groups of its result."""

    def uaggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        out: AResult | None = None,
        **kwargs: Any,
    ) -> AResult | list[Any]:
        """
        The aggregate of the group of every item of ``a``: ``aggregate(...)[group_idx]``.
        Takes the arguments of ``aggregate``.

        By example:

            group_idx = [3, 0, 0, 1, 0, 3, 5, 5, 0, 4]
            a         = [13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7]
            ret       = [13.3, 2.5, 2.5, -8.2, 2.5, 13.3, 46.05, 46.05,  2.5 , 53.7]

        with ``func='mean'``. A typical use is demeaning within each group, as in
        ``a - uaggregate(group_idx, a, func='mean')``.

        With ``skip_negative_idx=True`` the item of a negative label is in no group and holds the ``fill_value``
        of the call, by default the one of a group of no item (``resolve_skipped_row_fill``): a nan for the mean,
        ``0`` for a sum of integers.

        A function of a value per item (``cumsum``, ``sort``, ...) answers its result as it is, the result
        of ``aggregate``: every item has its value already, a skipped one its fill.

        ``out`` gathers into the caller's array, of the shape of ``ret[group_idx]`` and the dtype of
        ``ret`` (numba implementation only); a function of a value per item writes into it as ``aggregate``
        writes into an ``out``.
        """
        func = kwargs.get("func", "sum")
        if has_one_result_per_item(resolve_name(func) or resolve_numpy_function(func)):
            return aggregate(group_idx, a, out=out, **kwargs)  # type: ignore[no-any-return]
        ret = aggregate(group_idx, a, **kwargs)
        is_skipping = bool(kwargs.get("skip_negative_idx"))
        fill_value: AFillValue = DEFAULT_FILL_VALUE
        if is_skipping:
            fill_value = resolve_skipped_row_fill(func, ret, kwargs.get("fill_value", DEFAULT_FILL_VALUE))
        if gather_into is not None:
            # (the labels are checked again only where rows are skipped, whose negative labels are filled)
            return gather_into(group_idx, ret, out, fill_value, is_skipping)  # type: ignore[no-any-return]
        if out is not None:
            raise NotImplementedError(OUT_ONLY_NUMBA)
        return unpack(group_idx, ret, fill_value)  # type: ignore[no-any-return]

    return uaggregate
