"""The aggregation broadcast back to the items: ``uaggregate`` answers every
item with the result of its group."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from numpy_groupies.functions import has_one_result_per_item
from numpy_groupies.registry import resolve_name, resolve_numpy_function
from numpy_groupies.validation import OUT_ONLY_NUMBA, UAGGREGATE_SKIPS_NO_ROW

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AResult, AValue


class UAggregate(Protocol):
    """The signature of ``uaggregate``."""

    def __call__(
        self,
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        out: AResult | None = None,
        **kwargs: Any,
    ) -> AResult | list[Any]: ...


def has_result_per_item(func: object) -> bool:
    """Whether ``aggregate`` with ``func`` answers a value per item (``cumsum``, ``sort`` and the other functions
    of ``functions.has_one_result_per_item``, their aliases too), which ``uaggregate`` answers as it is."""
    return has_one_result_per_item(resolve_name(func) or resolve_numpy_function(func))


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
        Takes the arguments of ``aggregate``; ``skip_negative_idx=True`` is refused (a skipped item has no group).

        By example:

            group_idx = [3, 0, 0, 1, 0, 3, 5, 5, 0, 4]
            a         = [13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7]
            ret       = [13.3, 2.5, 2.5, -8.2, 2.5, 13.3, 46.05, 46.05,  2.5 , 53.7]

        with ``func='mean'``. A typical use is demeaning within each group, as in
        ``a - uaggregate(group_idx, a, func='mean')``.

        A function of a value per item (``cumsum``, ``sort``, ...) answers its result as it is, the result
        of ``aggregate``: every item has its value already.

        ``out`` gathers into the caller's array, of the shape of ``ret[group_idx]`` and the dtype of
        ``ret`` (numba implementation only); a function of a value per item writes into it as ``aggregate``
        writes into an ``out``.
        """
        if kwargs.get("skip_negative_idx"):
            raise ValueError(UAGGREGATE_SKIPS_NO_ROW)
        if has_result_per_item(kwargs.get("func", "sum")):
            return aggregate(group_idx, a, out=out, **kwargs)  # type: ignore[no-any-return]
        ret = aggregate(group_idx, a, **kwargs)
        if gather_into is not None:
            return gather_into(group_idx, ret, out, False)  # type: ignore[no-any-return]
        if out is not None:
            raise NotImplementedError(OUT_ONLY_NUMBA)
        return unpack(group_idx, ret)  # type: ignore[no-any-return]

    return uaggregate
