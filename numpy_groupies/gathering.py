"""The aggregation broadcast back to the items: ``uaggregate`` answers every
item with the result of its group."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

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


def bind_uaggregate(
    aggregate: Callable[..., Any],
    unpack: Callable[..., Any],
    unpack_into: Callable[..., Any] | None,
) -> UAggregate:
    """The ``uaggregate`` of an implementation: its aggregate gathered by ``unpack``, or by
    ``unpack_into`` into the caller's array where the implementation has one."""

    def uaggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        out: AResult | None = None,
        **kwargs: Any,
    ) -> AResult | list[Any]:
        """
        The aggregate of the group of every element of ``a``: ``aggregate(...)[group_idx]``.
        Takes the arguments of ``aggregate``; ``skip_negative_idx=True`` is refused (a skipped item has no group).

        By example:

            group_idx = [3, 0, 0, 1, 0, 3, 5, 5, 0, 4]
            a         = [13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7]
            ret       = [13.3, 2.5, 2.5, -8.2, 2.5, 13.3, 46.05, 46.05,  2.5 , 53.7]

        with ``func='mean'``. A typical use is demeaning within each group, as in
        ``a - uaggregate(group_idx, a, func='mean')``.

        ``out`` gathers into the caller's array, of the shape of ``ret[group_idx]`` and the dtype of
        ``ret`` (numba implementation only).
        """
        if kwargs.get("skip_negative_idx"):
            raise ValueError(UAGGREGATE_SKIPS_NO_ROW)
        ret = aggregate(group_idx, a, **kwargs)
        if out is None:
            return unpack(group_idx, ret)  # type: ignore[no-any-return]
        if unpack_into is None:
            raise NotImplementedError(OUT_ONLY_NUMBA)
        return unpack_into(group_idx, ret, out)  # type: ignore[no-any-return]

    return uaggregate
