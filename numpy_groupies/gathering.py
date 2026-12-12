"""The aggregation broadcast back to the items: ``uaggregate`` answers every
item with the result of its group."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from numpy_groupies.typing import AResult, AValue


# the gather answers every item by its group: a skipped item has none
UAGGREGATE_SKIPS_NO_ROW = (
    "uaggregate answers every item by its group and takes no skip_negative_idx=True - "
    "an item of a skipped negative label has no group"
)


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
    """The ``uaggregate`` of an implementation: its aggregate, gathered by its
    ``unpack`` - and into an array of the caller by ``unpack_into``, where the
    implementation has one."""

    def uaggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        out: AResult | None = None,
        **kwargs: Any,
    ) -> AResult | list[Any]:
        """
        Aggregate the values of ``a`` by the groups in ``group_idx`` and broadcast the result
        back to the size of ``a``, so that every element carries the result of its own group.
        This is equivalent to ``unpack(group_idx, aggregate(group_idx, a, ...))``, i.e.
        ``aggregate(...)[group_idx]``, and takes the same arguments as ``aggregate``.

        By example:

            group_idx = [3, 0, 0, 1, 0, 3, 5, 5, 0, 4]
            a         = [13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7]
            ret       = [13.3, 2.5, 2.5, -8.2, 2.5, 13.3, 46.05, 46.05,  2.5 , 53.7]

        with ``func='mean'``. A typical use is demeaning within each group, as in
        ``a - uaggregate(group_idx, a, func='mean')``.

        Pass ``out`` to gather into an array provided by the caller, which must match the
        shape of ``ret[group_idx]`` and the dtype of ``ret``. Only the numba implementation
        supports this, the others raise ``NotImplementedError``.

        See also ``aggregate``, ``unpack``, ``unpack_into``.

        Every item is answered by its group, so ``skip_negative_idx=True`` is
        refused: the item of a skipped negative label has no group to be
        answered by.
        """
        if kwargs.get("skip_negative_idx"):
            raise ValueError(UAGGREGATE_SKIPS_NO_ROW)
        ret = aggregate(group_idx, a, **kwargs)
        if out is None:
            return unpack(group_idx, ret)  # type: ignore[no-any-return]
        if unpack_into is None:
            raise NotImplementedError("out= is only supported by the numba implementation")
        return unpack_into(group_idx, ret, out)  # type: ignore[no-any-return]

    return uaggregate
