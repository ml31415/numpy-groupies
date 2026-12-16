"""The collecting operation of the numpy implementation: the members of every
group, and the callable of the caller, which sees one group at a time."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numpy.steps import narrow_group_idx_for_sort
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import ARRAY_FILL_NOT_EMPTY


def array_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: Sequence[AScalar],
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.object_]:
    """groups a into separate arrays, keeping the order intact."""
    order_group_idx = np.argsort(narrow_group_idx_for_sort(group_idx), kind="stable")
    counts = np.bincount(group_idx, minlength=size)
    # a block per group - none where there is no group (``np.split`` would
    # answer the one empty block of no split)
    ends = np.cumsum(counts)
    ordered = a[order_group_idx]
    blocks = [ordered[end - count : end] for end, count in zip(ends, counts)]
    return blocks_to_object_array(blocks, group_idx, fill_value)


def apply_callable_per_group(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar | None,
    dtype: npt.DTypeLike | None = None,
    *,
    func: Callable[..., AScalar],
    **kwargs: Any,
) -> npt.NDArray[np.number]:
    """groups a by inds and applies func to each group in turn, into an array."""
    groups = array_op(group_idx, a, size, ())
    ret = np.full(size, fill_value, dtype=dtype or np.float64)

    for i, grp in enumerate(groups):
        if np.ndim(grp) == 1 and len(grp) > 0:
            ret[i] = func(grp)
    return ret


def blocks_to_object_array(
    blocks: Iterable[npt.NDArray[np.generic]],
    group_idx: npt.NDArray[np.integer],
    fill_value: AScalar | Sequence[AScalar] | None,
) -> npt.NDArray[np.object_]:
    """The blocks of the groups as an object array, one sequence per group.

    Built element by element - ``np.asanyarray`` would collapse equal-length
    groups into a regular array, losing the sequences. Empty groups take the
    fill value.
    The numba backend collects with it as well.
    """
    if fill_value is not None and not (
        np.isscalar(fill_value) or (isinstance(fill_value, Sequence) and len(fill_value) == 0)
    ):
        raise ValueError(ARRAY_FILL_NOT_EMPTY)
    blocks = list(blocks)
    ret = np.empty(len(blocks), dtype=object)
    for g, block in enumerate(blocks):
        ret[g] = block
    if fill_value is None or np.isscalar(fill_value):
        # an absent group is the one of an empty block - a row of a skipped
        # negative label is in none of them
        for g, block in enumerate(blocks):
            if len(block) == 0:
                ret[g] = fill_value
    return ret


# the operations of the module by the name of their function: the table the
# backend is put together from
OPS = {
    "array": array_op,
}
