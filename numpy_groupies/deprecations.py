"""The labelling helpers that run out: each is the line of numpy that does its job, with a ``DeprecationWarning``
that names the replacement; they go in 1.0 at the latest.

They keep what they answered so far - the dropped groups of ``relabel_masked`` in the group 0, the group 0 of
``relabel_groups_unique`` kept, the falsy values of ``label_contiguous`` at 0 - except what was wrong: a negative
label is refused in the words of ``aggregate``, an empty input gives an empty result, a negative count of
``multi_arange`` is refused.  numpy is imported inside them: the package loads without it.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy_groupies as npg
from numpy_groupies.validation import (
    LABEL_CONTIGUOUS_DEPRECATED,
    MASK_WITHOUT_GROUP_0,
    MULTI_ARANGE_DEPRECATED,
    MULTI_ARANGE_NEGATIVE_COUNT,
    NEGATIVE_INDICES,
    RELABEL_GROUPS_UNIQUE_DEPRECATED,
    RELABEL_MASKED_DEPRECATED,
    STEP_COUNT_DEPRECATED,
    STEP_INDICES_DEPRECATED,
    STEPS_NOT_1D,
    VALUES_NOT_1D,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

__all__ = [
    "label_contiguous",
    "label_contiguous_1d",
    "multi_arange",
    "relabel_groups_masked",
    "relabel_groups_unique",
    "relabel_masked",
    "step_count",
    "step_indices",
]


def _warn_deprecated(message: str) -> None:
    """Warn that a function runs out, at the line of its caller (the caller of the function that warns)."""
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def _read_labels(group_idx: npt.ArrayLike) -> npt.NDArray[Any]:
    """The labels as an array, an empty one of integers where there are none; a negative label is refused."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    labels = np.asarray(group_idx)
    if labels.size == 0:
        return np.zeros(0, dtype=np.intp)
    if labels.dtype.kind == "i" and labels.min() < 0:
        raise ValueError(NEGATIVE_INDICES)
    return labels


def _relabel_into_group_0(group_idx: npt.ArrayLike, keep_group: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The labels of the groups kept, the gaps closed; the rows of a dropped group in the group 0, always kept."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    labels = _read_labels(group_idx)
    keep = np.asarray(keep_group).astype(bool)
    if keep.size == 0:
        raise ValueError(MASK_WITHOUT_GROUP_0)
    keep[0] = True
    relabelled = np.where(keep, np.cumsum(keep) - 1, 0)[labels]
    return cast("npt.NDArray[np.intp]", relabelled)


def relabel_masked(group_idx: npt.ArrayLike, keep_group: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The group labels without the ones the mask drops, the gaps filled and the order kept; deprecated.

    The rows of a dropped group go to the group 0, which is always kept. Example: dropping group 2 of
    ``[0 3 3 0 2 5]`` relabels 3 and 5 to 2 and 4.
    """
    _warn_deprecated(RELABEL_MASKED_DEPRECATED.format(name="relabel_masked"))
    return _relabel_into_group_0(group_idx, keep_group)


def relabel_groups_masked(group_idx: npt.ArrayLike, keep_group: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """``relabel_masked`` under its old name; deprecated."""
    _warn_deprecated(RELABEL_MASKED_DEPRECATED.format(name="relabel_groups_masked"))
    return _relabel_into_group_0(group_idx, keep_group)


def relabel_groups_unique(group_idx: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The group labels with the gaps filled, the order kept and the group 0 kept even if it is empty; deprecated.

    ``[3, 1, 3]`` gives ``[2, 1, 2]``, where ``relabel_dense`` gives ``[1, 0, 1]``.
    """
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    _warn_deprecated(RELABEL_GROUPS_UNIQUE_DEPRECATED)
    labels = _read_labels(group_idx)
    with_group_0 = np.concatenate([np.zeros(1, dtype=labels.dtype), labels])
    relabel_dense = npg.relabel_dense
    assert relabel_dense is not None
    return relabel_dense(with_group_0)[1:]


def _label_blocks(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The contiguous blocks of equal truthy values numbered from 1 on, the falsy values 0."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    x = np.asarray(values)
    if x.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    is_truthy = x.astype(bool)
    is_start = np.r_[is_truthy[:1], (x[1:] != x[:-1]) & is_truthy[1:]]
    blocks = np.cumsum(is_start, dtype=np.intp) * is_truthy
    return cast("npt.NDArray[np.intp]", blocks)


def label_contiguous(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Labels of the contiguous blocks of equal (or truthy) values, numbered in order; falsy values get 0;
    deprecated.

    Example: ``[F T T F F T]`` gives ``[0 1 1 0 0 2]``.
    """
    _warn_deprecated(LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous"))
    return _label_blocks(values)


def label_contiguous_1d(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """``label_contiguous`` under its old name; deprecated."""
    _warn_deprecated(LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous_1d"))
    return _label_blocks(values)


def _read_runs(group_idx: npt.ArrayLike) -> npt.NDArray[Any]:
    """The values whose runs are asked for, a 1d array."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    values = np.asarray(group_idx)
    if values.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    return values


def step_count(group_idx: npt.ArrayLike) -> int:
    """The number of the runs of equal values in ``group_idx``, none for an empty one; deprecated."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    _warn_deprecated(STEP_COUNT_DEPRECATED)
    values = _read_runs(group_idx)
    if values.size == 0:
        return 0
    return 1 + int(np.count_nonzero(values[1:] != values[:-1]))


def step_indices(group_idx: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The edges of the runs of equal values in ``group_idx``: 0, the start of every other run and the size;
    ``[0]`` for an empty one; deprecated."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    _warn_deprecated(STEP_INDICES_DEPRECATED)
    values = _read_runs(group_idx)
    if values.size == 0:
        return np.zeros(1, dtype=np.intp)
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, values.size]
    return cast("npt.NDArray[np.intp]", edges.astype(np.intp, copy=False))


def multi_arange(n: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Concatenated ``np.arange`` runs: ``n = [0, 0, 3, 0, 2, 2, 1]`` gives ``[0, 1, 2, 0, 1, 0, 1, 0]``;
    deprecated. A negative count is refused with a ``ValueError``."""
    import numpy as np  # noqa: PLC0415 - numpy is optional to this module

    _warn_deprecated(MULTI_ARANGE_DEPRECATED)
    counts = np.asarray(n)
    if counts.ndim != 1:
        raise ValueError(STEPS_NOT_1D)
    counts = counts.astype(np.intp, casting="same_kind")
    if counts.size and counts.min() < 0:
        raise ValueError(MULTI_ARANGE_NEGATIVE_COUNT.format(count=int(counts.min())))
    ranks = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return cast("npt.NDArray[np.intp]", ranks)
