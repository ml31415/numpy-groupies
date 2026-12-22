"""The runs of equal labels (``step_count``, ``step_indices``, public) and the
counting sort that places the values of every group in a contiguous block."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_SIZE_PREFIX


# the annotations of the jitted functions below are documentation only - numba
# compiles from the argument types, the type checker needs them anyway
@njit_stable
def _count_steps(group_idx: npt.NDArray[np.integer]) -> int:
    """The number of the runs of equal labels in ``group_idx``, none for an empty one."""
    cmp_pos = 0
    steps = 1
    if len(group_idx) < 1:
        return 0
    for i in range(len(group_idx)):
        if group_idx[cmp_pos] != group_idx[i]:
            cmp_pos = i
            steps += 1
    return steps


@njit_stable
def _find_step_indices(group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.intp]:
    """The edges of the runs of equal labels in ``group_idx``: the start of every run, then ``group_idx.size``."""
    ilen = _count_steps(group_idx) + 1
    indices = np.empty(ilen, np.intp)
    indices[0] = 0
    indices[-1] = group_idx.size
    cmp_pos = 0
    ri = 1
    for i in range(len(group_idx)):
        if group_idx[cmp_pos] != group_idx[i]:
            cmp_pos = i
            indices[ri] = i
            ri += 1
    return indices


# the public functions take labels of a non-native byte order from python, read
# in the native one as aggregate() reads them; jitted code calls the compiled
# loops through the overloads below
def step_count(group_idx: npt.NDArray[np.integer]) -> int:
    """The number of the runs of equal labels in ``group_idx``, none for an empty one."""
    return _count_steps(cast_into_native_order(np.asarray(group_idx)))


def step_indices(group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.intp]:
    """The edges of the runs of equal labels in ``group_idx``: the start of every run, then ``group_idx.size``."""
    return _find_step_indices(cast_into_native_order(np.asarray(group_idx)))


@register_overload(step_count)
def _step_count_overload(group_idx: npt.NDArray[np.integer]) -> Callable[..., int]:
    def _step_count(group_idx: npt.NDArray[np.integer]) -> int:
        return _count_steps(group_idx)

    return _step_count


@register_overload(step_indices)
def _step_indices_overload(group_idx: npt.NDArray[np.integer]) -> Callable[..., npt.NDArray[np.intp]]:
    def _step_indices(group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.intp]:
        return _find_step_indices(group_idx)

    return _step_indices


# the counting sort, as plain functions, compiled by their users
# (``grouped.place``, ``dispatching``)


def group_count(group_idx: npt.NDArray[np.integer], n_groups: int, skip_negative_idx: bool) -> npt.NDArray[np.int64]:
    """The number of the values of every group, the indices bounds-checked; a
    negative index is skipped or refused."""
    counts = np.zeros(n_groups, np.int64)
    for i in range(len(group_idx)):
        g = group_idx[i]
        if g < 0:
            if skip_negative_idx:
                continue
            raise ValueError(NEGATIVE_INDICES)
        if g >= n_groups:
            raise ValueError(TOO_LARGE_SIZE_PREFIX + str(n_groups))
        counts[g] += 1
    return counts


def group_starts(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """The first position of the block of every group."""
    return np.cumsum(counts) - counts


def group_place(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    cursor: npt.NDArray[np.int64],
    a_sorted: npt.NDArray[np.number],
) -> None:
    """Scatter the values into the blocks of their groups, past ``cursor``;
    a negative index is one the count skipped."""
    for i in range(len(group_idx)):
        g = group_idx[i]
        if g < 0:
            continue
        a_sorted[cursor[g]] = a[i]
        cursor[g] += 1


def group_ranges(
    counts: npt.NDArray[np.int64],
    n_ranges: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.int64]]:
    """The ``n_ranges + 1`` group boundaries of ranges of about equal value
    count, and the largest block of every range.

    Equal in values, not in groups: the pool hands the iterations out once,
    and a heavy range would keep the others waiting.  A group bigger than the
    target is a range of its own.  The largest blocks size the scratch of a
    range; summed they stay within the values.
    """
    n_groups = counts.size
    edges = np.zeros(n_ranges + 1, np.intp)
    largest = np.zeros(n_ranges, np.int64)
    total = int(counts.sum())
    target = max(total // n_ranges, 1)
    seen = 0
    part = 1
    for g in range(n_groups):
        seen += counts[g]
        while part < n_ranges and seen > part * target:
            # the group that passed the target still belongs to the range before
            edges[part] = g + 1
            part += 1
    # ranges the walk never reached - one big group cannot fill every target -
    # hold no groups at all
    for part in range(1, n_ranges):
        if edges[part] == 0:
            edges[part] = n_groups
    edges[n_ranges] = n_groups
    for part in range(n_ranges):
        for g in range(edges[part], edges[part + 1]):
            largest[part] = max(largest[part], counts[g])
    return edges, largest
