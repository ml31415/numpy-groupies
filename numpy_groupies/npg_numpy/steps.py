"""The gathering of the values group by group of the numpy implementation, and the bounds of the groups."""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt


class GroupOrder(NamedTuple):
    """The values of the groups, gathered group by group."""

    sortidx: npt.NDArray[np.intp]
    group_idx: npt.NDArray[np.integer]
    values: npt.NDArray[np.number]
    starts: npt.NDArray[np.intp]
    counts: npt.NDArray[np.intp]


def narrow_group_idx_for_sort(group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.integer]:
    """The group indices as int16 where they fit (the radix sort is faster)."""
    if group_idx.size == 0:
        return group_idx
    if group_idx.min() < 0 or group_idx.max() > np.iinfo(np.int16).max:
        return group_idx
    return group_idx.astype(np.int16)


def find_group_bounds(group_idx_srt: npt.NDArray[np.integer]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """The start and the length of every run of equal indices in the sorted group indices."""
    if group_idx_srt.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    new_group = np.empty(group_idx_srt.size, dtype=bool)
    new_group[0] = True
    np.not_equal(group_idx_srt[1:], group_idx_srt[:-1], out=new_group[1:])
    starts = np.flatnonzero(new_group)
    counts = np.diff(np.append(starts, group_idx_srt.size))
    return starts, counts


def gather_groups(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    good: npt.NDArray[np.bool_] | None = None,
) -> GroupOrder:
    """The values of every group in one contiguous block, in input order, and the bounds of the groups.

    ``good`` holds values back (the nans of nunique, say); the masked index copy is released before the
    sort, which needs a buffer of its own.
    """
    if good is None:
        sortidx = np.argsort(narrow_group_idx_for_sort(group_idx), kind="stable")
        group_idx_srt = group_idx[sortidx]
        a_srt = a[sortidx]
    else:
        sortidx = np.argsort(narrow_group_idx_for_sort(group_idx[good]), kind="stable")
        group_idx_srt = group_idx[good][sortidx]
        a_srt = a[good][sortidx]
    starts, counts = find_group_bounds(group_idx_srt)
    return GroupOrder(sortidx, group_idx_srt, a_srt, starts, counts)
