"""The placement of the values group by group: the counting sort that the
operations of the group path work on, sequential and in parallel.
"""

from typing import NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.hints import unlikely
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.checks import raise_too_large_for_size
from numpy_groupies.npg_numba.mt import group_chunk_count, should_use_group_mt
from numpy_groupies.npg_numba.steps import group_count, group_place, group_ranges, group_starts
from numpy_groupies.validation import NEGATIVE_INDICES

# no closures, so one compiled artifact serves every operation (``njit_stable``
# keys on source and closure)

_count = njit_stable(group_count)
_starts = njit_stable(group_starts)
_place = njit_stable(group_place)
_ranges = njit_stable(group_ranges)


@njit_stable
def place_values(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, skip_negative_idx: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
    """The counting sort: the counts, the block starts and the values placed
    group by group in input order."""
    counts = _count(group_idx, n_groups, skip_negative_idx)
    starts = _starts(counts)
    a_sorted = np.empty(group_idx.size, a.dtype)
    _place(group_idx, a, starts.copy(), a_sorted)
    return counts, starts, a_sorted


# the placement runs over threads where there are at least 2 values per counter
# (one 8-byte counter per two values is 4 bytes of counters per value)
_PLACE_VALUES_PER_COUNTER = 2
# counters of two chunks are 16 cells (two cache lines) apart
_PLACE_PADDING = 16


@njit_stable(parallel=True)
def place_values_mt(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, n_chunks: int, skip_negative_idx: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
    """``place_values`` over threads, bit for bit: every chunk counts its
    values by group, the counts become the first place of each chunk in each
    block, every chunk scatters from there."""
    n_values = group_idx.size
    counters = np.zeros((n_chunks, n_groups + _PLACE_PADDING), np.int64)
    faults = np.zeros(n_chunks, np.int64)
    for c in nb.prange(n_chunks):
        counter = counters[c]
        fault = 0
        for i in range(c * n_values // n_chunks, (c + 1) * n_values // n_chunks):
            g = group_idx[i]
            # the refused rows are marked unlikely: laid out in line, their blocks
            # put a taken branch behind every row.  A skipped row is routine
            # and not marked (as in the kernel loop of build_kernel)
            if skip_negative_idx:
                if g < 0:
                    continue
            elif unlikely(g < 0):
                fault |= 1
                continue
            if unlikely(g >= n_groups):
                fault |= 2
                continue
            counter[g] += 1
        faults[c] = fault
    fault = 0
    for c in range(n_chunks):
        fault |= faults[c]
    if fault & 1 and not skip_negative_idx:
        raise ValueError(NEGATIVE_INDICES)
    if fault & 2:
        raise_too_large_for_size(n_groups)
    counts = np.zeros(n_groups, np.int64)
    starts = np.empty(n_groups, np.int64)
    total = 0
    for g in range(n_groups):
        starts[g] = total
        for c in range(n_chunks):
            in_chunk = counters[c, g]
            counters[c, g] = total
            total += in_chunk
        counts[g] = total - starts[g]
    a_sorted = np.empty(n_values, a.dtype)
    for c in nb.prange(n_chunks):
        cursor = counters[c]
        for i in range(c * n_values // n_chunks, (c + 1) * n_values // n_chunks):
            g = group_idx[i]
            if g < 0:
                continue
            a_sorted[cursor[g]] = a[i]
            cursor[g] += 1
    return counts, starts, a_sorted


class GroupMTSetup(NamedTuple):
    """The shared setup of the parallel drivers that cut the groups into ranges."""

    counts: npt.NDArray[np.int64]  # the number of the values of every group
    starts: npt.NDArray[np.int64]  # where the block of every group starts
    a_sorted: npt.NDArray[np.number]  # the values, placed group by group
    edges: npt.NDArray[np.intp]  # the boundaries of the ranges
    largest: npt.NDArray[np.int64]  # the largest block of every range


@njit_stable
def group_mt_setup(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    n_groups: int,
    ns_per_value: float,
    n_threads: int,
    skip_negative_idx: bool,
) -> GroupMTSetup | None:
    """The counts, block starts, placed values, range edges and largest blocks of an operation of this
    shape (``GroupMTSetup``), or ``None`` where the call stays sequential.  Callers unpack it before their prange:
    numba's Optional-to-payload cast fires inside prange bodies even when the
    value is valid."""
    n_values = group_idx.size
    if not should_use_group_mt(n_groups, n_threads, n_values, ns_per_value):
        return None
    if n_groups * n_threads * _PLACE_VALUES_PER_COUNTER <= n_values:
        counts, starts, a_sorted = place_values_mt(group_idx, a, n_groups, n_threads, skip_negative_idx)
    else:
        # too many groups for a counter per group and thread: their memory
        # would approach the values'
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
    n_ranges = group_chunk_count(n_threads, n_groups)
    edges, largest = _ranges(counts, n_ranges)
    return GroupMTSetup(counts, starts, a_sorted, edges, largest)
