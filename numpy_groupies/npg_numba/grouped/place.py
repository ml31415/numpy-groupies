"""The placement of the values group by group: the counting sort that the
operations of the group path work on, sequential and in parallel.
"""

from typing import NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.checks import raise_too_large_for_size, resolve_max_groups
from numpy_groupies.npg_numba.mt import group_chunk_count, should_use_group_mt
from numpy_groupies.npg_numba.steps import group_count, group_place, group_ranges, group_starts
from numpy_groupies.validation import NEGATIVE_INDICES

# ---------------------------------------------------------------------------
# the counting sort and the range cut, at the module level - the four blocks
# below have no closure of their own (same source, same signature, same
# specializations), so ONE compiled artifact serves every operation that uses
# them; per-operation copies buy nothing (``njit_stable`` keys on source and
# closure, and neither differs here - the note at ``kernel.build.build_kernel`` is
# about the blocks whose closures do)

_count = njit_stable(group_count)
_starts = njit_stable(group_starts)
_place = njit_stable(group_place)
_ranges = njit_stable(group_ranges)


@njit_stable
def place_values(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, skip_negative_idx: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
    """The counting sort that places the values of every group in a block: the
    counts, the block starts, and the values in input order (a stable
    argsort's order, at a fraction of the cost).  The blocks it is built of
    have no closure of their own, so one compiled artifact serves every
    operation that uses them - and this one, the only place where they are
    put together.
    """
    counts = _count(group_idx, n_groups, skip_negative_idx)
    starts = _starts(counts)
    a_sorted = np.empty(group_idx.size, a.dtype)
    _place(group_idx, a, starts.copy(), a_sorted)
    return counts, starts, a_sorted


# the placement runs over the threads where the values are at least this many
# times the counters it needs for it, one per group and thread: the counters
# are eight bytes each, so they stay below four bytes a value
_PLACE_VALUES_PER_COUNTER = 2
# the counters of two chunks are kept this many cells apart, so that no two
# threads write into one cache line (two lines of 64 bytes)
_PLACE_PADDING = 16


@njit_stable(parallel=True)
def place_values_mt(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, n_chunks: int, skip_negative_idx: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
    """The counting sort of ``place_values`` over the threads, with its answer bit for bit.

    The values are cut into ``n_chunks`` consecutive chunks.  Every chunk
    counts its own values by group; the counts are then turned into the place
    of the first value of every chunk in every block - the chunks of a block
    one behind the other, so the values of a block keep the order of the
    input - and every chunk scatters its values from there.  No two chunks
    write into the same place.

    The counters are ``n_chunks * n_groups`` cells of eight bytes beside the
    values, which is what the caller weighs before it comes here.
    """
    n_values = group_idx.size
    counters = np.zeros((n_chunks, n_groups + _PLACE_PADDING), np.int64)
    faults = np.zeros(n_chunks, np.int64)
    for c in nb.prange(n_chunks):
        counter = counters[c]
        fault = 0
        for i in range(c * n_values // n_chunks, (c + 1) * n_values // n_chunks):
            g = group_idx[i]
            if g < 0:
                fault |= 1
            elif g >= n_groups:
                fault |= 2
            else:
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
                # a skipped index - the others were refused above
                continue
            a_sorted[cursor[g]] = a[i]
            cursor[g] += 1
    return counts, starts, a_sorted


class GroupMTSetup(NamedTuple):
    """The shared setup of the parallel drivers that cut the GROUPS into ranges -
    numba compiles the named tuple to the native struct a plain tuple becomes,
    the field access resolves when the caller is compiled."""

    counts: npt.NDArray[np.int64]  # the number of the values of every group
    starts: npt.NDArray[np.int64]  # where the block of every group starts
    a_sorted: npt.NDArray[np.number]  # the values, placed group by group
    edges: npt.NDArray[np.intp]  # the boundaries of the ranges
    largest: npt.NDArray[np.int64]  # the largest block of every range


@njit_stable
def group_mt_setup(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    n_groups_requested: int,
    ns_per_value: float,
    n_threads: int,
    skip_negative_idx: bool,
) -> GroupMTSetup | None:
    """the shared setup of the parallel drivers that cut the GROUPS into ranges.

    Cost-model gate, counting sort and range cut in one body for every
    operation of this shape; None keeps the call on the sequential path.
    None is safe because the callers unpack the setup before their prange
    loop and use plain variables in it: numba casts an Optional of a named
    tuple to its payload with a runtime check that fires inside prange bodies
    even when the value is valid - the cast belongs outside of the loop.
    Jitted and disk cached like everything a compiled caller reaches into:
    numba cannot resolve an uncached callee from cached caller code.
    """
    n_groups = resolve_max_groups(group_idx, n_groups_requested)
    n_values = group_idx.size
    if not should_use_group_mt(n_groups, n_threads, n_values, ns_per_value):
        return None
    if n_groups * n_threads * _PLACE_VALUES_PER_COUNTER <= n_values:
        counts, starts, a_sorted = place_values_mt(group_idx, a, n_groups, n_threads, skip_negative_idx)
    else:
        # too many groups for a counter per group and thread: their memory
        # would come close to the one of the values, and the pass over them
        # to the work of the counting it saves
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
    n_ranges = group_chunk_count(n_threads, n_groups)
    edges, largest = _ranges(counts, n_ranges)
    return GroupMTSetup(counts, starts, a_sorted, edges, largest)
