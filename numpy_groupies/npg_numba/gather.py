"""Gather aggregated results back onto the input positions."""

from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order, check_not_masked
from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.hints import unlikely
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numpy.gather import (
    check_rows_in_no_group_filled,
    gather_rows,
    resolve_gather_dtype_and_fill,
)
from numpy_groupies.typing import AFillValue, AResult
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    INTEGER_KINDS,
    UNPACK_INDEX_OUT_OF_RANGE,
    UNPACK_OUT_DTYPE,
    UNPACK_OUT_SHAPE,
)

# what the checked gather of a range of positions found, as flags: a negative index (a row in no group, filled),
# and an index beyond the rows of the result (refused)
_FOUND_NEGATIVE = 1
_FOUND_BEYOND = 2


# the annotations of the jitted functions below are documentation only - numba
# compiles from the argument types, the type checker needs them anyway; inlined,
# so the gather of all positions compiles with its range known to start at 0
@njit_stable(inline="always")
def _gather_chunk(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    fill: npt.NDArray[np.generic],
    start: int,
    stop: int,
    is_checked: bool,
) -> int:
    """The values of a range of positions gathered, and what the check of their indices found where ``is_checked``
    (the flags ``_FOUND_NEGATIVE``, ``_FOUND_BEYOND``): a position of an index that names no row holds the one value
    of ``fill``.  Two loops, so that the unchecked one is the plain gather by construction.  The check of every index
    costs the gather less than one pass over the smallest and the largest index before it (the pass reads the labels
    a second time)."""
    if not is_checked:
        for i in range(start, stop):
            out[i] = ret[group_idx[i]]
        return 0
    n_groups = np.uint64(ret.shape[0])
    found = 0
    for i in range(start, stop):
        # the index read as unsigned: a negative one is beyond every row, so that one comparison finds both, and the
        # gather by it needs no wraparound of a negative index (a fifth quicker than the signed index)
        index = np.uint64(group_idx[i])
        if unlikely(bool(index >= n_groups)):
            found |= _FOUND_NEGATIVE if group_idx[i] < 0 else _FOUND_BEYOND
            out[i] = fill[0]
            continue
        out[i] = ret[index]
    return found


@njit_stable
def _gather_1d(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    fill: npt.NDArray[np.generic],
    is_checked: bool,
) -> int:
    return _gather_chunk(ret, group_idx, out, fill, 0, group_idx.size, is_checked)


@njit_stable(parallel=True)
def _gather_1d_mt(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    fill: npt.NDArray[np.generic],
    is_checked: bool,
    n_threads: int,
) -> int:
    """The gather across the values, in the chunks of the threads: every value
    writes its own position, so the result is the sequential one.  Every chunk
    checks its own indices."""
    n_values = group_idx.size
    chunks = mt.chunk_count(n_threads, n_values)
    chunk = (n_values + chunks - 1) // chunks
    # the flags per chunk, no reduction: the reductions of a parallel loop are not found in the inlined chunk
    found = np.zeros(chunks, dtype=np.int64)
    for c in nb.prange(chunks):
        start = c * chunk
        stop = min(start + chunk, n_values)
        found[c] = _gather_chunk(ret, group_idx, out, fill, start, stop, is_checked)
    found_any = 0
    for c in range(chunks):
        found_any |= found[c]
    return found_any


def unpack(
    group_idx: npt.NDArray[np.integer], ret: AResult | list[Any], fill_value: AFillValue = DEFAULT_FILL_VALUE
) -> AResult:
    """The gather of a result: the result of the group of every value, and ``fill_value`` for a negative index, a
    row in no group - as ``npg_numpy.gather.unpack``, whose docstring has the rules."""
    # a pure python result is a list - gathered like any other sequence
    return gather_into(group_idx, ret if isinstance(ret, np.ndarray) else np.asarray(ret), None, fill_value, True)


def unpack_into(
    group_idx: npt.NDArray[np.integer],
    ret: npt.NDArray[np.generic],
    out: npt.NDArray[np.generic],
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
) -> npt.NDArray[np.generic]:
    """Like ``unpack``, but gathers into a caller-provided array.

    ``out`` must match the shape of ``ret[group_idx]`` and the dtype of ``ret``,
    and hold ``fill_value``: it is refused where it does not, as by a ``dtype=``
    of ``aggregate``.  Contiguous 1d inputs use the jitted loop (faster than fancy
    indexing at large sizes), anything else falls back to fancy indexing.  An
    index beyond the rows of ``ret`` is refused, and so is a negative one without
    a fill; ``out`` then holds a part of the gather at most, and is not to be read.
    """
    return gather_into(group_idx, ret, out, fill_value, True)


def gather_into(
    group_idx: npt.NDArray[np.integer],
    ret: npt.NDArray[np.generic],
    out: npt.NDArray[np.generic] | None,
    fill_value: AFillValue,
    is_checked: bool,
) -> npt.NDArray[np.generic]:
    """``unpack_into``, or ``unpack`` where ``out`` is None, with the indices of the jitted loop checked only
    where ``is_checked``: ``uaggregate`` checked its labels against the groups of the result already, and checks
    them here only for its skipped rows, which it fills.  Fancy indexing checks them in any case."""
    check_not_masked(group_idx, ret)
    group_idx = np.asanyarray(group_idx)
    if out is None:
        # the result in native byte order, as the values of aggregate(), and widened for the fill
        ret = cast_into_native_order(ret)
        dtype, fill = resolve_gather_dtype_and_fill(ret.dtype, fill_value, requested=False)
        ret = ret.astype(dtype, copy=False)
        out = np.empty(group_idx.shape + ret.shape[1:], dtype=ret.dtype)
    else:
        check_not_masked(out)
        _, fill = resolve_gather_dtype_and_fill(out.dtype, fill_value, requested=True)
    shape = group_idx.shape + ret.shape[1:]
    if out.shape != shape:
        raise ValueError(UNPACK_OUT_SHAPE.format(out_shape=out.shape, shape=shape))
    if out.dtype != ret.dtype:
        raise TypeError(UNPACK_OUT_DTYPE.format(out_dtype=out.dtype, dtype=ret.dtype))
    # the values of an object array are no type compiled code knows, nor arrays of another byte order (``out``
    # is the caller's and keeps its own), nor indices that are no integers (refused by ``gather_rows``)
    is_compiled = (
        not ret.dtype.hasobject
        and ret.dtype.isnative
        and group_idx.dtype.kind in INTEGER_KINDS
        and group_idx.dtype.isnative
        and group_idx.flags.c_contiguous
        and out.flags.c_contiguous
    )
    if not (group_idx.ndim == 1 and ret.ndim == 1 and is_compiled):
        out[...] = gather_rows(ret, group_idx, fill)
        return out
    # the fill as an array of one value of the result, which compiled code writes from; any value where there is
    # none, refused below where a row in no group needs it
    fill_row = np.zeros(1, dtype=out.dtype)
    if fill is not DEFAULT_FILL_VALUE:
        fill_row[0] = fill
    n_threads = mt.mt_thread_count()
    # one copy per value - nothing to accumulate, nothing to fold, and the
    # parallel region pays for itself from the size the reduction model names
    if (
        n_threads > 1
        and group_idx.size >= mt.GATHER_MT_MIN_VALUES
        and mt.estimate_mt_ratio(0, n_threads, group_idx.size, 0) <= mt.MT_MAX_RATIO
    ):
        found = mt.run_in_team(n_threads, _gather_1d_mt, ret, group_idx, out, fill_row, is_checked, n_threads)
    else:
        found = _gather_1d(ret, group_idx, out, fill_row, is_checked)
    if found & _FOUND_BEYOND:
        raise ValueError(UNPACK_INDEX_OUT_OF_RANGE.format(n_groups=ret.shape[0]))
    if found & _FOUND_NEGATIVE:
        check_rows_in_no_group_filled(fill, out.dtype)
    return out
