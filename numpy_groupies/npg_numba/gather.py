"""Gather aggregated results back onto the input positions."""

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.hints import unlikely
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numpy.gather import gather_rows
from numpy_groupies.typing import AResult
from numpy_groupies.validation import (
    UNPACK_INDEX_OUT_OF_RANGE,
    UNPACK_OUT_DTYPE,
    UNPACK_OUT_SHAPE,
    is_index_out_of_range,
)


@register_overload(is_index_out_of_range, inline="always")
def _is_index_out_of_range_overload(index: Any, n_groups: Any) -> Callable[..., bool]:
    """``validation.is_index_out_of_range`` in compiled code, compared in the signedness of the index: a
    comparison of a uint64 with an int64 is one of floats."""
    if index in nb.types.unsigned_domain:

        def _is_unsigned_index_out_of_range(index: Any, n_groups: Any) -> bool:
            return bool(index >= np.uint64(n_groups))

        return _is_unsigned_index_out_of_range

    def _is_signed_index_out_of_range(index: Any, n_groups: Any) -> bool:
        # (a negative index within -n_groups counts from the end, see the python function)
        return bool((index >= n_groups) | (index < -n_groups))

    return _is_signed_index_out_of_range


# the annotations of the jitted functions below are documentation only - numba
# compiles from the argument types, the type checker needs them anyway; inlined,
# so the gather of all positions compiles with its range known to start at 0
@njit_stable(inline="always")
def _gather_chunk(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    start: int,
    stop: int,
    is_checked: bool,
) -> bool:
    """Whether an index of a range of positions names no row of ``ret``, checked only where ``is_checked``;
    the values of the other positions are gathered.  Two loops, so that the unchecked one is the plain gather
    by construction.  The check of every index costs the gather less than one pass over the smallest and the
    largest index before it (the pass reads the labels a second time)."""
    if not is_checked:
        for i in range(start, stop):
            out[i] = ret[group_idx[i]]
        return False
    n_groups = ret.shape[0]
    has_index_out_of_range = False
    for i in range(start, stop):
        index = group_idx[i]
        if unlikely(is_index_out_of_range(index, n_groups)):
            has_index_out_of_range = True
            continue
        out[i] = ret[index]
    return has_index_out_of_range


@njit_stable
def _gather_1d(
    ret: npt.NDArray[np.generic], group_idx: npt.NDArray[np.integer], out: npt.NDArray[np.generic], is_checked: bool
) -> bool:
    return _gather_chunk(ret, group_idx, out, 0, group_idx.size, is_checked)


@njit_stable(parallel=True)
def _gather_1d_mt(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    is_checked: bool,
    n_threads: int,
) -> bool:
    """The gather across the values, in the chunks of the threads: every value
    writes its own position, so the result is the sequential one.  Every chunk
    checks its own indices."""
    n_values = group_idx.size
    chunks = mt.chunk_count(n_threads, n_values)
    chunk = (n_values + chunks - 1) // chunks
    # a flag per chunk, no reduction: the reductions of a parallel loop are not found in the inlined chunk
    has_index_out_of_range = np.zeros(chunks, dtype=np.bool_)
    for c in nb.prange(chunks):
        start = c * chunk
        stop = min(start + chunk, n_values)
        has_index_out_of_range[c] = _gather_chunk(ret, group_idx, out, start, stop, is_checked)
    return bool(has_index_out_of_range.any())


def unpack(group_idx: npt.NDArray[np.integer], ret: AResult | list[Any]) -> AResult:
    """The gather of a result: the result of the group of every value.  An index that names no group of
    ``ret`` is refused (``validation.check_indices_in_range``)."""
    # a pure python result is a list - gathered like any other sequence
    return gather_into(group_idx, ret if isinstance(ret, np.ndarray) else np.asarray(ret), None, True)


def unpack_into(
    group_idx: npt.NDArray[np.integer], ret: npt.NDArray[np.generic], out: npt.NDArray[np.generic]
) -> npt.NDArray[np.generic]:
    """Like ``unpack``, but gathers into a caller-provided array.

    ``out`` must match the shape of ``ret[group_idx]`` and the dtype of ``ret``.
    Contiguous 1d inputs use the jitted loop (faster than fancy indexing at
    large sizes), anything else falls back to fancy indexing.  An index that
    names no group of ``ret`` is refused; ``out`` then holds a part of the
    gather at most, and is not to be read.
    """
    return gather_into(group_idx, ret, out, True)


def gather_into(
    group_idx: npt.NDArray[np.integer],
    ret: npt.NDArray[np.generic],
    out: npt.NDArray[np.generic] | None,
    is_checked: bool,
) -> npt.NDArray[np.generic]:
    """``unpack_into``, or ``unpack`` where ``out`` is None, with the indices of the jitted loop checked only
    where ``is_checked``: ``uaggregate`` checked its labels against the groups of the result already.  Fancy
    indexing checks them in any case."""
    group_idx = np.asanyarray(group_idx)
    if out is None:
        # the result in native byte order, as the values of aggregate()
        ret = cast_into_native_order(ret)
        out = np.empty(group_idx.shape + ret.shape[1:], dtype=ret.dtype)
    shape = group_idx.shape + ret.shape[1:]
    if out.shape != shape:
        raise ValueError(UNPACK_OUT_SHAPE.format(out_shape=out.shape, shape=shape))
    if out.dtype != ret.dtype:
        raise TypeError(UNPACK_OUT_DTYPE.format(out_dtype=out.dtype, dtype=ret.dtype))
    # the values of an object array are no type compiled code knows, nor arrays of another byte order (``out``
    # is the caller's and keeps its own)
    is_compiled = (
        not ret.dtype.hasobject
        and ret.dtype.isnative
        and group_idx.dtype.isnative
        and group_idx.flags.c_contiguous
        and out.flags.c_contiguous
    )
    if not (group_idx.ndim == 1 and ret.ndim == 1 and is_compiled):
        out[...] = gather_rows(ret, group_idx)
        return out
    n_threads = mt.mt_thread_count()
    # one copy per value - nothing to accumulate, nothing to fold, and the
    # parallel region pays for itself from the size the reduction model names
    if (
        n_threads > 1
        and group_idx.size >= mt.GATHER_MT_MIN_VALUES
        and mt.estimate_mt_ratio(0, n_threads, group_idx.size, 0) <= mt.MT_MAX_RATIO
    ):
        has_index_out_of_range = mt.run_in_team(n_threads, _gather_1d_mt, ret, group_idx, out, is_checked, n_threads)
    else:
        has_index_out_of_range = _gather_1d(ret, group_idx, out, is_checked)
    if has_index_out_of_range:
        raise ValueError(UNPACK_INDEX_OUT_OF_RANGE.format(n_groups=ret.shape[0]))
    return out
