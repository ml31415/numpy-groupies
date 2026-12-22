"""Gather aggregated results back onto the input positions."""

from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.typing import AResult
from numpy_groupies.validation import UNPACK_OUT_DTYPE, UNPACK_OUT_SHAPE


# the annotations of the jitted functions below are documentation only - numba
# compiles from the argument types, the type checker needs them anyway
@njit_stable
def _gather_chunk(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    start: int,
    stop: int,
) -> None:
    """The gather of the values of a range of positions."""
    for i in range(start, stop):
        out[i] = ret[group_idx[i]]


@njit_stable
def _gather_1d(
    ret: npt.NDArray[np.generic], group_idx: npt.NDArray[np.integer], out: npt.NDArray[np.generic]
) -> npt.NDArray[np.generic]:
    _gather_chunk(ret, group_idx, out, 0, group_idx.size)
    return out


@njit_stable(parallel=True)
def _gather_1d_mt(
    ret: npt.NDArray[np.generic],
    group_idx: npt.NDArray[np.integer],
    out: npt.NDArray[np.generic],
    n_threads: int,
) -> npt.NDArray[np.generic]:
    """The gather across the values, in the chunks of the threads: every value
    writes its own position, so the result is the sequential one."""
    n_values = group_idx.size
    chunks = mt.chunk_count(n_threads, n_values)
    chunk = (n_values + chunks - 1) // chunks
    for c in nb.prange(chunks):
        start = c * chunk
        stop = min(start + chunk, n_values)
        _gather_chunk(ret, group_idx, out, start, stop)
    return out


def unpack(group_idx: npt.NDArray[np.integer], ret: AResult | list[Any]) -> AResult:
    """The gather of a result: the result of the group of every value."""
    if not isinstance(ret, np.ndarray):
        # a pure python result is a list - gathered like any other sequence
        ret = np.asarray(ret)
    # the result in native byte order, as the values of aggregate()
    native_ret: npt.NDArray[np.generic] = cast_into_native_order(ret)
    group_idx = np.asanyarray(group_idx)
    out = np.empty(group_idx.shape + native_ret.shape[1:], dtype=native_ret.dtype)
    return unpack_into(group_idx, native_ret, out)


def unpack_into(
    group_idx: npt.NDArray[np.integer], ret: npt.NDArray[np.generic], out: npt.NDArray[np.generic]
) -> npt.NDArray[np.generic]:
    """Like ``unpack``, but gathers into a caller-provided array.

    ``out`` must match the shape of ``ret[group_idx]`` and the dtype of ``ret``.
    Contiguous 1d inputs use the jitted loop (faster than fancy indexing at
    large sizes), anything else falls back to fancy indexing.
    """
    group_idx = np.asanyarray(group_idx)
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
    if group_idx.ndim == 1 and ret.ndim == 1 and is_compiled:
        n_threads = mt.mt_thread_count()
        # one copy per value - nothing to accumulate, nothing to fold, and the
        # parallel region pays for itself from the size the reduction model names
        if (
            n_threads > 1
            and group_idx.size >= mt.GATHER_MT_MIN_VALUES
            and mt.estimate_mt_ratio(0, n_threads, group_idx.size, 0) <= mt.MT_MAX_RATIO
        ):
            return mt.run_in_team(n_threads, _gather_1d_mt, ret, group_idx, out, n_threads)
        return _gather_1d(ret, group_idx, out)
    out[...] = ret[group_idx]
    return out
