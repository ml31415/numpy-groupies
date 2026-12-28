"""The column of a state the kernels add values up in, beside the array of the results."""

from collections.abc import Callable
from typing import Any, Protocol

import numba as nb
import numpy as np

from numpy_groupies.dtypes import resolve_sum_dtype
from numpy_groupies.npg_numba.jit import register_overload


def allocate_out_and_sums(n_groups: int, out_dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """The arrays ``out`` and ``sums`` of a state that adds up: the results in their dtype, and the sums, zeros in the
    dtype they are added up in (``dtypes.resolve_sum_dtype``).  Where the two dtypes are the same (``float64``,
    integers) both are one array, and nothing is held twice; else ``out`` is left unset, the finishing pass writes
    every group of it.  An overload, since only the compiler can choose between arrays of different types."""
    raise NotImplementedError


@register_overload(allocate_out_and_sums)
def _allocate_out_and_sums_overload(n_groups: int, out_dtype: np.dtype) -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    # the dtype of the results reaches the typing as the numba type of a dtype
    out_type: Any = out_dtype
    own_dtype = nb.np.numpy_support.as_dtype(out_type.dtype)
    sum_dtype = resolve_sum_dtype(own_dtype)
    if sum_dtype == own_dtype:

        def _impl_shared(n_groups: int, out_dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
            out = np.zeros(n_groups, out_dtype)
            return out, out

        return _impl_shared

    def _impl_apart(n_groups: int, out_dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
        return np.empty(n_groups, out_dtype), np.zeros(n_groups, sum_dtype)

    return _impl_apart


class _SumsAndResults(Protocol):
    """What the states that add up have in common."""

    @property
    def out(self) -> np.ndarray: ...
    @property
    def sums(self) -> np.ndarray: ...


def write_sums(st: _SumsAndResults, n_values: int) -> None:
    """The gate of the kernels whose results are the sums themselves: writes them into ``out``, each rounded once;
    nothing where the sums are in ``out`` already."""
    out, sums = st.out, st.sums
    if out is not sums:
        for g in range(out.size):
            out[g] = sums[g]


def count_out_and_sum_bytes(out_dtype: np.dtype) -> int:
    """The bytes ``allocate_out_and_sums`` takes per group: 8 for ``float64``, 4 + 8 for ``float32``."""
    sum_dtype = resolve_sum_dtype(out_dtype)
    return out_dtype.itemsize if sum_dtype == out_dtype else out_dtype.itemsize + sum_dtype.itemsize
