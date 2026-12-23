"""The collecting operation of the numpy implementation: the members of every
group, and the callable of the caller, which sees one group at a time."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import resolve_callable_dtype_and_fill, scalar_dtype
from numpy_groupies.npg_numpy.steps import narrow_group_idx_for_sort
from numpy_groupies.registry import call_on_no_values
from numpy_groupies.temporal import resolve_callable_temporal_fill
from numpy_groupies.typing import AFillValue, AScalar
from numpy_groupies.validation import (
    ARRAY_FILL_NOT_EMPTY,
    BYTES_KINDS,
    STRING_KINDS,
    TEMPORAL_KINDS,
    check_callable_results_are_strings,
    check_callable_results_are_temporal,
    check_requested_string_dtype,
    check_result_fits_memory,
)


def array_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: Sequence[AScalar],
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.object_]:
    """The values of every group as an array, in input order."""
    order_group_idx = np.argsort(narrow_group_idx_for_sort(group_idx), kind="stable")
    counts = np.bincount(group_idx, minlength=size)
    # a block per group (``np.split`` would answer one empty block for no split)
    ends = np.cumsum(counts)
    ordered = a[order_group_idx]
    blocks = [ordered[end - count : end] for end, count in zip(ends, counts)]
    return blocks_to_object_array(blocks, group_idx, fill_value)


def apply_callable_per_group(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None = None,
    *,
    func: Callable[..., AScalar],
) -> npt.NDArray[np.number]:
    """``func`` applied to the values of every group, into an array of the dtype of its answers
    (``dtypes.resolve_callable_dtype_and_fill``); an answer of that dtype larger than the memory of the
    machine is refused before it is allocated (``validation.check_result_fits_memory``)."""
    groups = array_op(group_idx, a, size, ())
    groups_with_values = [i for i, grp in enumerate(groups) if np.ndim(grp) == 1 and len(grp) > 0]
    results = [func(groups[i]) for i in groups_with_values]
    result_dtype = None
    if dtype is None:
        result_dtype = _resolve_dtype_of_callable_results(func, results, scalar_dtype(a))
    else:
        _check_requested_dtype_holds_strings(func, dtype, results)
    # (the fill is checked here, after the callable has run: only its results tell the dtype it has to hold)
    dtype, fill_value = resolve_callable_dtype_and_fill(func, dtype, result_dtype, scalar_dtype(a), fill_value)
    if dtype.kind in TEMPORAL_KINDS:
        fill_value = resolve_callable_temporal_fill(fill_value, dtype)
    check_result_fits_memory(size, np.dtype(dtype).itemsize)
    ret = np.full(size, fill_value, dtype=dtype)

    # an answer beyond a narrower float dtype is its infinity, as in the named functions
    with np.errstate(over="ignore"):
        for i, result in zip(groups_with_values, results):
            ret[i] = result
    return ret


def _resolve_dtype_of_callable_results(
    func: Callable[..., AScalar], results: list[AScalar], values_dtype: np.dtype
) -> np.dtype | None:
    """The dtype numpy gives the answers of the callable together; where no group answers, the dtype of its
    answer for no values, as numba infers it from the type of the values. ``None`` where the callable answers
    no values with an exception (``x[0]``) or the answers are a sequence per group. Strings beside numbers,
    which numpy would make strings of, are refused (``validation.check_callable_results_are_strings``), and
    so are dates or durations beside values of another kind or unit
    (``validation.check_callable_results_are_temporal``)."""
    if not results:
        results = call_on_no_values(func, np.empty(0, dtype=values_dtype))
        if not results:
            return None
    results_array = np.asarray(results)
    if results_array.ndim != 1:
        return None
    if results_array.dtype.kind in STRING_KINDS:
        # (numpy makes strings of the numbers beside strings)
        check_callable_results_are_strings(func, results)
    if results_array.dtype.kind in TEMPORAL_KINDS + "O":
        # (numpy reads numbers beside durations as their ticks, durations beside dates as dates, and makes
        # objects of numbers beside dates)
        check_callable_results_are_temporal(func, results)
    return results_array.dtype


def _check_requested_dtype_holds_strings(
    func: Callable[..., AScalar], dtype: npt.DTypeLike, results: list[AScalar]
) -> None:
    """Refuse a dtype of strings or bytes asked for that does not hold the strings the callable answers, as for
    ``first`` of strings (``validation.check_requested_string_dtype``): bytes, or strings narrower than the longest
    of them. Strings are the answers of every group (``validation.check_callable_results_are_strings``); answers
    without a string are not asked, nor is a dtype of numbers or objects, which numpy casts the strings into."""
    if np.dtype(dtype).kind not in STRING_KINDS + BYTES_KINDS or not any(isinstance(result, str) for result in results):
        return
    check_callable_results_are_strings(func, results)
    check_requested_string_dtype(dtype, np.asarray(results).dtype)


def blocks_to_object_array(
    blocks: Iterable[npt.NDArray[np.generic]],
    group_idx: npt.NDArray[np.integer],
    fill_value: AScalar | Sequence[AScalar] | None,
) -> npt.NDArray[np.object_]:
    """The blocks as an object array, one sequence per group, built element by element (``np.asanyarray``
    would stack equal-length blocks). Empty groups take the fill. The numba implementation collects with it too.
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
        for g, block in enumerate(blocks):
            if len(block) == 0:
                ret[g] = fill_value
    return ret


OPS = {
    "array": array_op,
}
