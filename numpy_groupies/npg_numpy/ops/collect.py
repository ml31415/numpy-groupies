"""The collecting operation of the numpy implementation: the members of every
group, and the callable of the caller, which sees one group at a time."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import resolve_callable_dtype_and_fill, scalar_dtype
from numpy_groupies.npg_numpy.steps import narrow_group_idx_for_sort
from numpy_groupies.typing import AFillValue, AScalar
from numpy_groupies.validation import ARRAY_FILL_NOT_EMPTY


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
    check_memory: Callable[[np.dtype], None] | None = None,
) -> npt.NDArray[np.number]:
    """``func`` applied to the values of every group, into an array of the dtype of its answers
    (``dtypes.resolve_callable_dtype_and_fill``).  ``check_memory`` refuses an answer of that dtype larger
    than the memory of the machine (``inputs.check_answer_memory_of_input``), before it is allocated."""
    groups = array_op(group_idx, a, size, ())
    answered = [i for i, grp in enumerate(groups) if np.ndim(grp) == 1 and len(grp) > 0]
    answers = [func(groups[i]) for i in answered]
    answer_dtype = None
    if dtype is None:
        answer_dtype = _resolve_answers_dtype(func, answers, scalar_dtype(a))
    dtype, fill_value = resolve_callable_dtype_and_fill(func, dtype, answer_dtype, scalar_dtype(a), fill_value)
    if check_memory is not None:
        check_memory(dtype)
    ret = np.full(size, fill_value, dtype=dtype)

    # an answer beyond a narrower float dtype is its infinity, as in the named functions
    with np.errstate(over="ignore"):
        for i, answer in zip(answered, answers):
            ret[i] = answer
    return ret


def _resolve_answers_dtype(
    func: Callable[..., AScalar], answers: list[AScalar], values_dtype: np.dtype
) -> np.dtype | None:
    """The dtype numpy gives the answers of the callable together; where no group answers, the dtype of its
    answer for no values, as numba infers it from the type of the values. ``None`` where the callable answers
    no values with an exception (``x[0]``) or the answers are a sequence per group."""
    if not answers:
        try:
            answers = [func(np.empty(0, dtype=values_dtype))]
        except Exception:  # noqa: BLE001 - any refusal of no values by the callable of the caller
            return None
    answers_array = np.asarray(answers)
    return answers_array.dtype if answers_array.ndim == 1 else None


def blocks_to_object_array(
    blocks: Iterable[npt.NDArray[np.generic]],
    group_idx: npt.NDArray[np.integer],
    fill_value: AScalar | Sequence[AScalar] | None,
) -> npt.NDArray[np.object_]:
    """The blocks as an object array, one sequence per group, built element by element (``np.asanyarray``
    would stack equal-length blocks). Empty groups take the fill. The numba backend collects with it too.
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
