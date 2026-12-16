"""numpy's ``ufunc.at`` as a participant of the benchmark: sum, prod, len,
min, max, all, any, allnan and anynan; other functions raise NotImplementedError.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.benchmarks._shared import name_function, refuse_temporal
from numpy_groupies.validation import count_groups


def _accumulator_dtype(dtype: np.dtype) -> np.dtype:
    """The dtype a sum or a product of ``dtype`` accumulates in: the wide
    integer of its sign for flags and integers, the dtype itself otherwise."""
    if dtype.kind == "u":
        return np.dtype(np.uint64)
    if dtype.kind in "bi":
        return np.dtype(np.int64)
    return dtype


def _sum(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    ret = np.zeros(count_groups(group_idx), dtype=_accumulator_dtype(a.dtype))
    np.add.at(ret, group_idx, a)
    return ret


def _prod(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    ret = np.ones(count_groups(group_idx), dtype=_accumulator_dtype(a.dtype))
    np.multiply.at(ret, group_idx, a)
    return ret


def _len(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    ret = np.zeros(count_groups(group_idx), dtype=np.int64)
    np.add.at(ret, group_idx, 1)
    return ret


def _extreme(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], ufunc: np.ufunc, start: Any) -> npt.NDArray[Any]:
    """The smallest or the largest value of every group, a nan where the
    group holds one; a group without a value answers nan or 0."""
    n_groups = count_groups(group_idx)
    ret = np.full(n_groups, start, dtype=a.dtype)
    with np.errstate(invalid="ignore"):
        # a nan against a number is the nan, and no fault
        ufunc.at(ret, group_idx, a)
    is_present = np.zeros(n_groups, dtype=bool)
    is_present[group_idx] = True
    ret[~is_present] = np.nan if a.dtype.kind in "fc" else 0
    return ret


def _min(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    start = np.inf if a.dtype.kind in "fc" else np.iinfo(a.dtype).max if a.dtype.kind in "iu" else True
    return _extreme(group_idx, a, np.minimum, start)


def _max(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    start = -np.inf if a.dtype.kind in "fc" else np.iinfo(a.dtype).min if a.dtype.kind in "iu" else False
    return _extreme(group_idx, a, np.maximum, start)


def _all_of(group_idx: npt.NDArray[np.integer], truth: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Whether every value of a group is true; a group without a value is not."""
    ret = np.zeros(count_groups(group_idx), dtype=bool)
    ret[group_idx] = True
    np.logical_and.at(ret, group_idx, truth)
    return ret


def _any_of(group_idx: npt.NDArray[np.integer], truth: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Whether any value of a group is true."""
    ret = np.zeros(count_groups(group_idx), dtype=bool)
    np.logical_or.at(ret, group_idx, truth)
    return ret


_OPERATIONS: dict[str, Callable[[npt.NDArray[np.integer], npt.NDArray[Any]], npt.NDArray[Any]]] = {
    "sum": _sum,
    "prod": _prod,
    "len": _len,
    "min": _min,
    "max": _max,
    # the flags of the values: a cast inside ``at`` leaves its fast loop (32 ms
    # against 5 ms); a nan is true
    "all": lambda group_idx, a: _all_of(group_idx, a != 0),
    "any": lambda group_idx, a: _any_of(group_idx, a != 0),
    "allnan": lambda group_idx, a: _all_of(group_idx, np.isnan(a)),
    "anynan": lambda group_idx, a: _any_of(group_idx, np.isnan(a)),
}


def aggregate(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[Any],
    func: str | Callable[..., Any] = "sum",
) -> npt.NDArray[Any]:
    """numpy's ``ufunc.at`` as a participant of the benchmark."""
    refuse_temporal(a)
    name = name_function(func)
    operation = _OPERATIONS.get(name) if name is not None else None
    if operation is None:
        raise NotImplementedError(f"no ufunc for '{name}'")
    return operation(group_idx, a)
