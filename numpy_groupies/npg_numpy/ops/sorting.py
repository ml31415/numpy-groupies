"""``sort`` returns the values ordered within their group, at the positions of the group;
``topk`` returns the k largest or smallest of every group.
"""

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numpy.steps import gather_groups, narrow_group_idx_for_sort
from numpy_groupies.typing import AResult, AScalar
from numpy_groupies.validation import is_string_dtype


def topk_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
    k: int = 5,
    largest: bool = True,
) -> npt.NDArray[np.generic]:
    """The k largest (or smallest) values of every group: a row per group, k columns in rank order.

    Missing values (nan, NaT) are never selected; a group with fewer than k values fills the rest with the
    fill value. One partition per group.
    """
    out_dtype = np.dtype(dtype) if dtype is not None else a.dtype
    out = np.full((size, k), fill_value, dtype=out_dtype)
    if k == 0 or a.size == 0:
        return out
    good: npt.NDArray[np.bool_] | None = None
    if a.dtype.kind in "fc":
        good = ~np.isnan(a)
    elif a.dtype.kind in "mM":
        good = ~np.isnat(a)
    order = gather_groups(group_idx, a, good)
    starts, counts, values = order.starts, order.counts, order.values
    labels = order.group_idx
    for grp in range(starts.size):
        count = int(counts[grp])
        if count == 0:
            continue
        block = values[starts[grp] : starts[grp] + count]
        if count <= k:
            chosen = np.sort(block)
        elif largest:
            chosen = np.sort(np.partition(block, count - k)[count - k :])
        else:
            chosen = np.sort(np.partition(block, k - 1)[:k])
        if largest:
            chosen = chosen[::-1]
        out[labels[starts[grp]], : min(count, k)] = chosen[:k]
    return out


def sort_op(
    group_idx: npt.NDArray[np.integer],
    a: Any,
    size: int | tuple[int, ...] | None = None,
    fill_value: AScalar | None = None,
    dtype: npt.DTypeLike | None = None,
    reverse: bool = False,
) -> AResult:
    if reverse:
        # descending key: ~ reverses integers and flags exactly (negation does not); floats negate; nan stays last
        key: npt.NDArray[Any]
        if is_string_dtype(a.dtype):
            # a string has no negative: its rank among the strings has one
            key = -np.unique(a, return_inverse=True)[1]
        elif a.dtype.kind in "iub":
            key = cast("npt.NDArray[np.integer]", ~a)
        else:
            key = cast("npt.NDArray[np.floating]", -a)
    else:
        key = a
    sort_group_idx = narrow_group_idx_for_sort(group_idx)
    sortidx = np.lexsort((key, sort_group_idx))
    # scatter through the group-stable argsort: the inverse permutation without argsort of argsort
    gsort = np.argsort(sort_group_idx, kind="stable")
    ret = cast(AResult, np.empty_like(a, dtype=dtype))
    ret[gsort] = a[sortidx]
    return ret


OPS = {
    "sort": sort_op,
    "topk": topk_op,
}
