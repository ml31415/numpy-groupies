"""``sort`` orders the values of every group in place of their group, ``topk``
selects the k largest or smallest of them.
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
    """The k largest (or the k smallest) values of every group, one row per
    group and k columns in the order of their rank - the largest first if
    ``largest`` is true, the smallest first otherwise; a group with fewer
    than k values fills the empty places with the fill value.

    The missing values - the nans of the inexact dtypes, the NaT of the
    temporal ones - are in no selection, and a group of nothing but them
    answers the fill value in every column.  One numpy partition per group
    leaves the k wanted ones at the end of the block.
    """
    out_dtype = np.dtype(dtype) if dtype is not None else a.dtype
    out = np.full((size, k), fill_value, dtype=out_dtype)
    if k == 0 or a.size == 0:
        return out
    # the missing values are left out before the groups are gathered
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
            # the k wanted ones sit behind the k-th, in no order of their own
            chosen = np.sort(np.partition(block, count - k)[count - k :])
        else:
            # the k smallest sit in front of the k-th, which lands sorted
            chosen = np.sort(np.partition(block, k - 1)[:k])
        if largest:
            chosen = chosen[::-1]
        # a group with no value has no block and keeps the fill value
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
        # the descending key: bitwise inversion reverses the order of the
        # integral and boolean dtypes exactly, where negation does not (the
        # smallest value of a signed dtype survives negation as itself, a zero
        # of an unsigned one stays the smallest key) - the inexact dtypes
        # negate cleanly, a nan stays last either way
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
    # unsort back into the original order, keeping the groupwise value sort:
    # scattering through the group-stable argsort is exactly the inverse
    # permutation, avoiding the classic argsort-of-argsort
    gsort = np.argsort(sort_group_idx, kind="stable")
    # (the dtype of the values, or the one widened to hold the fill of a
    # skipped row)
    ret = cast(AResult, np.empty_like(a, dtype=dtype))
    ret[gsort] = a[sortidx]
    return ret


# the operations of the module by the name of their function: the table the
# backend is put together from
OPS = {
    "sort": sort_op,
    "topk": topk_op,
}
