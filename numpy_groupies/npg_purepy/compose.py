"""The composition of the pure python implementation: the groups of the values
and the answer of the operation of every group."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Sequence
from typing import Any, cast

from numpy_groupies.npg_purepy.ops import (
    _ONE_PER_ITEM,
    _TAKES_INDEX_FIRST,
    _sort,
    _topk,
)


def apply_to_groups(
    pos: Sequence[int],
    idx: Sequence[Any],
    vals: Sequence[Any],
    op: Any,
    n_groups: int,
    fill_value: Any,
    kwargs: dict[str, Any],
    k: int,
    largest: bool,
    n_rows: int | None = None,
    rows: Sequence[Any] = (),
) -> list[Any]:
    """The answer of every group, the operation of the group applied to it.

    ``pos`` are the positions of the rows in the input, which holds ``n_rows``
    of them - more than the rows given, where the rows of a skipped negative
    label were left out: an answer per row takes the fill value for them, the
    sort, which takes no fill, their values in ``rows``, the values of every
    row of the input.
    """
    n_rows = len(pos) if n_rows is None else n_rows
    if op is _sort:
        return _sort_within_groups(pos, idx, vals, rows, kwargs, n_rows)
    if op in _ONE_PER_ITEM:
        return _accumulate_within_groups(op, pos, idx, vals, fill_value, kwargs, n_rows)
    if op is _topk:
        return _take_topk_of_groups(idx, vals, n_groups, fill_value, k, largest)
    if op in _TAKES_INDEX_FIRST:
        return _locate_extreme_of_groups(op, pos, idx, vals, n_groups, fill_value, kwargs)
    return _reduce_groups(op, idx, vals, n_groups, fill_value, kwargs)


def _sort_within_groups(
    pos: Sequence[int],
    idx: Sequence[Any],
    vals: Sequence[Any],
    rows: Sequence[Any],
    kwargs: dict[str, Any],
    n_rows: int,
) -> list[Any]:
    """The values of every group sorted among the positions the group occupies; a skipped row keeps its own
    value, of ``rows``, the values of every row (the sort takes no fill)."""
    ordered = cast("list[Any]", _sort(idx, vals, reverse=kwargs.get("reverse", False)))
    if n_rows == len(pos):
        return ordered
    sort_ret = list(rows)
    for p, value in zip(pos, ordered):
        sort_ret[p] = value
    return sort_ret


def _accumulate_within_groups(
    op: Any,
    pos: Sequence[int],
    idx: Sequence[Any],
    vals: Sequence[Any],
    fill_value: Any,
    kwargs: dict[str, Any],
    n_rows: int,
) -> list[Any]:
    """The running values of every group, one per input item, in the order of the input - the places of a group
    hold its running values."""
    ret = [fill_value] * n_rows
    running_data = sorted(zip(pos, idx, vals), key=operator.itemgetter(1))
    for _ix, entries_of_group in itertools.groupby(running_data, key=operator.itemgetter(1)):
        group_entries: list[tuple[Any, Any, Any]] = list(entries_of_group)  # the groupby iterator is spent
        running = op([val for _, _, val in group_entries], fill_value=fill_value, **kwargs)
        for (p, _ix2, _val), value in zip(group_entries, running):
            ret[p] = value
    return ret


def _take_topk_of_groups(
    idx: Sequence[Any], vals: Sequence[Any], n_groups: int, fill_value: Any, k: int, largest: bool
) -> list[Any]:
    """The ``k`` largest (or smallest) values of every group, a list per group - there are no arrays here."""
    topk_ret: list[Any] = [[fill_value] * k for _ in range(n_groups)]
    topk_data = sorted(zip(idx, vals), key=operator.itemgetter(0))
    for ix, group in itertools.groupby(topk_data, key=operator.itemgetter(0)):
        topk_ret[ix] = _topk([val for _, val in group], k, largest, fill_value)
    return topk_ret


def _locate_extreme_of_groups(
    op: Any,
    pos: Sequence[int],
    idx: Sequence[Any],
    vals: Sequence[Any],
    n_groups: int,
    fill_value: Any,
    kwargs: dict[str, Any],
) -> list[Any]:
    """The position of the extreme of every group (``argmax``, ``argmin``): the operation takes the values of a
    group with their positions."""
    ret = [fill_value] * n_groups
    # a group holding a nan has no extreme to point at, and so no position
    poisoned = {ix for ix, val in zip(idx, vals) if val != val}
    data_with_pos = sorted(zip(pos, idx, vals), key=operator.itemgetter(1))
    for ix, entries in itertools.groupby(data_with_pos, key=operator.itemgetter(1)):
        if ix in poisoned:
            continue  # stays at the fill value
        ret[ix] = op([(p, val) for p, _, val in entries], **kwargs)
    return ret


def _reduce_groups(
    op: Any, idx: Sequence[Any], vals: Sequence[Any], n_groups: int, fill_value: Any, kwargs: dict[str, Any]
) -> list[Any]:
    """The operation applied to the values of every group; a group without a result stays at the fill value."""
    ret = [fill_value] * n_groups
    data = sorted(zip(idx, vals), key=operator.itemgetter(0))
    for ix, values_of_group in itertools.groupby(data, key=operator.itemgetter(0)):
        value = op([val for _, val in values_of_group], **kwargs)
        if value is not None:  # no answer: the group stays at the fill value
            ret[ix] = value
    return ret
