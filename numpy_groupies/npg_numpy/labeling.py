"""Labelling of values and group indices.

``to_labels`` / ``factorize`` label values by equality; ``relabel_dense``, ``relabel_masked``,
``label_contiguous`` and ``combine_labels`` work on group indices; ``label_periods`` groups datetimes
into calendar periods. Labelling by byte patterns without a sort is in ``npg_numba.labeling``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.validation import (
    COMBINED_LABELS_TOO_MANY,
    DATETIMES_NOT_1D,
    DATETIMES_NOT_DATETIME,
    FREQUENCY_UNKNOWN,
    LABEL_VECTORS_LENGTHS,
    LABEL_VECTORS_NONE,
    LABEL_VECTORS_NOT_1D,
    LABELS_DO_NOT_FIT,
    LABELS_DTYPE_NOT_INTEGER,
    MASK_WITHOUT_GROUP_0,
    STRATA_NOT_1D,
    VALUES_NOT_1D,
    OutOfRangeError,
    check_requested_byte_order,
)

__all__ = [
    "Factorization",
    "combine_labels",
    "factorize",
    "label_contiguous",
    "label_contiguous_1d",
    "label_periods",
    "relabel_dense",
    "relabel_groups_masked",
    "relabel_groups_unique",
    "relabel_masked",
    "sort_labels",
    "to_labels",
]


class Factorization(NamedTuple):
    """The labels of the values and the value of each label: ``uniques[labels]`` restores the input."""

    labels: npt.NDArray[np.integer[Any]]
    uniques: npt.NDArray[Any]

    def inverse(self, labels: npt.ArrayLike | None = None) -> npt.NDArray[Any]:
        """``uniques``, or the values of the given ``labels``."""
        if labels is None:
            return self.uniques
        values = self.uniques[np.asarray(labels)]
        return cast("npt.NDArray[Any]", values)


def label_dtype(dtype: npt.DTypeLike) -> np.dtype[np.integer[Any]]:
    """The dtype of the labels asked for: an integer one, signed or not, of the native byte order, in which the
    labels are computed (as a ``dtype=`` of ``aggregate``)."""
    check_requested_byte_order(dtype)
    resolved = np.dtype(dtype)
    if resolved.kind not in "iu":
        raise TypeError(LABELS_DTYPE_NOT_INTEGER.format(dtype=resolved))
    return cast("np.dtype[np.integer[Any]]", resolved)


def check_label_room(rows: int, dtype: np.dtype[np.integer[Any]]) -> None:
    """Refuse a dtype of the labels too narrow for the rows: every row may be
    a value of its own, and the labels count up to the rows less one."""
    if rows - 1 > np.iinfo(dtype).max:
        raise OutOfRangeError(LABELS_DO_NOT_FIT.format(rows=rows, dtype=dtype))


def to_labels(values: npt.ArrayLike, *, sort: bool = False, dtype: npt.DTypeLike = np.intp) -> Factorization:
    """Dense integer labels of the values by equality, and the value of each label.

        >>> to_labels(["b", "a", "b"]).labels
        array([0, 1, 0])
        >>> to_labels(["b", "a", "b"]).uniques
        array(['b', 'a'], dtype='<U1')

    Labels count in the order of first appearance (as ``pandas.factorize``), or in sorted order with
    ``sort`` (as ``np.unique``). A nan is a value with a label of its own; all nans share it (a complex value
    with a nan in either part is one), and so do all NaT.

    An object array is labelled by hash and equality, as a dict tells values apart: the objects have to
    be hashable, and comparable only for ``sort``. What python calls equal shares a label (``1``, ``1.0``,
    ``True``); ``None`` and ``np.nan`` have a label each.

    The labels are of ``dtype`` (``intp`` by default); a dtype too narrow for the number of values is an
    ``OutOfRangeError`` (an ``OverflowError``), one that is no integer dtype a ``TypeError``, one of a non-native
    byte order a ``ValueError``.
    """
    # the dtype asked for before the values, as in aggregate(); the values in native byte order, as those of
    # aggregate()
    labels_dtype = label_dtype(dtype)
    arr = cast_into_native_order(np.asanyarray(values))
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    check_label_room(arr.shape[0], labels_dtype)
    if arr.dtype.kind == "O":
        labels, first_index = _label_objects(arr)
    else:
        # the strings are told apart by their bytes, which numpy sorts faster
        # than it compares strings - the order of the keys is not asked for
        keys = _pattern_sort_keys(arr) if arr.dtype.kind in "SU" else arr
        if arr.dtype.kind == "c":
            # the nans of a complex column are one value, but they sort by
            # their parts: made the same, the sort keeps them in their rows
            # and the first of them is the one that appeared first
            keys = arr.copy()
            keys[np.isnan(keys)] = np.nan
        _, first_index, codes = np.unique(keys, return_index=True, return_inverse=True)
        # the order the values appear first, the labels counted in it
        order = np.argsort(first_index)
        first_index = first_index[order]
        labels = _rank_of(order)[codes]
    # the value of every label is the value it appeared with first
    uniques = arr[first_index]
    if sort:
        labels, uniques = sort_labels(labels, uniques)
    return Factorization(labels=labels.astype(labels_dtype, copy=False), uniques=uniques)


def sort_labels(
    labels: npt.NDArray[np.integer], uniques: npt.NDArray[Any]
) -> tuple[npt.NDArray[np.intp], npt.NDArray[Any]]:
    """The labels counted in the sorted order of their values, and the values sorted.

    The missing values sort as numpy sorts them: the nan and the NaT last.
    """
    order = np.argsort(uniques, kind="stable")
    return _rank_of(order)[labels], uniques[order]


def _rank_of(order: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
    """The place of every position in the order - the order undone."""
    rank = np.empty(order.shape[0], dtype=np.intp)
    rank[order] = np.arange(order.shape[0], dtype=np.intp)
    return rank


def _label_objects(values: npt.NDArray[np.object_]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Labels of an object array and the first row of each, by one dict pass (numpy can only sort objects)."""
    rows = values.shape[0]
    first_rows: dict[Any, int] = {}
    # setdefault answers the row a value was seen in first; the map and the
    # method are both implemented in C, so no python code runs per value
    seen_in = np.fromiter(map(first_rows.setdefault, values.tolist(), range(rows)), dtype=np.intp, count=rows)
    first_index = np.fromiter(first_rows.values(), dtype=np.intp, count=len(first_rows))
    # the rows of the first appearances ascend, so their rank is their label
    label_of_row = np.empty(rows, dtype=np.intp)
    label_of_row[first_index] = np.arange(first_index.shape[0], dtype=np.intp)
    return label_of_row[seen_in], first_index


def _pattern_sort_keys(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The strings as their stored bytes, in a shape numpy sorts fast: widths 4 and 8 as one integer,
    others as a void. Equal strings are equal bytes (padded with nulls to one width).
    """
    contiguous = np.ascontiguousarray(values)
    width = contiguous.dtype.itemsize
    rows = contiguous.shape[0]
    raw = contiguous.view(np.uint8).reshape(rows, width)
    if width == 8:
        return raw.view(np.uint64).reshape(rows)
    if width == 4:
        return raw.view(np.uint32).reshape(rows)
    return raw.reshape(-1).view(np.void(width))


def factorize(values: npt.ArrayLike, *, sort: bool = False, dtype: npt.DTypeLike = np.intp) -> Factorization:
    """``to_labels`` under the name of pandas."""
    return to_labels(values, sort=sort, dtype=dtype)


def relabel_dense(strata: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Dense labels of the strata, in the ascending order of their values.

    >>> relabel_dense([3, 1, 3, 2])
    array([2, 0, 2, 1])
    """
    arr = np.asanyarray(strata)
    if arr.ndim != 1:
        raise ValueError(STRATA_NOT_1D)
    return np.unique(arr, return_inverse=True)[1].astype(np.intp, copy=False)


def relabel_masked(group_idx: npt.ArrayLike, keep_group: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The group labels without the ones the mask drops, the gaps filled and the order kept.

    The group 0 is always kept. Example: dropping group 2 of ``[0 3 3 0 2 5]`` relabels 3 and 5 to 2 and 4.
    """
    idx = np.asanyarray(group_idx)
    keep = np.asanyarray(keep_group).astype(bool, copy=False)
    if keep.size == 0:
        raise ValueError(MASK_WITHOUT_GROUP_0)
    if not keep[0]:  # the group 0 is always kept
        keep = keep.copy()
        keep[0] = True

    relabel = np.zeros(keep.size, dtype=idx.dtype)
    relabel[keep] = np.arange(np.count_nonzero(keep))
    return cast("npt.NDArray[np.intp]", relabel[idx])


def label_contiguous(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Labels of the contiguous blocks of equal (or truthy) values, numbered in order; falsy values get 0.

    Example: ``[F T T F F T]`` gives ``[0 1 1 0 0 2]``.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    if arr.size == 0:
        return np.zeros(0, dtype=np.intp)

    is_start = np.empty(arr.shape[0], dtype=bool)
    is_start[0] = bool(arr[0])

    if arr.dtype.kind == "b":
        # the kind test has established a boolean array, the signature says generic
        mask = cast("npt.NDArray[np.bool_]", arr)
        is_start[1:] = ~mask[:-1] & mask[1:]
    else:
        truthy = arr.astype(bool)
        is_start[1:] = arr[:-1] != arr[1:]
        is_start[~truthy] = False

    labels = np.cumsum(is_start)
    labels[~arr.astype(bool)] = 0
    return cast("npt.NDArray[np.intp]", labels)


def relabel_groups_unique(group_idx: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """The group labels with the gaps filled, the order kept and the group 0 kept even if it is empty
    (``relabel_dense`` counts from zero).
    """
    idx = np.asanyarray(group_idx)
    keep_group = np.zeros(np.max(idx) + 1, dtype=bool)
    keep_group[0] = True
    keep_group[idx] = True
    return relabel_masked(idx, keep_group)


# aliases of the two functions above
label_contiguous_1d = label_contiguous
relabel_groups_masked = relabel_masked


def combine_labels(label_arrays: Sequence[npt.ArrayLike]) -> npt.NDArray[np.int64]:
    """One label vector for several: every distinct combination gets its own non-negative id.

        >>> combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
        array([0, 1, 2, 3])

    The ids are a mixed radix code over the sorted values of each column, the first column the most
    significant. They are not dense: a combination that does not occur leaves its id unused
    (``relabel_dense`` closes the gaps).
    """
    if len(label_arrays) == 0:
        raise ValueError(LABEL_VECTORS_NONE)
    columns: list[tuple[npt.NDArray[np.int64], int]] = []
    length: int | None = None
    for labels in label_arrays:
        arr = np.asanyarray(labels)
        if arr.ndim != 1:
            raise ValueError(LABEL_VECTORS_NOT_1D)
        if length is None:
            length = arr.shape[0]
        elif arr.shape[0] != length:
            raise ValueError(LABEL_VECTORS_LENGTHS)
        columns.append(_dense_codes(arr))
    combined = np.zeros(length if length is not None else 0, dtype=np.int64)
    stride = 1
    # the last column is the least significant, so the ids are ordered by the
    # columns as they are given
    for codes, radix in reversed(columns):
        if radix > 1 and stride > np.iinfo(np.int64).max // radix:
            raise OutOfRangeError(COMBINED_LABELS_TOO_MANY)
        combined += codes * stride
        stride *= radix
    return combined


def label_periods(values: npt.ArrayLike, freq: str = "day") -> Factorization:
    """Labels of the calendar periods of the datetimes, and the start of each period.

    ``freq`` is ``"year"``, ``"quarter"``, ``"month"``, ``"week"``, ``"day"`` (alias ``"date"``), ``"hour"``,
    ``"minute"``, ``"second"``, ``"millisecond"``, ``"microsecond"`` or ``"nanosecond"``.

        >>> dates = np.array(["2021-05-03", "2021-05-17", "2021-06-01"], dtype="datetime64[D]")
        >>> label_periods(dates, "month").uniques
        array(['2021-05', '2021-06'], dtype='datetime64[M]')

    Quarters start in January, April, July and October; weeks on the Monday of the ISO week. NaT gets the
    last label. Timezone-aware pandas columns arrive as objects and are refused: convert them first
    (``column.dt.tz_localize(None)``).
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError(DATETIMES_NOT_1D)
    if arr.dtype.kind != "M":
        raise ValueError(DATETIMES_NOT_DATETIME.format(dtype=arr.dtype))
    periods = _period_start(arr, freq)
    uniques, labels = np.unique(periods, return_inverse=True)
    return Factorization(labels=labels.astype(np.intp, copy=False), uniques=uniques)


def _dense_codes(values: npt.NDArray[np.generic]) -> tuple[npt.NDArray[np.int64], int]:
    """The dense codes of the values in sorted order, counted from zero, and the number of distinct values."""
    uniques, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.int64, copy=False), uniques.shape[0]


# the periods a datetime can be grouped into, and the unit they are floored to
_PERIOD_UNITS = {
    "year": "Y",
    "month": "M",
    "day": "D",
    "hour": "h",
    "minute": "m",
    "second": "s",
    "millisecond": "ms",
    "microsecond": "us",
    "nanosecond": "ns",
}

# the names the callers use for the periods above
_PERIOD_ALIASES = {
    "date": "day",
}


def _period_start(values: npt.NDArray[np.generic], freq: str) -> npt.NDArray[np.generic]:
    """The start of the period of every datetime."""
    name = _PERIOD_ALIASES.get(freq, freq)
    if name == "quarter":
        return _quarter_start(values)
    if name == "week":
        return _week_start(values)
    unit = _PERIOD_UNITS.get(name)
    if unit is None:
        known = sorted({*_PERIOD_UNITS, "quarter", "week"})
        raise ValueError(FREQUENCY_UNKNOWN.format(freq=freq, known=", ".join(known)))
    return values.astype(f"datetime64[{unit}]")


def _quarter_start(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The first month of the quarter of every datetime."""
    months = values.astype("datetime64[M]").astype(np.int64)
    # the months since the epoch, the month of the year counted from january
    month_of_year = months % 12
    # the first month of the quarter, counted from january
    quarter_start = (month_of_year // 3) * 3
    return _keep_nat((months - month_of_year + quarter_start).astype("datetime64[M]"), values)


def _week_start(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The monday of the ISO week of every datetime."""
    days = values.astype("datetime64[D]").astype(np.int64)
    # the days since the epoch, the epoch itself a thursday
    weekday = (days + 3) % 7
    # the monday of the week, the days since the epoch
    monday = days - weekday
    return _keep_nat(monday.astype("datetime64[D]"), values)


def _keep_nat(starts: npt.NDArray[np.generic], values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The starts of the periods, NaT where the datetime is NaT (the tick arithmetic does not know it)."""
    starts[np.isnat(values)] = np.array("NaT", dtype=starts.dtype)
    return starts
