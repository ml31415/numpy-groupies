"""The labelling of values: the way to the integer group labels the aggregations take.

The aggregations of the package group by non-negative integer labels: the group
of a value is the label at its position.  Real data rarely carries such labels -
it carries strings, floats, dates - so it has to be labelled first.  This module
holds that labelling:

- :func:`to_labels` labels the values by their equality, densely and in the
  order of their first appearance, and answers the values of the labels as well.
- :func:`relabel_dense` relabels an already labelled vector densely, by the
  ascending order of the labels.
- :func:`relabel_masked` drops the groups a mask keeps out and fills the gaps
  the dropping leaves.
- :func:`label_contiguous` labels the contiguous blocks of equal (or
  truthy) values.
- :func:`combine_labels` combines several label vectors into one, every
  distinct combination getting its own id.
- :func:`label_periods` groups the datetimes into the periods of a calendar -
  the year, the quarter, the month, the week, the day and the smaller ones.

The labelling by the *patterns* - the bytes of a string, the bits of a float -
without a sorting pass is the business of the numba backend
(:mod:`numpy_groupies.npg_numba.labeling`); it is the labelling to reach for
where the values are many and the distinct ones few.

``label_contiguous_1d``, ``relabel_groups_masked`` and ``relabel_groups_unique``
are the names the functions of the group indices had before; they are kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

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
    """The labels of the values and the values of the labels.

    ``labels`` holds the label of every value, ``uniques`` the value of every
    label - so ``uniques[labels]`` gives the original values back.  The names
    are the ones of pandas (``codes`` there, ``uniques`` as well); numpy calls
    the labels the *inverse indices*, the indices of the unique array that
    reconstruct the input.
    """

    labels: npt.NDArray[np.integer[Any]]
    uniques: npt.NDArray[Any]

    def inverse(self, labels: npt.ArrayLike | None = None) -> npt.NDArray[Any]:
        """The values of the labels - the labelling undone.

        Without an argument the values of all the labels, with the labels the
        values of those.  The direction is the one of the labelling: from the
        labels back to the values, where numpy's inverse indices run the other
        way, from the values to the labels.
        """
        if labels is None:
            return self.uniques
        values = self.uniques[np.asarray(labels)]
        return cast("npt.NDArray[Any]", values)


def label_dtype(dtype: npt.DTypeLike) -> np.dtype[np.integer[Any]]:
    """The dtype of the labels asked for: an integer one, signed or not."""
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
    """Label the values densely, by their equality.

    The labels are the group labels the aggregations of the package take: they
    are non-negative integers, every distinct value has one of its own, and the
    values of the labels are the values themselves.

        >>> to_labels(["b", "a", "b"]).labels
        array([0, 1, 0])
        >>> to_labels(["b", "a", "b"]).uniques
        array(['b', 'a'], dtype='<U1')

    The labels count in the order the values appear first - the order
    ``pandas.factorize`` and the codes of a polars categorical use - unless
    ``sort`` asks for the sorted order of the values, which is the order of
    ``np.unique``.  The values of the labels follow the labels: they are in the
    order of the first appearance as well, and sorted for ``sort``.

    The missing values are no exception: a nan is a value like any other and
    gets a label of its own (numpy collapses the nans of a float array into one
    value, so they share that label; a complex value with a nan in either part
    is such a nan, and a NaT is one value as well).  There is no sentinel for
    them, as there is none in the aggregations of the package.

    The values of an object array - the strings of a pandas column, most of
    all - are labelled by their hash and their equality, as a dict tells them
    apart: they need not be comparable, but they have to be hashable.  What
    python calls equal shares a label (``1``, ``1.0`` and ``True``), and a
    missing value is told by its identity - ``None`` and the one ``np.nan`` of
    numpy have a label each.  Only ``sort`` asks the objects to be comparable.

    The labels are of the ``dtype`` asked for - ``intp``, the dtype of the
    indices of numpy, unless another integer one is asked for: a narrower one
    saves the memory where it is wide enough to label every value differently,
    ``int32`` up to 2**31 values.  A dtype too narrow for the number of the
    values is refused with an ``OutOfRangeError`` (an ``OverflowError``), one that is no integer one
    with a ``TypeError``.  An unsigned one is taken as well; mind that numpy
    turns a ``uint64`` and an ``int64`` into floats in arithmetic, and that a
    difference of unsigned labels wraps around.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    labels_dtype = label_dtype(dtype)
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
    """The labels of the objects and the row every label appeared in first.

    One pass over the objects with a dict, which hashes them as python does:
    numpy can only sort objects - one python comparison after the other, and
    none at all for values that do not compare, a ``None`` among strings.
    Measured over 400 000 strings the pass takes a tenth of the sort (22 ms
    against 375 ms for fifty distinct ones) and as long as ``pandas.factorize``.
    """
    rows = values.shape[0]
    first_rows: dict[Any, int] = {}
    # setdefault answers the row a value was seen in first; the map and the
    # method are both compiled, so no python code runs per value
    seen_in = np.fromiter(map(first_rows.setdefault, values.tolist(), range(rows)), dtype=np.intp, count=rows)
    first_index = np.fromiter(first_rows.values(), dtype=np.intp, count=len(first_rows))
    # the rows of the first appearances ascend, so their rank is their label
    label_of_row = np.empty(rows, dtype=np.intp)
    label_of_row[first_index] = np.arange(first_index.shape[0], dtype=np.intp)
    return label_of_row[seen_in], first_index


def _pattern_sort_keys(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The strings as the bytes they are stored in, in a shape that sorts fast.

    Four and eight bytes become one integer, which numpy sorts faster than it
    compares strings; every other width becomes a void, which numpy sorts by
    its bytes.  Equal strings are equal bytes: a fixed width array pads every
    string with nulls to the same width.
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
    """The labels of the values - :func:`to_labels` under the name of pandas.

    ``pandas.factorize`` labels the values the same way, the labels counting in
    the order of the first appearance; the name is kept for the pandas users,
    the function of the package is :func:`to_labels`.
    """
    return to_labels(values, sort=sort, dtype=dtype)


def relabel_dense(strata: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Relabel the strata densely, by the ascending order of their values.

        >>> relabel_dense([3, 1, 3, 2])
        array([2, 0, 2, 1])

    The labels of the answer are the positions of the strata in the sorted array
    of the distinct ones, so the labelling is dense and ordered - the order the
    aggregations of the package expect of a group index.

    The group indices are relabelled the same way; the labelling of the values
    themselves is :func:`to_labels`.
    """
    arr = np.asanyarray(strata)
    if arr.ndim != 1:
        raise ValueError(STRATA_NOT_1D)
    return np.unique(arr, return_inverse=True)[1].astype(np.intp, copy=False)


def relabel_masked(group_idx: npt.ArrayLike, keep_group: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Relabel the groups so that the groups a mask keeps out are removed and the
    gaps are filled, keeping the order of the group indices.

    E.g. removing the group 2 of ``[0 3 3 0 2 5]`` relabels 3 and 5 to 2 and 4.

    The group 0 stays whatever the mask says - it is the group of the values
    that are in no group at all, and it keeps its place in the numbering.
    """
    idx = np.asanyarray(group_idx)
    keep = np.asanyarray(keep_group).astype(bool, copy=False)
    if keep.size == 0:
        raise ValueError(MASK_WITHOUT_GROUP_0)
    if not keep[0]:  # ensuring keep[0] is True makes life easier
        # the copy belongs here, to the one write of its own, and not to a flag
        # that has to read the element it is about to change
        keep = keep.copy()
        keep[0] = True

    relabel = np.zeros(keep.size, dtype=idx.dtype)
    relabel[keep] = np.arange(np.count_nonzero(keep))
    return cast("npt.NDArray[np.intp]", relabel[idx])


def label_contiguous(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Label the contiguous blocks of equal (or truthy) values.

    E.g. ``[F T T F F T]`` -> ``[0 1 1 0 0 2]``.

    The values of a block of truthy values share a label, the falsy ones get the
    label 0 - the blocks of the equal values are numbered in the order they
    appear.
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
    """Relabel the groups to fill the gaps, keeping the order and the group 0.

    E.g. the groups ``1, 2, 3, 5`` -> the group 5 becomes ``4``.

    The name and the answer the package had before :func:`relabel_dense`: the
    group 0 keeps its label whether a value is in it or not, where
    :func:`relabel_dense` numbers the groups that are there from zero.
    """
    idx = np.asanyarray(group_idx)
    keep_group = np.zeros(np.max(idx) + 1, dtype=bool)
    keep_group[0] = True
    keep_group[idx] = True
    return relabel_masked(idx, keep_group)


# the names the functions had before - kept, so that the code written against
# them goes on running
label_contiguous_1d = label_contiguous
relabel_groups_masked = relabel_masked


def combine_labels(label_arrays: Sequence[npt.ArrayLike]) -> npt.NDArray[np.int64]:
    """Combine several label vectors into a single one.

    Every distinct combination of the input labels gets its own non-negative id,
    laid out as mixed radix code over the per-column factorizations.  The ids are
    only ever used for equality and grouping, so they need neither the
    lexicographic order nor the density of a second pass over the tuples.

        >>> combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
        array([0, 1, 2, 3])

    The columns are factorized by their sorted values, so the ids of the
    combinations are ordered by the columns - the first one the most
    significant, as the rows of a multi index are.

    The ids are not dense: a combination that does not occur leaves its id
    unused, and an aggregation over the ids answers a group for it.
    :func:`relabel_dense` closes the gaps where they are in the way.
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
    """Group the datetimes into the periods of a calendar.

    The period is the one the frequency names - ``"year"``, ``"quarter"``,
    ``"month"``, ``"week"``, ``"day"``, ``"hour"``, ``"minute"``, ``"second"``,
    ``"millisecond"``, ``"microsecond"`` or ``"nanosecond"`` (``"date"`` is an
    alias of ``"day"``).  The labels are the group labels of the aggregations of
    the package, the values of the labels are the starts of the periods.

        >>> dates = np.array(["2021-05-03", "2021-05-17", "2021-06-01"], dtype="datetime64[D]")
        >>> label_periods(dates, "month").uniques
        array(['2021-05', '2021-06'], dtype='datetime64[M]')

    The quarter starts in january, april, july and october, the week on the
    monday of the ISO week - the labels of a week are therefore the mondays,
    and a year holds 53 of them at most.

    A NaT is in no period: it keeps a label of its own, the last one.

    The datetimes must be of a datetime dtype, and numpy knows no time zone:
    a timezone aware column of pandas arrives as objects and is refused -
    convert it first, ``column.dt.tz_localize(None)`` keeps the local times.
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
    """The dense codes of the values by their sorted order, and the number of the distinct ones.

    The codes count from zero, so the mixed radix code of the combinations
    counts from zero as well.
    """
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
    """The starts of the periods, a NaT where the datetime is one.

    The arithmetic on the ticks does not know the NaT - it is the smallest
    tick, and the start of its period would be a date like any other.
    """
    starts[np.isnat(values)] = np.array("NaT", dtype=starts.dtype)
    return starts
