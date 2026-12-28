"""Labeling of values and group indices.

Two kinds of input: ``to_labels`` (``factorize``) and ``label_periods`` label values, where a missing value gets
the label -1; ``relabel_dense`` and ``combine_labels`` take integer labels, where a negative label is in no group
and stays negative.  Every function answers the labels ``0 .. n-1`` and -1 for "in no group", ready for
``aggregate(..., skip_negative_idx=True)``.  Labeling by byte patterns without a sort is in ``npg_numba.labeling``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order, check_not_masked
from numpy_groupies.labeling import (
    MISSING_VALUES,
    can_be_missing,
    combine_dense_labels,
    find_missing_labeled,
    is_direct_span,
    read_labeled_values,
    resolve_missing_values,
)
from numpy_groupies.npg_numpy.gather import unpack
from numpy_groupies.typing import AFillValue
from numpy_groupies.validation import (
    DATETIMES_NOT_1D,
    DATETIMES_NOT_DATETIME,
    DEFAULT_FILL_VALUE,
    FREQUENCY_UNKNOWN,
    LABEL_OF_MISSING_NOT_UNSIGNED,
    LABEL_VECTORS_LENGTHS,
    LABEL_VECTORS_NONE,
    LABELS_DO_NOT_FIT,
    LABELS_DTYPE_NOT_INTEGER,
    LABELS_NOT_1D,
    LABELS_NOT_INTEGER,
    VALUES_NOT_ORDERED,
    OutOfRangeError,
    check_requested_byte_order,
    is_integer_dtype,
)

__all__ = [
    "Labeling",
    "combine_labels",
    "factorize",
    "label_periods",
    "order_labels",
    "relabel_dense",
    "to_labels",
]


class Labeling(NamedTuple):
    """The labels of the values and the value of each label: ``uniques[labels]`` restores the input where no
    value is missing (a missing value has the label -1, which has no value)."""

    labels: npt.NDArray[np.integer[Any]]
    uniques: npt.NDArray[Any]

    def inverse(
        self, labels: npt.ArrayLike | None = None, fill_value: AFillValue = DEFAULT_FILL_VALUE
    ) -> npt.NDArray[Any]:
        """``uniques``, or the values of the given ``labels``: ``unpack(labels, uniques, fill_value)``.  A negative
        label is in no group and gets ``fill_value``, by default the missing value of the uniques (a nan, a NaT);
        uniques without one (integers, strings) refuse a negative label where no ``fill_value`` is given.

            >>> labeling = to_labels(["b", "", "a"], missing="", return_uniques=True)
            >>> labeling.inverse(labeling.labels, fill_value="?")
            array(['b', '?', 'a'], dtype='<U1')
        """
        if labels is None:
            return self.uniques
        return cast("npt.NDArray[Any]", unpack(cast("npt.NDArray[np.intp]", labels), self.uniques, fill_value))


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


@overload
def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = ...,
    missing: Any = ...,
    dtype: npt.DTypeLike = ...,
    return_uniques: Literal[False] = ...,
) -> npt.NDArray[np.integer[Any]]: ...


@overload
def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = ...,
    missing: Any = ...,
    dtype: npt.DTypeLike = ...,
    return_uniques: Literal[True],
) -> Labeling: ...


def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = False,
    missing: Any = MISSING_VALUES,
    dtype: npt.DTypeLike = np.intp,
    return_uniques: bool = False,
) -> npt.NDArray[np.integer[Any]] | Labeling:
    """Dense integer labels of the values by equality; -1 for a value in no group.

        >>> to_labels(["b", "a", "b"])
        array([0, 1, 0])
        >>> to_labels([1.0, np.nan, 1.0])
        array([ 0, -1,  0])
        >>> to_labels(["b", "", "a"], missing="")
        array([ 0, -1,  1])
        >>> to_labels(["b", "a", "b"], return_uniques=True)
        Labeling(labels=array([0, 1, 0]), uniques=array(['b', 'a'], dtype='<U1'))

    With ``return_uniques`` the ``Labeling`` of the labels and the value of each label (``uniques``), which unpacks
    into the pair ``labels, uniques``.

    Labels count in the order of first appearance (as ``pandas.factorize``), or in sorted order with
    ``sort`` (as ``np.unique``). The values ``missing`` names get the label -1 and are not in ``uniques``, as
    ``aggregate(..., skip_negative_idx=True)`` skips their rows: by default the missing values of numpy and python,
    ``MISSING_VALUES`` - every nan (a complex value with a nan in either part), every NaT, ``None`` and the NA of
    pandas. A scalar or a sequence replaces them (``missing=-1``, ``missing=None``, ``missing=("", np.nan)``,
    ``missing=(*MISSING_VALUES, "")``); a nan in it stands for every nan, a NaT for every NaT, ``None`` for ``None``
    and the NA of pandas, another value for the values equal to it (a date or a duration of python or pandas as the
    one of numpy), and a value that cannot occur in the dtype of the values is none of them. With ``missing=()``
    every value has a label: all nans share one, and so do all NaT.

    An object array is labeled by hash and equality, as a dict tells values apart: the objects have to
    be hashable, and comparable only for ``sort``. What python calls equal shares a label (``1``, ``1.0``,
    ``True``); with ``missing=()`` ``None`` and ``np.nan`` have a label each.

    Values numpy would read as other ones are refused: a masked array and a column of pandas or polars of integers
    with a missing value or of times with a ``NotImplementedError``, a list of mixed kinds (``[1, "1"]``, a duration
    beside a date or a number, integers beyond 2**53 beside a nan) or of a date out of the range of the unit with a
    ``TypeError``. A categorical column is sorted by its values, not its categories.

    The labels are of ``dtype`` (``intp`` by default); a dtype too narrow for the number of values is an
    ``OutOfRangeError`` (an ``OverflowError``), and so is an unsigned one where a value is in no group; one that is
    no integer dtype a ``TypeError``, one of a non-native byte order a ``ValueError``.
    """
    # the dtype asked for before the values, as in aggregate(); the values in native byte order, as those of
    # aggregate()
    labels_dtype = label_dtype(dtype)
    arr = read_labeled_values(values)
    check_label_room(arr.shape[0], labels_dtype)
    # (numpy's variable-width strings among the objects: ``np.unique`` misplaces their missing ones)
    if arr.dtype.kind in "TO":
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
    new_label, uniques = order_labels(
        arr, first_index, labels_dtype, sort=sort, missing=missing, return_uniques=return_uniques
    )
    if new_label is not None:
        labels = new_label[labels]
    labels = labels.astype(labels_dtype, copy=False)
    if uniques is None:
        return labels
    return Labeling(labels=labels, uniques=uniques)


def order_labels(
    values: npt.NDArray[Any],
    first_rows: npt.NDArray[np.integer[Any]],
    labels_dtype: np.dtype[np.integer[Any]],
    *,
    sort: bool,
    missing: Any,
    return_uniques: bool,
) -> tuple[npt.NDArray[np.intp] | None, npt.NDArray[Any] | None]:
    """The new label of every label, None where every label stays; with ``return_uniques`` the value of every new
    label, else None.  The value of a label is the value of its first row (``first_rows``).

    A value ``missing`` names leaves the uniques and its label becomes -1, which an unsigned ``labels_dtype``
    does not hold: an ``OutOfRangeError``.  With ``sort`` the labels count in the sorted order of their values, the
    nan and the NaT last as numpy sorts them; a missing object is out before the sort, as it need not compare.
    The values of the labels are gathered only where the missing are looked for among them, they are sorted or
    they are asked for: labels alone of values without a missing one pay for nothing else.
    """
    missing_values = resolve_missing_values(missing)
    if not (sort or return_uniques or can_be_missing(values.dtype.kind, missing_values)):
        return None, None
    uniques = values[first_rows]
    is_missing = find_missing_labeled(uniques, missing_values)
    # the labels that stay, in the order of their new labels; None where every label stays as it is
    kept: npt.NDArray[np.intp] | None = None
    if is_missing is not None and is_missing.any():
        if labels_dtype.kind == "u":
            raise OutOfRangeError(LABEL_OF_MISSING_NOT_UNSIGNED.format(dtype=labels_dtype))
        kept = np.flatnonzero(~is_missing)
    if sort:
        order = argsort_values(uniques if kept is None else uniques[kept])
        kept = order if kept is None else kept[order]
    if kept is None:
        return None, uniques if return_uniques else None
    new_label = np.full(uniques.shape[0], -1, dtype=np.intp)
    new_label[kept] = np.arange(kept.shape[0], dtype=np.intp)
    return new_label, uniques[kept] if return_uniques else None


def argsort_values(values: npt.NDArray[Any]) -> npt.NDArray[np.intp]:
    """The order that sorts the values as numpy sorts them, the nan and the NaT last.

    Distinct numbers and dates never sort as equal, so every sort gives the one order and numpy's default sort,
    which has vector loops for them, is taken.  Objects and structured values may be distinct and still sort as
    equal (two sets, two records with a nan): they keep the stable sort, in the order they come, and so do strings,
    for which numpy has no vector loop.
    """
    if values.dtype.kind in "OTVU":
        try:
            stable_order: npt.NDArray[np.intp] = np.argsort(values, kind="stable")
        except (TypeError, ValueError, OverflowError) as error:
            # objects that do not compare (a missing one of the strings: a ``ValueError``)
            raise TypeError(VALUES_NOT_ORDERED.format(error=error)) from error
        return stable_order
    if values.dtype.kind in "mM":
        # numpy sorts dates and durations without its vector loops, their ticks with them: the NaT, the smallest
        # tick, wrapped to the largest, comes last
        order: npt.NDArray[np.intp] = np.argsort(values.view(np.int64) - 1)
        return order
    return np.argsort(values)


def _rank_of(order: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
    """The place of every position in the order - the order undone."""
    rank = np.empty(order.shape[0], dtype=np.intp)
    rank[order] = np.arange(order.shape[0], dtype=np.intp)
    return rank


def _label_objects(values: npt.NDArray[Any]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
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


def factorize(
    values: npt.ArrayLike, *, sort: bool = False, missing: Any = MISSING_VALUES, dtype: npt.DTypeLike = np.intp
) -> Labeling:
    """``to_labels(..., return_uniques=True)`` under the name of pandas: always the ``Labeling``, which unpacks
    into ``labels, uniques`` as ``pandas.factorize`` returns them."""
    return to_labels(values, sort=sort, missing=missing, dtype=dtype, return_uniques=True)


@overload
def relabel_dense(labels: npt.ArrayLike, *, return_uniques: Literal[False] = ...) -> npt.NDArray[np.intp]: ...


@overload
def relabel_dense(labels: npt.ArrayLike, *, return_uniques: Literal[True]) -> Labeling: ...


def relabel_dense(labels: npt.ArrayLike, *, return_uniques: bool = False) -> npt.NDArray[np.intp] | Labeling:
    """Dense labels of the integer labels, in their ascending order; a negative label is in no group and stays.

    >>> relabel_dense([3, 1, 3, -1, 2])
    array([ 2,  0,  2, -1,  1])
    >>> relabel_dense([3, 1, 3, -1, 2], return_uniques=True).uniques
    array([1, 2, 3])

    With ``return_uniques`` the ``Labeling`` of the dense labels and ``uniques``, where ``uniques[k]`` is the
    label that became ``k``; a negative label is in no group and not among them.  Labels below twice the number
    of rows (or below 1024) are relabeled through a table of their span, wider ones by a sort.  Labels that are no
    integers are refused with a ``TypeError``: ``to_labels`` labels the values of any dtype.
    """
    relabeled = _relabel_dense_labeling(labels)
    if relabeled.labels is labels:
        # dense labels already, of the dtype of the labels: a result of their own
        relabeled = relabeled._replace(labels=relabeled.labels.copy())
    if return_uniques:
        return relabeled
    # (the labels of a relabeling are intp)
    return cast("npt.NDArray[np.intp]", relabeled.labels)


def _relabel_dense_labeling(labels: npt.ArrayLike) -> Labeling:
    """The ``Labeling`` of ``relabel_dense``, whose labels are the array of the labels itself where they are dense
    already, of the dtype of the labels: ``combine_labels`` only reads them."""
    check_not_masked(labels)
    arr = cast_into_native_order(np.asanyarray(labels))
    if arr.ndim != 1:
        raise ValueError(LABELS_NOT_1D)
    return _relabel_integer_labels(_resolve_integer_labels(arr, "relabel_dense"))


def _relabel_integer_labels(labels: npt.NDArray[np.integer[Any]]) -> Labeling:
    """The dense labels of the integer labels, the negative ones as they are, and the label each dense one was."""
    if labels.dtype.kind == "u" or labels.size == 0 or labels.min() >= 0:
        dense, uniques = _relabel_non_negative(labels)
        return Labeling(labels=dense, uniques=uniques)
    is_kept = labels >= 0
    dense, uniques = _relabel_non_negative(labels[is_kept])
    # (an intp holds every negative label: they are of a signed integer dtype)
    relabeled = labels.astype(np.intp)
    relabeled[is_kept] = dense
    return Labeling(labels=relabeled, uniques=uniques)


def _resolve_integer_labels(arr: npt.NDArray[Any], function: str) -> npt.NDArray[np.integer[Any]]:
    """The labels a function of labels takes: integers; an empty array of any dtype is no label (a list of none is
    of floats), refused otherwise with a ``TypeError`` that points to ``to_labels``."""
    if is_integer_dtype(arr.dtype):
        return cast("npt.NDArray[np.integer[Any]]", arr)
    if arr.size == 0:
        return np.zeros(0, dtype=np.intp)
    raise TypeError(LABELS_NOT_INTEGER.format(function=function, dtype=arr.dtype))


def _relabel_non_negative(
    labels: npt.NDArray[np.integer[Any]],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.integer[Any]]]:
    """The dense labels of labels that are not negative, and the label each of them was."""
    if labels.size == 0:
        return np.zeros(0, dtype=np.intp), labels[:0]
    span = int(labels.max()) + 1
    if not is_direct_span(span, labels.shape[0]):
        uniques, dense = np.unique(labels, return_inverse=True)
        return dense.astype(np.intp, copy=False), uniques
    # a table of the span: the dense label of every label there is a row of
    is_present = np.zeros(span, dtype=bool)
    is_present[labels] = True
    if is_present.all():
        # the labels are dense already: they are their dense labels (the labels themselves where they are intp)
        return labels.astype(np.intp, copy=False), np.arange(span, dtype=labels.dtype)
    dense_of = np.cumsum(is_present, dtype=np.intp) - 1
    return dense_of[labels], np.flatnonzero(is_present).astype(labels.dtype, copy=False)


def combine_labels(label_arrays: Sequence[npt.ArrayLike]) -> npt.NDArray[np.int64]:
    """One label vector for several: every distinct combination gets its own non-negative id, a row with a
    negative label in any of them -1.

        >>> combine_labels([[0, 0, 1, 1], [0, 1, 0, -1]])
        array([ 0,  1,  2, -1])

    The ids are a mixed radix code over the dense labels of each column (``relabel_dense``), the first column the
    most significant. They are not dense: a combination that does not occur leaves its id unused
    (``relabel_dense`` closes the gaps). The columns are integer labels; values of other dtypes are labeled first:
    ``combine_labels([to_labels(a), to_labels(b)])``. Combinations beyond int64 are refused with an
    ``OutOfRangeError``.
    """
    if len(label_arrays) == 0:
        raise ValueError(LABEL_VECTORS_NONE)
    columns: list[npt.NDArray[np.integer[Any]]] = []
    radices: list[int] = []
    for labels in label_arrays:
        dense, uniques = _relabel_dense_labeling(labels)
        if columns and dense.shape[0] != columns[0].shape[0]:
            raise ValueError(LABEL_VECTORS_LENGTHS)
        columns.append(dense)
        radices.append(uniques.shape[0])
    combined, _ = combine_dense_labels(columns, radices)
    # a row with a negative label in any column is in no group: the ids of its other labels are no matter
    is_skipped = [dense < 0 for dense in columns if dense.size and dense.min() < 0]
    if is_skipped:
        combined[np.logical_or.reduce(is_skipped)] = -1
    return combined


@overload
def label_periods(
    values: npt.ArrayLike, freq: str = ..., *, missing: Any = ..., return_uniques: Literal[False] = ...
) -> npt.NDArray[np.intp]: ...


@overload
def label_periods(
    values: npt.ArrayLike, freq: str = ..., *, missing: Any = ..., return_uniques: Literal[True]
) -> Labeling: ...


def label_periods(
    values: npt.ArrayLike, freq: str = "day", *, missing: Any = MISSING_VALUES, return_uniques: bool = False
) -> npt.NDArray[np.intp] | Labeling:
    """Labels of the calendar periods of the datetimes; with ``return_uniques`` the ``Labeling`` of the labels and
    the start of each period.

    ``freq`` is ``"year"``, ``"quarter"``, ``"month"``, ``"week"``, ``"day"`` (alias ``"date"``), ``"hour"``,
    ``"minute"``, ``"second"``, ``"millisecond"``, ``"microsecond"`` or ``"nanosecond"``.

        >>> dates = np.array(["2021-05-03", "2021-05-17", "2021-06-01"], dtype="datetime64[D]")
        >>> label_periods(dates, "month")
        array([0, 0, 1])
        >>> label_periods(dates, "month", return_uniques=True).uniques
        array(['2021-05', '2021-06'], dtype='datetime64[M]')

    Quarters start in January, April, July and October; weeks on the Monday of the ISO week. The datetimes
    ``missing`` names (as ``to_labels`` takes it; by default the NaT) get the label -1 and are not among the
    starts; they are compared with the datetimes before these are cut to their periods. Timezone-aware pandas
    columns arrive as objects and are refused: convert them first (``column.dt.tz_localize(None)``).
    """
    check_not_masked(values)
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError(DATETIMES_NOT_1D)
    if arr.dtype.kind != "M":
        raise ValueError(DATETIMES_NOT_DATETIME.format(dtype=arr.dtype))
    periods = _period_start(arr, freq)
    is_missing = find_missing_labeled(arr, resolve_missing_values(missing))
    labels: npt.NDArray[np.intp]
    if is_missing is None or not is_missing.any():
        uniques, kept_labels = np.unique(periods, return_inverse=True)
        labels = kept_labels.astype(np.intp, copy=False)
    else:
        uniques, kept_labels = np.unique(periods[~is_missing], return_inverse=True)
        labels = np.full(arr.shape[0], -1, dtype=np.intp)
        labels[~is_missing] = kept_labels
    if return_uniques:
        return Labeling(labels=labels, uniques=uniques)
    return labels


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
