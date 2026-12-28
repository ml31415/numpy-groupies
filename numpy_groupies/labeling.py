"""What the labeling of the implementations and the groupby over named columns share: the reading of the values (the
keys of a groupby are values of ``to_labels``), the values that are in no group, the span of labels few enough to be
taken as they are, and the ids of the combinations of several columns of labels.

The values in no group are the ones the caller names (``missing=``), by default ``MISSING_VALUES``: the missing
values numpy and python have.  ``None`` stands for ``None`` and the NA of pandas, a nan for every nan (a complex
value with a nan in either part, a nan among objects), the NaT for every NaT of dates and of durations (and an
object not equal to itself that is no number, the NaT of pandas); any other value for the values equal to it, as
``to_labels`` tells values apart.  A date or a duration of python or pandas is the one of numpy, the NaT of pandas
a NaT, the NA of pandas what ``None`` is.  A value that cannot occur in the dtype of a column is no value of it.
"""

from __future__ import annotations

import datetime
import numbers
import sys
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.validation import (
    COMBINED_LABELS_TOO_MANY,
    VALUES_CONVERTED,
    VALUES_MASKED,
    VALUES_NOT_1D,
    VALUES_OF_COLUMN_CONVERTED,
    OutOfRangeError,
)

__all__ = [
    "MISSING_VALUES",
    "MissingValues",
    "can_be_missing",
    "combine_dense_labels",
    "find_missing_labeled",
    "find_missing_objects",
    "is_direct_span",
    "is_missing_object",
    "read_labeled_values",
    "resolve_missing_values",
]

# the values in no group unless the caller names others: the missing values numpy and python have
MISSING_VALUES = (None, np.nan, np.datetime64("NaT", "ns"))

# labels below this many are taken as they are however few the rows are
_MIN_DIRECT_SPAN = 1024


def is_direct_span(n_labels: int, n_rows: int) -> bool:
    """Whether labels below ``n_labels`` are few enough to be taken as they are, as the index of a table of
    ``n_labels`` entries: fewer than twice the rows, or than ``_MIN_DIRECT_SPAN``."""
    return n_labels < max(2 * n_rows, _MIN_DIRECT_SPAN)


def combine_dense_labels(
    columns: Sequence[npt.NDArray[np.integer[Any]]], radices: Sequence[int]
) -> tuple[npt.NDArray[np.int64], int]:
    """The ids of the combinations of the labels of the columns, and their number: a mixed radix code, the labels
    of a column below its radix, the first column the most significant, so that the ids are ordered by the columns
    as they are given.  A combination that no row has leaves its id unused.  More ids than an int64 counts are
    refused with an ``OutOfRangeError``."""
    # by Horner's rule, in place, without a temporary array of a column
    combined = columns[0].astype(np.int64)
    n_ids = radices[0]
    for labels, radix in zip(columns[1:], radices[1:]):
        if radix > 1 and n_ids > np.iinfo(np.int64).max // radix:
            raise OutOfRangeError(COMBINED_LABELS_TOO_MANY)
        combined *= radix
        # (labels of any integer dtype, an unsigned one as well: below their radix, they are exact in an int64)
        np.add(combined, labels, out=combined, dtype=np.int64, casting="unsafe")
        n_ids *= radix
    return combined, n_ids


class MissingValues(NamedTuple):
    """The values in no group, sorted by how they are found: the three that stand for many, and the others."""

    has_none: bool
    has_nan: bool
    has_nat: bool
    others: tuple[Any, ...]

    @property
    def is_empty(self) -> bool:
        """Whether no value is in no group."""
        return not (self.has_none or self.has_nan or self.has_nat or self.others)


# ``MISSING_VALUES`` as they are found, which most calls name
_DEFAULT_MISSING = MissingValues(has_none=True, has_nan=True, has_nat=True, others=())


def _is_number(value: object) -> bool:
    """Whether the value is a number or a flag; numpy's durations are integers to python, and no number here."""
    return isinstance(value, (numbers.Number, np.bool_)) and not isinstance(value, (np.datetime64, np.timedelta64))


def _is_nan(value: object) -> bool:
    """Whether the value is a nan: a number not equal to itself."""
    return _is_number(value) and bool(value != value)


def _is_nat(value: object) -> bool:
    """Whether the value is the NaT of numpy's dates or durations."""
    return isinstance(value, (np.datetime64, np.timedelta64)) and bool(np.isnat(value))


def resolve_missing_values(missing: Any) -> MissingValues:
    """The values in no group of a ``missing=``: a scalar (``None``, a string or bytes among them), or any other
    iterable of them (a list, a tuple, a set, an array, a pandas column); an empty one names none.  Each value as
    numpy compares it (``_as_numpy_value``)."""
    if missing is MISSING_VALUES:
        return _DEFAULT_MISSING
    values: tuple[Any, ...]
    if isinstance(missing, np.ndarray):
        # (the scalars of numpy, not ``tolist``, which turns a NaT into None)
        values = tuple(missing.ravel())
    elif missing is None or isinstance(missing, (str, bytes)) or not isinstance(missing, Iterable):
        values = (missing,)
    else:
        values = tuple(missing)
    values = tuple(map(_as_numpy_value, values))
    has_none = any(value is None for value in values)
    has_nan = any(_is_nan(value) for value in values)
    has_nat = any(_is_nat(value) for value in values)
    others = tuple(value for value in values if value is not None and not _is_nan(value) and not _is_nat(value))
    return MissingValues(has_none, has_nan, has_nat, others)


def _as_numpy_value(value: object) -> object:
    """A value of ``missing=`` as numpy compares the values with it: a date of python or pandas (``datetime``,
    ``date``, ``pd.Timestamp``, ``pd.NaT``) as a ``np.datetime64``, a duration (``timedelta``, ``pd.Timedelta``) as a
    ``np.timedelta64``, the NA of pandas as ``None``, which stands for it; any other value as it is."""
    if _is_pandas_na(value):
        return None
    if not isinstance(value, (datetime.date, datetime.timedelta)):
        return value
    # the ones of pandas in their own ticks, nanoseconds, which a datetime of python does not hold; the NaT of pandas
    # is a date to python
    to_numpy = getattr(value, "to_datetime64", None) or getattr(value, "to_timedelta64", None)
    if to_numpy is not None:
        return to_numpy()
    return np.datetime64(value) if isinstance(value, datetime.date) else np.timedelta64(value)


def _can_occur(value: object, kind: str) -> bool:
    """Whether a value other than None, a nan or a NaT can be one of a column of the dtype kind."""
    if kind == "b":
        # a flag equals the number 0 or 1
        return _is_number(value) and value in (0, 1)
    if kind in "iufc":
        return _is_number(value)
    if kind == "M":
        return isinstance(value, np.datetime64)
    if kind == "m":
        return isinstance(value, np.timedelta64)
    if kind == "U":
        return isinstance(value, str)
    if kind == "S":
        return isinstance(value, bytes)
    return False


def can_be_missing(kind: str, missing: MissingValues) -> bool:
    """Whether a value of ``missing`` can occur in a column of the dtype kind: the dtype alone tells, the values
    are not looked at."""
    if kind in "TO":
        return not missing.is_empty
    return (
        (missing.has_nan and kind in "fc")
        or (missing.has_nat and kind in "mM")
        or any(_can_occur(value, kind) for value in missing.others)
    )


def find_missing_labeled(
    values: npt.NDArray[Any], missing: MissingValues | None = None
) -> npt.NDArray[np.bool_] | None:
    """The mask of the values that are in no group among values that are labeled (the distinct values of
    ``to_labels``, the keys of a groupby), None where none of ``missing`` (``MISSING_VALUES`` by default) can
    occur in their dtype (``can_be_missing``)."""
    missing = _DEFAULT_MISSING if missing is None else missing
    kind = values.dtype.kind
    if not can_be_missing(kind, missing):
        return None
    if kind in "TO":
        # (the missing value of a ``StringDType`` is an object, its ``na_object``)
        return _find_missing_labeled_objects(values.astype(object, copy=False), missing)
    found: list[npt.NDArray[np.bool_]] = []
    if missing.has_nan and kind in "fc":
        found.append(np.asarray(np.isnan(values), dtype=bool))
    if missing.has_nat and kind in "mM":
        found.append(np.asarray(np.isnat(values), dtype=bool))
    found.extend(np.asarray(values == value, dtype=bool) for value in missing.others if _can_occur(value, kind))
    return cast("npt.NDArray[np.bool_]", np.logical_or.reduce(found))


def _find_missing_labeled_objects(values: npt.NDArray[np.object_], missing: MissingValues) -> npt.NDArray[np.bool_]:
    """The mask of the objects that are in no group, by numpy's loops over the objects where every comparison
    answers a flag, else one by one."""
    try:
        is_missing = np.zeros(values.shape[0], dtype=bool)
        if missing.has_none:
            is_missing |= values == None
        # numpy reads the comparison of the NA of pandas with None as False, but raises on its comparison with
        # itself: the objects go one by one then (``_is_missing_labeled_object``)
        is_na_possible = missing.has_none and sys.modules.get("pandas") is not None
        if missing.has_nan or missing.has_nat or is_na_possible:
            # the objects not equal to themselves are few: told apart one by one
            for row in np.flatnonzero(values != values):
                is_missing[row] = missing.has_nan if _is_number(values[row]) else missing.has_nat
        for value in missing.others:
            is_missing |= np.asarray(values == value, dtype=bool)
    except TypeError:
        # a value whose comparison answers no flag (the NA of pandas)
        return np.fromiter((_is_missing_labeled_object(value, missing) for value in values), dtype=bool)
    return is_missing


def _is_missing_labeled_object(value: object, missing: MissingValues) -> bool:
    """Whether one object is in no group."""
    if value is None or _is_pandas_na(value):
        return missing.has_none
    if is_missing_object(value):
        return missing.has_nan if _is_number(value) else missing.has_nat
    for other in missing.others:
        try:
            if bool(value == other):
                return True
        except TypeError:
            continue
    return False


def _is_pandas_na(value: object) -> bool:
    """Whether the value is the NA of the pandas the caller imported (``sys.modules``): without pandas there is
    none, and the package does not import it."""
    pandas = sys.modules.get("pandas")
    return pandas is not None and value is pandas.NA


def is_missing_object(value: object) -> bool:
    """Whether an object is a missing value: None, or one not equal to itself (the nan, the NaT).

    A value whose comparison answers no flag (the NA of pandas) is none in a column of values, and left
    to the refusal of ``aggregate``: ``pd.NA`` is no missing value there, ``float("nan")`` is one.  Among the
    values that are labeled the NA is one (``find_missing_labeled``).
    """
    if value is None:
        return True
    is_unequal = value != value
    return isinstance(is_unequal, (bool, np.bool_)) and bool(is_unequal)


def find_missing_objects(values: npt.NDArray[np.object_]) -> npt.NDArray[np.bool_]:
    """The mask of the missing objects of a column of values, ``is_missing_object`` telling one."""
    try:
        # (numpy's loops over the objects, five times the python loop at 10**6 values)
        return cast("npt.NDArray[np.bool_]", (values == None) | (values != values))
    except TypeError:
        # a value whose comparison answers no flag (the NA of pandas): one by one
        return np.fromiter((is_missing_object(value) for value in values), dtype=bool, count=len(values))


def read_labeled_values(values: Any) -> npt.NDArray[Any]:
    """The values ``to_labels`` labels, and so the keys of a groupby and the columns of a mapping, as an array of one
    dimension in native byte order.  Values numpy reads as other ones are refused: the ones of a masked array
    (``NotImplementedError``), of a list (``_read_items``) and of a column of another library
    (``_check_column_held``)."""
    # (an array of numpy itself has nothing to convert)
    arr: npt.NDArray[Any] = values if type(values) is np.ndarray else _read_converted(values)
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return arr


def _read_converted(values: Any) -> npt.NDArray[Any]:
    """The array numpy makes of values that are none, checked to hold them where it has one dimension."""
    if isinstance(values, np.ma.MaskedArray):
        raise NotImplementedError(VALUES_MASKED)
    dtype = getattr(values, "dtype", None)
    if isinstance(dtype, np.dtype):
        return np.asanyarray(values)
    if str(dtype) == "String":
        # polars alone hands its strings over in a fixed width, unless one is missing
        items = np.asanyarray(values, dtype=object)
        return _compose_text(items) if _is_text_held(items, "U") else items
    if isinstance(values, (list, tuple)) and values:
        if isinstance(values[0], str) and _is_text_held(values, "U"):
            return _compose_text(values)
        if type(values[0]) in (np.datetime64, np.timedelta64) and len(set(map(type, values))) == 1:
            return _read_dates(values)
    try:
        arr: npt.NDArray[Any] = np.asanyarray(values)
    except ValueError as error:
        if dtype is not None:
            raise
        # lists of different lengths
        raise ValueError(VALUES_NOT_1D) from error
    except OverflowError as error:
        # an integer beside a duration, out of the range of its unit
        raise TypeError(VALUES_CONVERTED) from error
    if arr.ndim != 1:
        return arr
    if dtype is None:
        return _read_items(values, arr)
    _check_column_held(values, arr)
    return arr


def _compose_text(strings: Sequence[str] | npt.NDArray[np.object_]) -> npt.NDArray[np.str_]:
    """The strings in the width of the longest of them, found faster than numpy finds it."""
    return np.array(strings, dtype=f"U{max(map(len, strings), default=1)}")


def _read_dates(dates: Sequence[Any]) -> npt.NDArray[Any]:
    """The dates or the durations of numpy in a list, in the finest unit among them, whatever their order.  A date out
    of the range of that unit, which numpy wraps around without a word (a duration in some of its versions), is refused
    with a ``TypeError``."""
    # the ticks of every item in its own unit: an item of another unit has other ticks, but for 0 and NaT, which are the
    # same in every unit, and for the -1 of a finer unit, which is rounded to the one of a coarser
    ticks = np.frombuffer(b"".join(dates), dtype=np.int64)
    dtype = dates[0].dtype
    if np.datetime_data(dtype)[0] != "generic":
        # all in the unit of the first one, faster than numpy finds the unit
        try:
            arr = np.fromiter(dates, dtype=dtype, count=len(dates))
            if np.array_equal(arr.view(np.int64), ticks):
                # the ticks that do not tell their unit: numpy finds the one of these items
                rows = np.flatnonzero((ticks == 0) | (ticks == -1) | np.isnat(arr))
                if np.asanyarray([dates[0], *(dates[row] for row in rows.tolist())]).dtype == dtype:
                    return arr
        except (OverflowError, TypeError):
            pass
    try:
        arr = np.asanyarray(dates)
        # (years beside days stay objects)
        is_converted = np.zeros(len(dates), dtype=bool) if arr.dtype.kind == "O" else arr.view(np.int64) != ticks
        while is_converted.any():
            # one unit after the other: back in it, a date that was wrapped around is another
            dtype = dates[int(is_converted.argmax())].dtype
            is_of_unit = is_converted & (np.fromiter(dates, dtype=dtype, count=len(dates)).view(np.int64) == ticks)
            if np.any(arr.astype(dtype).view(np.int64)[is_of_unit] != ticks[is_of_unit]):
                raise TypeError(VALUES_CONVERTED)
            is_converted &= ~is_of_unit
    except OverflowError as error:
        raise TypeError(VALUES_CONVERTED) from error
    return arr


def _check_column_held(column: Any, arr: npt.NDArray[Any]) -> None:
    """Refuse a column of another library that numpy reads as ``arr`` with other values: integers with a missing one,
    which become floats (2**53 and 2**53 + 1 one value), and times of day, of nanoseconds in polars and of
    microseconds in python.  The first item that is not missing tells, whatever the library calls its dtype."""
    if arr.dtype.kind not in "Of":
        return
    items = column if arr.dtype.kind == "f" else arr
    first = next((item for item in items if not _is_missing_labeled_object(item, _DEFAULT_MISSING)), None)
    # (a dtype of integers is refused as well where its library hands over objects, as pandas before 2.2 did)
    is_of_integers = arr.dtype.kind == "f" or getattr(column.dtype, "kind", None) in ("i", "u")
    if isinstance(first, datetime.time) or (is_of_integers and isinstance(first, numbers.Integral)):
        raise NotImplementedError(VALUES_OF_COLUMN_CONVERTED.format(dtype=column.dtype))


def _read_items(values: Any, arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The items of a list numpy read as ``arr``: that array where it holds them, the items as objects where they are
    strings and it does not (a nan among them, a null character at an end, a member of an enum), else refused with a
    ``TypeError``: ``1`` read as ``"1"`` or as a duration, a duration as a date, an integer beyond 2**53 as a float."""
    kind = arr.dtype.kind
    if kind in "mM":
        # (an array of pyarrow has dates or durations alone)
        if not isinstance(values, Sequence):
            return arr
        if any(getattr(getattr(item, "dtype", None), "kind", None) != kind for item in values):
            raise TypeError(VALUES_CONVERTED)
        # dates alone, but not a list of numpy's scalars: a deque, or arrays without a dimension among them
        return _read_dates(list(values))
    # what costs little tells that the items are held, for all but few lists
    if kind in "SU":
        is_held = _is_text_held(values, kind)
    else:
        is_held = kind not in "fc" or bool(np.fmax.reduce(np.abs(arr), initial=0) < 2.0**53)
    if is_held:
        return arr
    items = np.fromiter(values, dtype=object, count=len(arr))
    is_present = ~_find_missing_labeled_objects(items, _DEFAULT_MISSING)
    present = items[is_present]
    if kind in "SU" and all(isinstance(item, bytes if kind == "S" else str) for item in present):
        return items
    if kind in "SU" or bool(np.any(arr[is_present].astype(object) != present)):
        raise TypeError(VALUES_CONVERTED)
    return arr


def _is_text_held(values: Any, kind: str) -> bool:
    """Whether a fixed-width array of strings (the kind ``U``) or bytes (``S``) holds the values: they are all of that
    type, none is written in another way than its value (a member of an ``enum``), and none has a null character, which
    such an array drops at an end."""
    try:
        if kind == "S":
            return b"\0" not in b"".join(values)
        is_as_written = {item_type.__str__ for item_type in set(map(type, values))} <= {str.__str__, np.str_.__str__}
        return is_as_written and "\0" not in "".join(values)
    except TypeError:
        return False
