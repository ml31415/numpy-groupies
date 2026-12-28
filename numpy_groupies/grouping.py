"""The groupby over named columns: the key columns are labeled (``to_labels``), several of them combined
(``combine_dense_labels``), the value columns handed to ``aggregate``, and the groups answered with their keys.

:class:`GroupBy` works on numpy arrays; what is special to a library is its :class:`Frame`:
:class:`MappingFrame` here, the ones of pandas and polars in ``pandas_flavor`` and ``polars_flavor``,
imported the first time an object of their library is grouped.  ``skipna`` picks the ``nan...`` form
of a function or the plain one.  The functions it computes with are the ones of the implementation the package
binds (``bind_groupby``, ``GroupingFunctions``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence, Sized
from collections.abc import Set as AbstractSet
from functools import lru_cache, partial
from importlib import import_module
from types import ModuleType
from typing import Any, Generic, NamedTuple, NoReturn, Self, TypeVar

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import EXTREMES, func_argument_names, takes_strings
from numpy_groupies.inputs import are_strings, cast_into_native_order
from numpy_groupies.labeling import (
    MISSING_VALUES,
    combine_dense_labels,
    find_missing_objects,
    is_direct_span,
    read_labeled_values,
)
from numpy_groupies.registry import FuncName
from numpy_groupies.validation import (
    AGG_FUNCTION_NOT_NAMED,
    AGG_NOTHING_ASKED,
    AGG_RESULT_NOT_READ,
    EXACT_FLOAT64_INTEGER_LIMIT,
    FUNCTION_TAKES_NO_ARGUMENT,
    FUNCTIONS_TAKE_NO_ARGUMENT,
    GROUPBY_COLUMN_NOT_FOUND,
    GROUPBY_COLUMN_REFUSED,
    GROUPBY_DTYPE_NOT_TAKEN,
    GROUPBY_FLAG_UNDECIDED,
    GROUPBY_FUNCTION_UNKNOWN,
    GROUPBY_INTEGERS_NOT_HELD,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_NAME_AMBIGUOUS,
    GROUPBY_NOT_ITERATED,
    GROUPBY_OPTION_NOT_BOOL,
    GROUPBY_RESULT_NAME_TAKEN,
    GROUPBY_SELECTED_TWICE,
    GROUPBY_SERIES_INDEXES_DIFFER,
    GROUPBY_TYPE_UNKNOWN,
    INT64_MAX,
    LABEL_KEYS_LENGTHS,
    LABEL_KEYS_NONE,
    LABEL_KEYS_NOT_LABELS,
    NEGATIVE_INDICES,
    NUMERIC_KINDS,
    STRING_KINDS,
    TEMPORAL_KINDS,
    LossyConversionError,
    check_function_arguments,
)

__all__ = [
    "Frame",
    "GroupBy",
    "Grouping",
    "GroupingFunctions",
    "KeyColumn",
    "MappingFrame",
    "ValueColumn",
    "bind_groupby",
    "check_dtype_taken",
    "check_integers_held",
    "label_keys",
    "read_package_functions",
]

TResult = TypeVar("TResult")

# the dtype kinds with a missing value of their own
_KINDS_WITH_MISSING = "fcmM"
# the labels of one key, its uniques, and whether rows are dropped (label ``len(uniques)``)
_LabeledKey = tuple[npt.NDArray[Any], npt.NDArray[Any], bool]


class GroupingFunctions(NamedTuple):
    """The functions of an implementation the groupby computes with, handed in where the package binds it
    (``bind_groupby``): its ``aggregate`` and its labeling of values (``to_labels``)."""

    aggregate: Callable[..., Any]
    to_labels: Callable[..., Any]


def _aggregate(
    functions: GroupingFunctions,
    group_idx: npt.NDArray[Any],
    values: npt.NDArray[Any],
    func: FuncName,
    size: int,
    **kwargs: Any,
) -> npt.NDArray[Any]:
    """One function over the values, by the labels."""
    return np.asarray(functions.aggregate(group_idx, values, func=func, size=size, **kwargs))


class KeyColumn(NamedTuple):
    """A key column as the frame hands it over.

    ``values`` is what is labeled, and ``missing`` the missing keys among them, as ``to_labels`` takes both.  A
    frame with labels of its own (the codes of a categorical) hands those over, a missing key as the code -1, with
    ``restore`` turning the labels into key values.  A frame that finds the distinct keys faster than ``to_labels``
    hands those over as ``distinct``, for ``to_labels`` to label, and as ``values`` their positions, a missing key
    being the last of them.
    """

    name: Hashable
    values: npt.NDArray[Any]
    restore: Callable[[npt.NDArray[Any]], Any] | None = None
    missing: Any = MISSING_VALUES
    distinct: npt.NDArray[Any] | None = None

    @property
    def is_coded(self) -> bool:
        """Whether ``values`` stand for the keys (codes, positions) and are not the keys themselves."""
        return self.distinct is not None or self.missing is not MISSING_VALUES


class ValueColumn(NamedTuple):
    """A column of values as the frame hands it over.

    ``values`` is an array ``aggregate`` takes, and ``find_missing`` answers the mask of the values that are missing in
    the column of the library (``isna`` of pandas, ``is_null`` of polars): of the missing strings among objects, of the
    nans that stand for the missing numbers of a nullable column.  None where the values are the ones of the column, its
    own nans among them.
    """

    values: npt.NDArray[Any]
    find_missing: Callable[[], npt.ArrayLike] | None = None


class _AskedResult(NamedTuple):
    """A column of the result: the column of the frame it is a function of, that function and its keywords.  ``read``
    holds the values where they were read to tell whether the function is defined for them."""

    column: Any
    func: str
    kwargs: dict[str, Any]
    read: ValueColumn | None = None


# the functions whose result holds no value of the column: whether one is there or true, and how many differ
_FLAGS = frozenset({"any", "all"})
_COUNTING = _FLAGS | {"count", "nunique"}


def check_dtype_taken(func: str, dtype: Any, *, is_read: bool) -> None:
    """Refuse a function over a column of a pandas or polars dtype whose values numpy does not hold as they are.

    Of a categorical numpy has the values and not their order: they are counted and handed out, not compared nor
    computed with.  Of dates with a time zone (``time_zone`` in polars, ``tz`` in pandas) it has the UTC ones, which are
    counted.  ``is_read=False`` is a dtype it has no values of, for every function.
    """
    if getattr(dtype, "categories", None) is not None:
        is_read = is_read and func in _COUNTING | {"first", "last"}
    elif getattr(dtype, "time_zone", None) or getattr(dtype, "tz", None):
        is_read = is_read and func in _COUNTING
    if not is_read:
        raise NotImplementedError(GROUPBY_DTYPE_NOT_TAKEN.format(func=func, dtype=dtype))


def check_integers_held(func: str, values: npt.NDArray[Any], select: Callable[[npt.NDArray[np.bool_]], Any]) -> None:
    """Refuse a column of integers with a missing one where the floats numpy reads it as, ``values``, are not all its
    integers: 2**53 and 2**53 + 1 are one float.  ``select`` answers the integers of the column at a mask of the rows.
    The count and the flags are the ones of the integers all the same."""
    if func in _FLAGS or func == "count":
        return
    large = select(np.abs(values) >= EXACT_FLOAT64_INTEGER_LIMIT)
    magnitudes = np.abs(np.asarray(large)).astype(np.uint64)
    # a float holds an integer whose bits from the highest to the lowest one set are 53 at most
    lowest_bits = magnitudes & (~magnitudes + np.uint64(1))
    if (magnitudes // lowest_bits >= EXACT_FLOAT64_INTEGER_LIMIT).any():
        raise LossyConversionError(GROUPBY_INTEGERS_NOT_HELD)


class Grouping(NamedTuple):
    """The groups of the rows.

    ``group_idx`` is the label of every row, ``size`` the number of labels ``aggregate`` is asked for
    (dropped keys and unused labels included).  ``take`` holds the labels of the groups in the order of
    the answer (None: the first ``n_groups`` as they are), ``keys`` the key values by group.
    """

    group_idx: npt.NDArray[Any]
    size: int
    take: npt.NDArray[np.intp] | None
    keys: list[Any]
    names: list[Hashable]

    @property
    def n_groups(self) -> int:
        """The number of the groups of the answer."""
        return len(self.keys[0])

    def select(self, by_label: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """The groups of the answer out of a result of ``aggregate`` by label."""
        return by_label[: self.n_groups] if self.take is None else by_label[self.take]


def read_positional_keys(by: Any) -> npt.NDArray[Any]:
    """The keys themselves, read by position as ``to_labels`` reads its values (``read_labeled_values``): one item of
    ``by`` that is no name of the frame.  A name that is not found (a tuple is one, as in pandas) is a ``KeyError``."""
    if is_hashable(by) and (isinstance(by, tuple) or np.ndim(by) == 0):
        raise KeyError(GROUPBY_KEY_NOT_TAKEN.format(key=repr(by)))
    return read_labeled_values(by)


def is_hashable(name: Any) -> bool:
    """Whether ``name`` has a hash, as every name of a column has: a list has none, nor a tuple that holds a list."""
    try:
        hash(name)
    except (TypeError, ValueError):
        # (a writable buffer raises a ``ValueError``)
        return False
    return True


def _count_column_rows(column: Any) -> int | None:
    """The rows of a column of a mapping, read without converting it; None of what numpy reads as one item, which
    has no rows: a scalar, a string, a set, a dict, an object without a length."""
    shape = getattr(column, "shape", None)
    if shape is not None:
        return shape[0] if shape else None
    if isinstance(column, (str, bytes, AbstractSet, Mapping)) or not isinstance(column, Sized):
        return None
    return len(column)


class SizeColumn(str):
    """The name "size" of the row count column, told from a caller's column of that name by its type.
    ``column`` is the one column selected, if any (pandas names the row count after it)."""

    column: Hashable | None

    def __new__(cls, column: Hashable | None = None) -> Self:
        name = super().__new__(cls, "size")
        name.column = column
        return name


def _label_key(functions: GroupingFunctions, key: KeyColumn, sort: bool, dropna: bool) -> _LabeledKey:
    """The labels of one key column as ``to_labels`` gives them, its uniques, and whether rows are dropped (label
    ``len(uniques)``).  The missing keys, which ``to_labels`` labels -1, are dropped or are one group: the last one when
    sorted, else where the first of them appears, its key."""
    values = key.values if key.distinct is None else key.distinct
    labels, uniques = functions.to_labels(values, sort=sort, missing=key.missing, return_uniques=True)
    if key.distinct is not None:
        labels = labels[key.values]
    if len(labels) == 0 or labels.min() >= 0:
        return labels, uniques, False
    label = len(uniques)
    if not dropna:
        first_row = int(np.argmin(labels))
        if not sort:
            label = int(labels[:first_row].max(initial=-1)) + 1
            labels[labels >= label] += 1
        missing_key = values[[first_row if key.distinct is None else -1]]
        uniques = np.concatenate([uniques[:label], missing_key, uniques[label:]])
    if label < len(uniques):
        labels[labels < 0] = label
    else:
        # (as unsigned labels -1 is the largest: one pass over the rows instead of three)
        unsigned = labels.view(np.uintp)
        np.minimum(unsigned, np.uintp(label), out=unsigned)
    return labels, uniques, dropna


def _find_label_span(values: npt.NDArray[Any], *, label: bool | None, check_negative: bool) -> int | None:
    """The number of labels the values span where they can be group labels as they are, else None.

    Booleans and integers not far beyond the number of rows qualify, with ``label=False`` any integers from zero on.
    A negative value is left to ``aggregate``, except with ``label=False`` or ``check_negative`` (keys that are
    combined).
    """
    if values.dtype.kind not in ("iu" if label is False else "iub") or values.ndim != 1:
        return None
    if label is False:
        if len(values) == 0:
            return 0
        return None if values.min() < 0 else int(values.max()) + 1
    if len(values) == 0:
        return None
    if values.dtype.kind == "b":
        return 2
    span = int(values.max()) + 1
    if span < 1 or not is_direct_span(span, len(values)):
        return None
    if check_negative and values.dtype.kind == "i" and values.min() < 0:
        return None
    return span


def _take_observed(
    functions: GroupingFunctions, group_idx: npt.NDArray[Any], size: int, n_labels: int, sort: bool
) -> npt.NDArray[np.intp] | None:
    """The labels below ``n_labels`` that a row has, sorted or in the order of their first rows;
    None where that is all of them in order."""
    counts = _aggregate(functions, group_idx, group_idx, "len", size)[:n_labels]
    if sort and size == n_labels and bool(counts.all()):
        return None
    take = np.flatnonzero(counts)
    if not sort:
        rows = np.arange(len(group_idx), dtype=np.intp)
        first_row = _aggregate(functions, group_idx, rows, "first", size)
        take = take[np.argsort(first_row[take], kind="stable")]
    return take


def _as_labels(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The values as labels: a bool column is viewed as int8."""
    return values.view(np.int8) if values.dtype.kind == "b" else values


def label_keys(
    functions: GroupingFunctions,
    keys: Sequence[KeyColumn],
    *,
    n_rows: int | None = None,
    sort: bool = True,
    dropna: bool = True,
    label: bool | None = None,
) -> Grouping:
    """The groups of the rows by the combinations of their keys, computed with the ``functions`` of an
    implementation.

    Every key has a value for each of the ``n_rows`` rows of the data (None: the rows of the first key);
    a key of another length is refused.  ``sort`` orders the groups by their keys (the first most
    significant), else by first appearance.  ``dropna`` takes rows with a missing key out.  Integer keys
    from zero on are taken as labels; a negative one found by ``aggregate`` makes them labeled.
    ``label=True`` always labels; ``label=False`` never does: keys other than integers from zero on are refused, and
    every label up to the largest is a group, in the order of the labels.
    """
    if not keys:
        raise ValueError(LABEL_KEYS_NONE)
    names = [key.name for key in keys]
    if n_rows is None:
        n_rows = len(keys[0].values)
    labeled, is_taken = _label_each_key(functions, keys, n_rows, sort=sort, dropna=dropna, label=label)
    earlier: dict[int, npt.NDArray[np.int64]] = {}
    if len(keys) == 1:
        combined, uniques, has_dropped = labeled[0]
        n_combinations = len(uniques)
        is_dense = not is_taken[0]
    else:
        combined, n_combinations, has_dropped, earlier = _combine_keys(functions, labeled, is_grid=label is False)
        is_dense = False

    size = n_combinations + has_dropped
    take: npt.NDArray[np.intp] | None
    if is_dense:
        group_idx, take = combined, None
        ids = np.arange(n_combinations, dtype=np.intp)
    elif label is False or (not label and is_direct_span(n_combinations, n_rows)):
        group_idx = combined
        try:
            take = None if label is False else _take_observed(functions, combined, size, n_combinations, sort)
        except ValueError as error:
            if str(error) != NEGATIVE_INDICES:
                raise
            return label_keys(functions, keys, n_rows=n_rows, sort=sort, dropna=dropna, label=True)
        ids = np.arange(n_combinations, dtype=np.intp) if take is None else take
    else:
        group_idx, ids, size, take = _label_combinations(functions, combined, n_combinations, has_dropped, sort)
    return Grouping(group_idx, size, take, _decode_group_keys(keys, labeled, ids, earlier), names)


def _label_each_key(
    functions: GroupingFunctions,
    keys: Sequence[KeyColumn],
    n_rows: int,
    *,
    sort: bool,
    dropna: bool,
    label: bool | None,
) -> tuple[list[_LabeledKey], list[bool]]:
    """The labels, uniques and dropped flag of every key, and whether its values are taken as labels as they are."""
    labeled: list[_LabeledKey] = []
    is_taken: list[bool] = []
    for key in keys:
        if len(key.values) != n_rows:
            raise ValueError(LABEL_KEYS_LENGTHS.format(length=len(key.values), n_rows=n_rows))
        is_labeled = label or key.distinct is not None or (label is False and key.is_coded)
        span = None if is_labeled else _find_label_span(key.values, label=label, check_negative=len(keys) > 1)
        is_taken.append(span is not None)
        if span is not None:
            # (in native byte order, as ``to_labels`` answers the keys it labels)
            values = cast_into_native_order(key.values)
            labeled.append((_as_labels(values), np.arange(span).astype(values.dtype, copy=False), False))
        elif label is False:
            raise ValueError(LABEL_KEYS_NOT_LABELS)
        else:
            labeled.append(_label_key(functions, key, sort, dropna))
    return labeled, is_taken


def _combine_keys(
    functions: GroupingFunctions, labeled: list[_LabeledKey], *, is_grid: bool
) -> tuple[npt.NDArray[np.int64], int, bool, dict[int, npt.NDArray[np.int64]]]:
    """The ids of the combinations of the labels of the keys (ordered by the keys, the first most significant),
    the number of the ids, whether rows are dropped - they have the id ``n_combinations`` - and the ids of the earlier
    keys, by the position of the key before which these were labeled.

    Of keys taken as labels as they are, every label up to the largest is a digit, so the ids are the grid ``label=False``
    asks for (``is_grid``).  Where an int64 does not count the ids of the keys so far with the next key, the combinations
    that occur are labeled and are the first digit from there on; the grid is refused then.

    Example: with four keys of 100000 labels each, the ids of the first three are labeled before the fourth.
    """
    earlier: dict[int, npt.NDArray[np.int64]] = {}
    digits: list[npt.NDArray[Any]] = []
    radices: list[int] = []
    for position, (labels, uniques, dropped) in enumerate(labeled):
        # the labels of a key are below its uniques and its label of the dropped rows, the radix of its digit
        radix = len(uniques) + dropped
        if not is_grid and math.prod(radices) * radix > INT64_MAX:
            so_far, earlier[position] = functions.to_labels(
                combine_dense_labels(digits, radices)[0], sort=True, return_uniques=True
            )
            digits, radices = [so_far], [len(earlier[position])]
        digits.append(labels)
        radices.append(radix)
    combined, n_combinations = combine_dense_labels(digits, radices)
    # a row is dropped where one of its keys is: the label of that key is the one after its uniques
    dropped_rows = [labels == len(uniques) for labels, uniques, dropped in labeled if dropped]
    if dropped_rows:
        combined[np.logical_or.reduce(dropped_rows)] = n_combinations
    return combined, n_combinations, bool(dropped_rows), earlier


def _label_combinations(
    functions: GroupingFunctions, combined: npt.NDArray[np.int64], n_combinations: int, has_dropped: bool, sort: bool
) -> tuple[npt.NDArray[np.intp], npt.NDArray[Any], int, npt.NDArray[np.intp] | None]:
    """The labels of the combinations that occur, the combinations, their number, and the groups to take
    where the one of the dropped rows is not the last."""
    group_idx, ids = functions.to_labels(combined, sort=sort, return_uniques=True)
    size = len(ids)
    if not has_dropped:
        return group_idx, ids, size, None
    dropped_label = int(np.flatnonzero(ids == n_combinations)[0])
    take = None if dropped_label == size - 1 else np.delete(np.arange(size, dtype=np.intp), dropped_label)
    return group_idx, np.delete(ids, dropped_label), size, take


def _decode_group_keys(
    keys: Sequence[KeyColumn],
    labeled: list[_LabeledKey],
    ids: npt.NDArray[Any],
    earlier: Mapping[int, npt.NDArray[np.int64]],
) -> list[Any]:
    """The keys of the groups, one array per key column, from the ids of their combinations: a digit of an id per
    key, of its uniques and its label of the dropped rows; the last key the least significant.  ``earlier`` holds the
    ids of the keys before a position, where these were labeled (``_combine_keys``)."""
    group_keys: list[Any] = []
    for position in reversed(range(len(keys))):
        key, (_, uniques, dropped) = keys[position], labeled[position]
        # (what the other keys leave is the digit of the first one)
        ids, codes = np.divmod(ids, max(len(uniques) + dropped, 1)) if position else (ids, ids)
        if position in earlier:
            ids = earlier[position][ids]
        key_uniques = uniques[codes] if len(uniques) else uniques
        group_keys.append(key_uniques if key.restore is None else key.restore(key_uniques))
    return group_keys[::-1]


class Frame(Generic[TResult]):
    """What the groupby needs of a library of named columns; one subclass per library.

    A column is asked for by what the frame finds it by (``find_columns``): its name, or its position where several
    columns may have one name.
    """

    def list_columns(self) -> list[Any]:
        """The columns, as the frame finds them."""
        raise NotImplementedError

    def find_columns(self, name: Any) -> list[Any]:
        """The columns of a name; none for what is no name of a column."""
        raise NotImplementedError

    def name_column(self, column: Any) -> Hashable:
        """The name of a column in a result."""
        name: Hashable = column
        return name

    def name_columns(self, columns: list[Any]) -> Sequence[Hashable]:
        """The names of the columns in a result, as the library keeps them."""
        return columns

    def count_rows(self) -> int | None:
        """The number of the rows, which every key has a value for; None where the frame does not tell it."""
        raise NotImplementedError

    def get_key(self, by: Any) -> KeyColumn:
        """The key column of one item of ``by``: the name of a column, or the keys themselves."""
        raise NotImplementedError

    def get_values(self, column: Any, func: str) -> ValueColumn:
        """The values of a column as an array ``aggregate`` takes, for a function; refused where the array would not
        hold what the function needs of them."""
        raise NotImplementedError

    def is_numeric(self, column: Any) -> bool:
        """Whether the column is one of numbers."""
        raise NotImplementedError

    def compose_result_names(
        self, key_names: Sequence[Hashable], column_names: Sequence[Hashable]
    ) -> Sequence[Hashable]:
        """The names of the columns of a result, resolved before one is computed: the keys are the first of them,
        ``key_0`` for a first key without a name.  Two columns of one name are refused."""
        names = [f"key_{position}" if name is None else name for position, name in enumerate(key_names)]
        names.extend(column_names)
        if len(set(names)) < len(names):
            twice = next(name for position, name in enumerate(names) if name in names[:position])
            raise ValueError(GROUPBY_RESULT_NAME_TAKEN.format(name=twice))
        return names

    def build_result(
        self, grouping: Grouping, names: Sequence[Hashable], columns: list[npt.NDArray[Any]], *, as_column: bool
    ) -> TResult:
        """The result of the columns by group, by the names of ``compose_result_names``; ``as_column`` where a single
        column was asked for.

        A column of strings with missing answers is a masked array (``np.ma.MaskedArray``) of numpy
        strings, masked where missing.
        """
        raise NotImplementedError


class MappingFrame(Frame["dict[Hashable, Any]"]):
    """The frame of a mapping of names to arrays; the answer is a dict of the keys and the columns."""

    def __init__(self, data: Mapping[Hashable, Any]) -> None:
        self._data = data

    def list_columns(self) -> list[Hashable]:
        return list(self._data)

    def find_columns(self, name: Any) -> list[Any]:
        try:
            return [name] if name in self._data else []
        except (TypeError, ValueError):
            # what has no hash is no name (a tuple that holds a list)
            return []

    def count_rows(self) -> int | None:
        # the length every column has, as the columns of a frame have one; one without rows does not count: a scalar
        # stands for every row, and what ``aggregate`` does not take is refused where the column is asked for
        n_rows = None
        # (read once: a mapping may load a column whenever it is asked for one, as ``np.load`` does)
        columns = list(self._data.values())
        for column in columns:
            length = _count_column_rows(column)
            if n_rows is None:
                n_rows = length
            elif length is not None and length != n_rows:
                raise ValueError(LABEL_KEYS_LENGTHS.format(length=length, n_rows=n_rows))
        # (of pandas alone: ``index`` of a list is a method, of an xarray ``DataArray`` a coordinate it may have)
        indexes = [
            column.index
            for column in columns
            if hasattr(column, "index") and _import_flavor(column.__class__, ("Series",))
        ]
        for index in indexes[1:]:
            if not indexes[0].equals(index):
                raise ValueError(GROUPBY_SERIES_INDEXES_DIFFER)
        return n_rows

    def get_key(self, by: Any) -> KeyColumn:
        if self.find_columns(by):
            return KeyColumn(by, read_labeled_values(self._data[by]))
        return KeyColumn(None, read_positional_keys(by))

    def is_numeric(self, column: Any) -> bool:
        items = self._data[column]
        flavor = _import_flavor(items.__class__, _COLUMN_CLASSES)
        if flavor is not None:
            return bool(flavor.is_numeric_dtype(items.dtype))
        try:
            return np.asarray(items).dtype.kind in NUMERIC_KINDS
        except (ValueError, OverflowError):
            # lists numpy reads no array of (of different lengths): refused by ``get_values``, not left out without a word
            return True

    def get_values(self, column: Any, func: str) -> ValueColumn:
        items = self._data[column]
        if type(items) is np.ndarray and items.ndim == 1 and items.dtype.kind != "O":
            # (nothing to look up nor to convert: 1 us of the 50 a groupby of ten rows takes)
            return ValueColumn(items)
        flavor = _import_flavor(items.__class__, _COLUMN_CLASSES)
        if flavor is not None:
            # as in a frame of its library
            read: ValueColumn = flavor.read_values(items, func)
            return read
        if _count_column_rows(items) is None:
            values = np.asarray(items)
        else:
            if isinstance(items, np.ma.MaskedArray) and items.dtype.kind == "U":
                # a result of the groupby itself, None where masked
                items = np.array(items.tolist(), dtype=object)
            values = read_labeled_values(items)
        return ValueColumn(values, partial(find_missing_objects, values) if values.dtype.kind == "O" else None)

    def build_result(
        self, grouping: Grouping, names: Sequence[Hashable], columns: list[npt.NDArray[Any]], *, as_column: bool
    ) -> dict[Hashable, Any]:
        # (the keys are kept for the next result, and the caller may write into this one)
        return dict(zip(names, [keys.copy() for keys in grouping.keys] + columns))


# the functions of the groupby: the plain form and the nan form
_REDUCTIONS: dict[str, tuple[FuncName, FuncName]] = {
    "sum": ("sum", "nansum"),
    "prod": ("prod", "nanprod"),
    "mean": ("mean", "nanmean"),
    "median": ("median", "nanmedian"),
    "std": ("std", "nanstd"),
    "var": ("var", "nanvar"),
    "min": ("min", "nanmin"),
    "max": ("max", "nanmax"),
    "first": ("first", "nanfirst"),
    "last": ("last", "nanlast"),
    "any": ("any", "nanany"),
    "all": ("all", "nanall"),
    "nunique": ("nunique", "nannunique"),
    "quantile": ("quantile", "nanquantile"),
    # the count skips the nans whatever ``skipna`` says
    "count": ("nanlen", "nanlen"),
}
# the degrees of freedom a pandas user expects; ``aggregate`` itself keeps 0
_DEFAULT_KWARGS: dict[str, dict[str, Any]] = {"std": {"ddof": 1}, "var": {"ddof": 1}}
# the functions that answer one string of a group, and the function of the missing rows that tells,
# without ``skipna``, where their answer is missing: as pandas documents it, where the first, the last
# or any string of the group is
_STRING_POISONED_BY: dict[str, FuncName] = {"first": "first", "last": "last", "min": "any", "max": "any"}


def _reduce_present_objects(
    functions: GroupingFunctions,
    grouping: Grouping,
    values: npt.NDArray[np.object_],
    missing: npt.NDArray[np.bool_],
    func: str,
    skipna: bool,
    kwargs: dict[str, Any],
) -> npt.NDArray[Any]:
    """One function over the objects of a column that are not missing, by label.

    A missing string is skipped as a nan is: ``count`` and ``nunique`` count the other strings, and
    ``first``, ``last``, ``min`` and ``max`` answer numpy strings, masked (``np.ma.MaskedArray``) for
    a group without another one.  Without ``skipna`` they are masked as well where the first, the last
    or any string of the group is missing, and ``nunique`` counts the missing ones as one more value.

    Example: the values ``["b", None, None, "a", None]`` by ``[0, 0, 1, 1, 2]`` answer the ``min``
    ``["b", "a", --]`` and the ``count`` ``[1, 1, 0]``; without ``skipna`` the ``min`` is
    ``[--, --, --]`` and the ``last`` ``[--, "a", --]``.
    """
    group_idx, size = grouping.group_idx, grouping.size
    is_present = ~missing
    core_func: FuncName = "len" if func == "count" else _REDUCTIONS[func][0]
    result = _aggregate(functions, group_idx[is_present], values[is_present], core_func, size, **kwargs)
    if func == "nunique" and not skipna:
        result += _aggregate(functions, group_idx, missing, "any", size)
        return result
    if func not in _STRING_POISONED_BY:
        return result
    # the labels no row has keep the fill of ``aggregate``, as in a column without a missing string
    poisoned_by = "all" if skipna else _STRING_POISONED_BY[func]
    is_missing = _aggregate(functions, group_idx, missing, poisoned_by, size, fill_value=False)
    if not is_missing.any():
        return result
    return np.ma.MaskedArray(result, mask=is_missing)


def _reduce_values(
    functions: GroupingFunctions,
    grouping: Grouping,
    column: ValueColumn,
    func: str,
    skipna: bool,
    kwargs: dict[str, Any],
) -> npt.NDArray[Any]:
    """One function over the values of a column, by label."""
    values, find_missing = column
    group_idx, size = grouping.group_idx, grouping.size
    if values.ndim == 0:
        # a scalar of a mapping stands for every row
        values = np.broadcast_to(values, group_idx.shape)
    if find_missing is not None and values.dtype.kind == "O":
        missing = np.broadcast_to(np.asarray(find_missing()), group_idx.shape)
        if missing.any():
            return _reduce_present_objects(functions, grouping, values, missing, func, skipna, kwargs)
    plain, skipping = _REDUCTIONS[func]
    # only the dtypes with a missing value have something to skip
    core_func = skipping if skipna and values.dtype.kind in _KINDS_WITH_MISSING else plain
    if func == "count" and values.dtype.kind not in _KINDS_WITH_MISSING:
        core_func = "len"
    result = _aggregate(functions, group_idx, values, core_func, size, **kwargs)
    if find_missing is not None and func in _FLAGS and not skipna:
        # a nan is true as it is for numpy, and a missing number stands for either: where false makes another flag of the
        # group, the missing one decides it
        others = _aggregate(functions, group_idx, np.where(find_missing(), 0, values), plain, size)
        if grouping.select(others != result).any():
            raise NotImplementedError(GROUPBY_FLAG_UNDECIDED.format(func=func))
    return result


def _select_arguments(func: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The keywords the function takes: ``ddof`` of ``ddof=0, q=0.5`` for ``std``."""
    return {argument: value for argument, value in kwargs.items() if argument in func_argument_names(func)}


def _check_functions(funcs: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    """Refuse what is no name of a function (a callable, a list), a function the groupby does not have, a keyword that
    none of the functions takes, in the names the caller wrote - ``sum``, not the ``nansum`` a skipping groupby computes -
    and a value a function does not take (``check_function_arguments``).

    Example: ``{"x": "std", "y": "sum"}`` takes ``ddof=0`` (for std alone) and refuses ``ddfo=0``.
    """
    for func in funcs:
        if not isinstance(func, str):
            raise TypeError(AGG_FUNCTION_NOT_NAMED)
        if func != "size" and func not in _REDUCTIONS:
            raise ValueError(GROUPBY_FUNCTION_UNKNOWN.format(func=func, known=sorted([*_REDUCTIONS, "size"])))
    for argument, value in kwargs.items():
        taking = [func for func in funcs if argument in func_argument_names(func)]
        if not taking:
            named = list(dict.fromkeys(funcs))
            if len(named) == 1:
                raise TypeError(FUNCTION_TAKES_NO_ARGUMENT.format(func=named[0], argument=argument))
            listed = ", ".join(named[:-1]) + " and " + named[-1]
            raise TypeError(FUNCTIONS_TAKE_NO_ARGUMENT.format(funcs=listed, argument=argument))
        for func in taking:
            check_function_arguments(func, {argument: value})


def _resolve_option(option: str, value: Any) -> bool:
    """An option of the groupby as a bool, of python or numpy; anything else is refused: ``skipna=("x", "sum")`` was
    meant as the name of a result."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(GROUPBY_OPTION_NOT_BOOL.format(option=option, value=value))
    return bool(value)


def _reduce_by_name(name: str) -> Callable[..., Any]:
    def reduce(self: GroupBy[Any], *, skipna: bool | None = None, **kwargs: Any) -> Any:
        return self.agg(name, skipna=skipna, **kwargs)

    reduce.__name__ = reduce.__qualname__ = name
    reduce.__doc__ = f"The {name} of every group, for every selected column."
    return reduce


class GroupBy(Generic[TResult]):
    """The rows of a frame grouped by its keys, labeled at the first answer; one ``aggregate`` per column, with the
    ``functions`` of an implementation."""

    def __init__(
        self,
        frame: Frame[TResult],
        by: Any,
        functions: GroupingFunctions,
        *,
        sort: bool = True,
        dropna: bool = True,
        skipna: bool = True,
        label: bool | None = None,
        selection: Sequence[Any] | None = None,
        as_column: bool = False,
        grouping: Grouping | None = None,
    ) -> None:
        self._frame = frame
        self._functions = functions
        # a list is several keys
        self._by = list(by) if isinstance(by, list) else [by]
        self._sort = _resolve_option("sort", sort)
        self._dropna = _resolve_option("dropna", dropna)
        self._skipna = _resolve_option("skipna", skipna)
        self._label = None if label is None else _resolve_option("label", label)
        self._selection = selection
        self._as_column = as_column
        self._grouping = grouping

    @property
    def grouping(self) -> Grouping:
        """The groups of the rows; labeled at the first use."""
        if self._grouping is None:
            keys = [self._frame.get_key(by) for by in self._by]
            if len(keys) > 1:
                # (two keys of one name are refused by every accessor)
                self._frame.compose_result_names([key.name for key in keys], ())
            self._grouping = label_keys(
                self._functions,
                keys,
                n_rows=self._frame.count_rows(),
                sort=self._sort,
                dropna=self._dropna,
                label=self._label,
            )
        return self._grouping

    @property
    def ngroups(self) -> int:
        """The number of the groups."""
        return self.grouping.n_groups

    def __getitem__(self, selection: Any) -> GroupBy[TResult]:
        """The groupby of one column (a name) or of several ones (a list of names)."""
        if self._selection is not None:
            raise KeyError(GROUPBY_SELECTED_TWICE)
        names = selection if isinstance(selection, list) else [selection]
        columns = [column for name in names for column in self._find_columns(name)]
        return type(self)(
            self._frame,
            self._by,
            self._functions,
            sort=self._sort,
            dropna=self._dropna,
            skipna=self._skipna,
            label=self._label,
            selection=columns,
            # (several columns of one name are a frame)
            as_column=not isinstance(selection, list) and len(columns) == 1,
            grouping=self.grouping,
        )

    def __iter__(self) -> NoReturn:
        raise TypeError(GROUPBY_NOT_ITERATED)

    def __contains__(self, name: object) -> NoReturn:
        raise TypeError(GROUPBY_NOT_ITERATED)

    def _find_columns(self, name: Any) -> list[Any]:
        """The columns of a name the caller wrote, refused where the data or the selection has none."""
        columns = self._frame.find_columns(name)
        if self._selection is not None:
            columns = [column for column in columns if column in self._selection]
        if not columns:
            raise KeyError(GROUPBY_COLUMN_NOT_FOUND.format(name=name))
        return columns

    def _ask_every_column(self, func: str, kwargs: dict[str, Any]) -> list[_AskedResult]:
        """The function over the selected columns - without a selection over the ones it covers of those that are no
        key: a function that computes with the values the numeric ones, ``min`` and ``max`` every one they are defined
        for, a function that hands out or counts the values every one."""
        if self._selection is not None:
            return [_AskedResult(column, func, kwargs) for column in self._selection]
        keys = {column for by in self._by for column in self._frame.find_columns(by)}
        plain, _ = _REDUCTIONS[func]
        asked = []
        for column in self._frame.list_columns():
            if column in keys:
                continue
            is_covered = (takes_strings(plain) and plain not in EXTREMES) or self._frame.is_numeric(column)
            read = self._read_ordered(column, func) if not is_covered and plain in EXTREMES else None
            if is_covered or read is not None:
                asked.append(_AskedResult(column, func, kwargs, read))
        return asked

    def _read_ordered(self, column: Any, func: str) -> ValueColumn | None:
        """The values of a column that is not numeric where ``min`` and ``max`` are defined for them: dates, durations
        and strings, python objects that are strings but for the missing ones among them.  None for the others, and for
        a column that is refused (``get_values``), as categories are."""
        try:
            values, find_missing = read = self._frame.get_values(column, func)
            if values.dtype.kind != "O" or find_missing is None:
                return read if values.dtype.kind in NUMERIC_KINDS + TEMPORAL_KINDS + STRING_KINDS else None
            missing = np.asarray(find_missing(), dtype=bool)
            return ValueColumn(values, lambda: missing) if are_strings(values[~missing]) else None
        except (NotImplementedError, TypeError, ValueError):
            return None

    def _reduce_column(self, asked: _AskedResult, skipna: bool) -> npt.NDArray[Any]:
        """One function over one column, by the groups; what is refused of its values names the column."""
        column, func, kwargs, read = asked
        if func == "size":
            return self._count_rows()
        own = {**_DEFAULT_KWARGS.get(func, {}), **kwargs}
        grouping = self.grouping
        try:
            values = self._frame.get_values(column, func) if read is None else read
            by_label = _reduce_values(self._functions, grouping, values, func, skipna, own)
        except (TypeError, ValueError, OverflowError, NotImplementedError) as error:
            name = self._frame.name_column(column)
            message = GROUPBY_COLUMN_REFUSED.format(name="without a name" if name is None else repr(name), error=error)
            # (the error itself, whatever its class is made of)
            error.args = (message,)
            if str(error) == message:
                raise
            # a ufunc of numpy composes the text of its error itself (``ddof="a"``)
            raise TypeError(message) from error
        return grouping.select(by_label)

    def _count_rows(self) -> npt.NDArray[Any]:
        """The number of the rows of every group."""
        grouping = self.grouping
        return grouping.select(
            _aggregate(self._functions, grouping.group_idx, grouping.group_idx, "len", grouping.size)
        )

    def _resolve_named_result(self, name: str, asked: Any) -> _AskedResult:
        """The column and the function of ``agg(name=asked)``: a tuple of both, ``pd.NamedAgg`` (read by its
        attributes), or the function alone of the one column selected."""
        kwargs = getattr(asked, "kwargs", {})
        if hasattr(asked, "aggfunc") and not getattr(asked, "args", ()):
            asked = (asked.column, asked.aggfunc)
        if isinstance(asked, tuple) and len(asked) == 2:
            column_name, func = asked
            columns = self._find_columns(column_name)
        elif self._as_column:
            column_name, func, columns = None, asked, list(self._selection or ())
        else:
            raise TypeError(AGG_RESULT_NOT_READ.format(name=name, asked=asked))
        if len(columns) > 1:
            raise ValueError(GROUPBY_NAME_AMBIGUOUS.format(name=column_name))
        _check_functions([func], kwargs)
        return _AskedResult(columns[0], func, kwargs)

    def agg(self, func: Any = None, *, skipna: bool | None = None, **kwargs: Any) -> TResult:
        """The selected columns aggregated by group, as the result type of the frame.

        ``func`` is the name of a function for every column, or a dict of the function per column.  Without it the
        keywords name the columns of the answer: ``agg(total=("x", "sum"), mean_y=("y", "mean"))``, of one selected
        column ``agg(total="sum")``.  ``skipna`` overrides the one the groupby was made with.  With a dict, a keyword
        goes to the functions that take it: ``agg({"x": "std", "y": "sum"}, ddof=0)``.
        """
        skip = self._skipna if skipna is None else _resolve_option("skipna", skipna)
        as_column = self._as_column and isinstance(func, str)
        if func is None:
            if not kwargs:
                raise TypeError(AGG_NOTHING_ASKED)
            asked = [self._resolve_named_result(name, result) for name, result in kwargs.items()]
            names: Sequence[Hashable] = list(kwargs)
        else:
            if isinstance(func, Mapping):
                _check_functions(list(func.values()), kwargs)
                asked = [
                    _AskedResult(column, column_func, _select_arguments(column_func, kwargs))
                    for name, column_func in func.items()
                    for column in self._find_columns(name)
                ]
            else:
                _check_functions([func], kwargs)
                if func == "size":
                    return self.size()
                asked = self._ask_every_column(func, kwargs)
            columns = [result.column for result in asked]
            names = [self._frame.name_column(columns[0])] if as_column else self._frame.name_columns(columns)
        names = self._frame.compose_result_names(self.grouping.names, names)
        results = [self._reduce_column(result, skip) for result in asked]
        return self._frame.build_result(self.grouping, names, results, as_column=as_column)

    aggregate = agg

    def size(self) -> TResult:
        """The number of the rows of every group."""
        selected = self._frame.name_column(self._selection[0]) if self._as_column and self._selection else None
        names = self._frame.compose_result_names(self.grouping.names, [SizeColumn(selected)])
        return self._frame.build_result(self.grouping, names, [self._count_rows()], as_column=True)

    sum = _reduce_by_name("sum")
    prod = _reduce_by_name("prod")
    mean = _reduce_by_name("mean")
    median = _reduce_by_name("median")
    std = _reduce_by_name("std")
    var = _reduce_by_name("var")
    min = _reduce_by_name("min")
    max = _reduce_by_name("max")
    first = _reduce_by_name("first")
    last = _reduce_by_name("last")
    any = _reduce_by_name("any")
    all = _reduce_by_name("all")
    nunique = _reduce_by_name("nunique")
    count = _reduce_by_name("count")

    def quantile(self, q: float = 0.5, *, skipna: bool | None = None) -> TResult:
        """The quantile ``q`` (between 0 and 1) of every group, for every selected column."""
        return self.agg("quantile", skipna=skipna, q=q)


# the classes of pandas and polars a column of a mapping may have
_COLUMN_CLASSES = ("Series", "Index", "ExtensionArray")


@lru_cache
def _import_flavor(data_type: type, class_names: tuple[str, ...]) -> ModuleType | None:
    """The module of the package for the library of a type that is one of the classes, or one of the caller's own over
    them (a ``GeoDataFrame``); None for everything else."""
    for base in data_type.__mro__:
        library = base.__module__.partition(".")[0] if base.__name__ in class_names else None
        if library in ("pandas", "polars"):
            return import_module(f"numpy_groupies.{library}_flavor")
    return None


# the functions the package binds (``bind_groupby``): the accessors of pandas and polars group with them, registered
# with the import of their flavor, which knows no implementation
_PACKAGE_FUNCTIONS: list[GroupingFunctions] = []


def bind_groupby(aggregate: Callable[..., Any], to_labels: Callable[..., Any]) -> Callable[..., GroupBy[Any]]:
    """The ``groupby`` of the package over the aggregate and the labeling of an implementation, which the accessors
    of pandas and polars group with as well (``read_package_functions``)."""
    functions = GroupingFunctions(aggregate, to_labels)
    _PACKAGE_FUNCTIONS[:] = [functions]

    def groupby(
        data: Any, by: Any, *, sort: bool = True, dropna: bool = True, skipna: bool = True, label: bool | None = None
    ) -> GroupBy[Any]:
        """The rows of ``data`` grouped by the keys ``by``.

        ``data`` is a mapping of names to arrays, or a pandas or polars ``DataFrame`` or ``Series``; the
        answers are of its kind.  ``by`` is a column name, the keys themselves, or a list of either.

            >>> g = groupby({"key": ["b", "a", "b"], "x": [1.0, 2.0, 3.0]}, "key")
            >>> g["x"].sum()
            {'key': array(['a', 'b'], dtype='<U1'), 'x': array([2., 4.])}

        ``sort`` orders the groups by their keys, ``dropna`` leaves rows with a missing key out, ``skipna``
        picks the nan forms (``nansum``).  ``label``: see ``label_keys``.
        """
        if isinstance(data, Mapping):
            return GroupBy(MappingFrame(data), by, functions, sort=sort, dropna=dropna, skipna=skipna, label=label)
        flavor = _import_flavor(data.__class__, ("DataFrame", "Series"))
        if flavor is None:
            raise TypeError(GROUPBY_TYPE_UNKNOWN.format(type_name=type(data).__name__))
        grouped: GroupBy[Any] = flavor.groupby(
            data, by, functions, sort=sort, dropna=dropna, skipna=skipna, label=label
        )
        return grouped

    # (python names it in its own errors: an unknown keyword)
    groupby.__qualname__ = groupby.__name__
    return groupby


def read_package_functions() -> GroupingFunctions:
    """The functions the package bound (``bind_groupby``), which the accessors of pandas and polars group with: they
    are its only readers, and the import of the package binds them before a flavor can be imported."""
    return _PACKAGE_FUNCTIONS[0]
