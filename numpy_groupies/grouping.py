"""The groupby over named columns - the second layer of the package.

``aggregate`` takes integer group labels and plain arrays.  This layer takes
the columns as the caller has them: it labels the key columns
(``to_labels``), hands the value columns to ``aggregate`` and answers the
groups with their keys.

The layer knows no dataframe library.  :class:`GroupBy` works on numpy arrays
only, and what is special to a library - how a column is read and what the
answer is built of - is the :class:`Frame` it is given.  The frame of a plain
mapping of arrays lives here (:class:`MappingFrame`), the one of pandas in
``numpy_groupies.pandas_flavor`` and the one of polars in
``numpy_groupies.polars_flavor``, each imported the first time an object of
its library is grouped.

The semantics of ``aggregate`` are not changed here, only chosen: ``skipna``
picks the ``nan...`` form of a function or the plain one, by name.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, Generic, NamedTuple, Self, TypeVar, cast

import numpy as np
import numpy.typing as npt

import numpy_groupies as npg
from numpy_groupies.registry import FuncName
from numpy_groupies.validation import NEGATIVE_INDICES

__all__ = ["Frame", "GroupBy", "Grouping", "KeyColumn", "MappingFrame", "groupby", "label_keys"]

TResult = TypeVar("TResult")

# the dtype kinds with a missing value of their own
_KINDS_WITH_MISSING = "fcmM"
# the dtype kinds an aggregation over every column takes
_NUMERIC_KINDS = "biufc"
_MAX_COMBINATIONS = np.iinfo(np.int64).max
# keys below this many labels are taken as labels however few the rows are
_MIN_DIRECT_SPAN = 1024


def _to_labels(values: npt.NDArray[Any], sort: bool) -> tuple[npt.NDArray[np.intp], npt.NDArray[Any]]:
    """The labelling of the package - the one of the best backend, looked up at the call."""
    to_labels = npg.to_labels
    # the groupby is there where numpy is, and so is the labelling
    assert to_labels is not None
    labels, uniques = to_labels(values, sort=sort)
    # (the labels of the default dtype, intp)
    return cast("npt.NDArray[np.intp]", labels), uniques


def _aggregate(
    group_idx: npt.NDArray[Any], values: npt.NDArray[Any], func: str, size: int, **kwargs: Any
) -> npt.NDArray[Any]:
    """One function over the values, by the labels - the aggregate of the
    package, which is the one of the best implementation there is."""
    # the name of a function is whatever the caller wrote, and the aggregate
    # says so where it names none - its signature spells the names out
    return np.asarray(npg.aggregate(group_idx, values, func=cast("FuncName", func), size=size, **kwargs))


class KeyColumn(NamedTuple):
    """A key column as the frame hands it over.

    ``values`` is what is labelled.  A frame that has labels of its own
    already - the codes of a categorical column - hands over those, with
    ``restore`` to turn the labels that occur into the key values of the
    answer, and ``is_missing`` to tell which of them stand for a missing key.
    Without the two, the values are the keys and the missing ones are the nan,
    the NaT and the None.
    """

    name: Hashable
    values: npt.NDArray[Any]
    restore: Callable[[npt.NDArray[Any]], Any] | None = None
    is_missing: Callable[[npt.NDArray[Any]], npt.NDArray[np.bool_]] | None = None


class Grouping(NamedTuple):
    """The groups of the rows.

    ``group_idx`` holds the label of every row and ``size`` the number of the
    labels ``aggregate`` is asked for.  Not every label is a group of the
    answer: the rows of a dropped key have a label of their own, and keys that
    were taken as labels directly leave the labels unused that no row has.
    ``take`` holds the labels of the groups in the order of the answer - None
    where they are the first ones as they are - and ``keys`` the values of
    every key column by group.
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


# the name of the only column of a series, where a flavour reads one as a frame
SERIES_COLUMN = "__npg_series__"


def is_code_missing(codes: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """The missing keys of a column a flavour labelled itself: the code -1."""
    return codes < 0


class SizeColumn(str):
    """The name of the column the row count of the groups is answered in.

    It is the name "size" where a frame names its columns, and told from a
    column of the caller that happens to be called so by its type.  ``column``
    is the one column the groupby was narrowed to, where it was - pandas names
    the row count after it.
    """

    column: Hashable | None

    def __new__(cls, column: Hashable | None = None) -> Self:
        name = super().__new__(cls, "size")
        name.column = column
        return name


def _find_missing(uniques: npt.NDArray[Any]) -> npt.NDArray[np.bool_] | None:
    """The mask of the missing values among the uniques, None where the dtype has none."""
    kind = uniques.dtype.kind
    if kind in "fc":
        return np.asarray(np.isnan(uniques), dtype=bool)
    if kind in "mM":
        return np.asarray(np.isnat(uniques), dtype=bool)
    if kind == "O":
        # None, and whatever is not equal to itself: the nan, the NaT
        return np.fromiter((value is None or value != value for value in uniques), dtype=bool, count=len(uniques))
    return None


def _label_key(key: KeyColumn, sort: bool, dropna: bool) -> tuple[npt.NDArray[np.intp], npt.NDArray[Any], bool]:
    """The labels of one key column, its uniques, and whether rows are dropped.

    The dropped rows carry the label behind the last one, ``len(uniques)``.
    """
    values = key.values
    # objects with a missing one among them do not sort: they are ordered below
    should_sort = sort and values.dtype.kind != "O"
    labels, uniques = _to_labels(values, should_sort)
    missing = key.is_missing(uniques) if key.is_missing is not None else _find_missing(uniques)
    has_missing = missing is not None and bool(missing.any())
    is_dropping = dropna and has_missing
    # nothing to reorder: sorted with no missing value among the keys, or kept as they appeared
    should_reorder = sort and (has_missing or not should_sort)
    if not is_dropping and not should_reorder:
        return labels, uniques, False
    keep = np.ones(len(uniques), dtype=bool) if missing is None or not has_missing else ~missing
    # the order of the labels: the kept ones first - sorted where asked - the missing behind
    order = np.concatenate([np.flatnonzero(keep), np.flatnonzero(~keep)])
    if sort and not should_sort:
        kept = order[: keep.sum()]
        order[: len(kept)] = kept[np.argsort(uniques[kept], kind="stable")]
    remap = np.empty(len(uniques), dtype=np.intp)
    remap[order] = np.arange(len(uniques), dtype=np.intp)
    if is_dropping:
        n_kept = int(keep.sum())
        remap[remap >= n_kept] = n_kept
        return remap[labels], uniques[order[:n_kept]], True
    return remap[labels], uniques[order], False


def _find_label_span(values: npt.NDArray[Any], *, check_negative: bool) -> int | None:
    """The number of labels the values are, where they can be the group labels as they are.

    That takes integers that do not reach far beyond the number of the rows -
    an array of the size of the largest one is allocated a result.  None says
    the values have to be labelled.

    The one pass here is the one of the largest value.  A negative value is
    found by ``aggregate`` itself, in the pass it runs anyway, so it is asked
    for here only where no ``aggregate`` sees the values as they are:
    ``check_negative``, for the keys that are combined.
    """
    if values.dtype.kind not in "iub" or values.ndim != 1 or len(values) == 0:
        return None
    if values.dtype.kind == "b":
        return 2
    largest = int(values.max())
    if largest < 0 or largest >= max(2 * len(values), _MIN_DIRECT_SPAN):
        return None
    if check_negative and values.dtype.kind == "i" and values.min() < 0:
        return None
    return largest + 1


def _take_observed(group_idx: npt.NDArray[Any], size: int, n_labels: int, sort: bool) -> npt.NDArray[np.intp] | None:
    """The labels below ``n_labels`` that a row has: sorted, or in the order of their first rows.

    None where that is every one of them in their own order.
    """
    # the labels are their own values here: a scalar would be spread out to an array of the rows first
    counts = _aggregate(group_idx, group_idx, "len", size)[:n_labels]
    if sort and size == n_labels and bool(counts.all()):
        return None
    take = np.flatnonzero(counts)
    if not sort:
        rows = np.arange(len(group_idx), dtype=np.intp)
        first_row = _aggregate(group_idx, rows, "first", size)
        take = take[np.argsort(first_row[take], kind="stable")]
    return take


def _as_labels(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    return values.view(np.int8) if values.dtype.kind == "b" else values


def label_keys(
    keys: Sequence[KeyColumn], *, sort: bool = True, dropna: bool = True, label: bool | None = None
) -> Grouping:
    """The groups of the rows by the combinations of their keys.

    ``sort`` orders the groups by their keys - the first key the most
    significant - and counts them in the order of their first appearance
    otherwise.  ``dropna`` takes the rows with a missing key out of the groups.

    The keys are labelled where that is needed only.  Integer keys from zero
    on are group labels already and are taken as they are; the labels no row
    has are left out of the answer.  Whether an integer key is negative is
    left to ``aggregate`` to find, and the keys are labelled when it does.  ``label=True`` labels in any case, and
    ``label=False`` never does: the keys have to be labels then, and every
    label up to the largest is a group, whether a row has it or not.
    """
    if not keys:
        raise ValueError("label_keys: at least one key is needed.")
    names = [key.name for key in keys]
    n_rows = len(keys[0].values)
    # every key: its labels, the values of the labels, and whether rows are dropped
    labelled: list[tuple[npt.NDArray[Any], npt.NDArray[Any], bool]] = []
    is_taken: list[bool] = []
    for key in keys:
        if len(key.values) != n_rows:
            raise ValueError("label_keys: the keys must have the same lengths.")
        span = None if label else _find_label_span(key.values, check_negative=len(keys) > 1)
        is_taken.append(span is not None)
        if span is not None:
            labelled.append((_as_labels(key.values), np.arange(span).astype(key.values.dtype), False))
        elif label is False:
            raise ValueError("label_keys: label=False takes keys that are group labels - integers from 0 on.")
        else:
            labelled.append(_label_key(key, sort, dropna))

    if len(keys) == 1:
        combined, uniques, has_dropped = labelled[0]
        n_combinations = len(uniques)
        # the labelling of the key answers dense labels; the key taken as it is may not be
        is_dense = not is_taken[0]
    else:
        # the combinations as mixed radix numbers: ordered as the keys are
        combined = np.zeros(n_rows, dtype=np.int64)
        n_combinations = 1
        for labels, uniques, _ in labelled:
            radix = max(len(uniques), 1)
            if n_combinations > _MAX_COMBINATIONS // radix:
                raise ValueError("label_keys: too many combinations of the keys for 64 bit ids.")
            combined *= radix
            combined += np.minimum(labels, radix - 1)
            n_combinations *= radix
        has_dropped = any(dropped for _, _, dropped in labelled)
        if has_dropped:
            is_dropped = np.zeros(n_rows, dtype=bool)
            for labels, uniques, dropped in labelled:
                if dropped:
                    is_dropped |= labels == len(uniques)
            # n_combinations is below the int64 maximum, so the id behind the last one is free
            combined[is_dropped] = n_combinations
        is_dense = False

    size = n_combinations + has_dropped
    take: npt.NDArray[np.intp] | None
    if is_dense:
        group_idx, take = combined, None
        ids = np.arange(n_combinations, dtype=np.intp)
    elif label is False or (not label and n_combinations < max(2 * n_rows, _MIN_DIRECT_SPAN)):
        # the ids are few enough to be the labels: nothing is labelled
        group_idx = combined
        try:
            take = None if label is False else _take_observed(combined, size, n_combinations, sort)
        except ValueError as error:
            if str(error) != NEGATIVE_INDICES:
                raise
            # a negative key, found by aggregate in its own pass: the keys are no labels
            return label_keys(keys, sort=sort, dropna=dropna, label=True)
        ids = np.arange(n_combinations, dtype=np.intp) if take is None else take
    else:
        group_idx, ids = _to_labels(combined, sort)
        size, take = len(ids), None
        if has_dropped:
            # the id of the dropped rows is the largest: the last label where sorted
            dropped_label = int(np.flatnonzero(ids == n_combinations)[0])
            if dropped_label != len(ids) - 1:
                take = np.delete(np.arange(len(ids), dtype=np.intp), dropped_label)
            ids = np.delete(ids, dropped_label)

    group_keys: list[Any] = []
    for key, (_, uniques, _) in zip(reversed(keys), reversed(labelled)):
        ids, codes = np.divmod(ids, max(len(uniques), 1))
        key_uniques = uniques[codes] if len(uniques) else uniques
        group_keys.append(key_uniques if key.restore is None else key.restore(key_uniques))
    return Grouping(group_idx, size, take, group_keys[::-1], names)


class Frame(Generic[TResult]):
    """What the groupby needs of a library of named columns - one subclass a library."""

    def list_columns(self) -> list[Hashable]:
        """The names of the columns."""
        raise NotImplementedError

    def has_column(self, name: Any) -> bool:
        """Whether the name is the one of a column."""
        raise NotImplementedError

    def get_key(self, by: Any) -> KeyColumn:
        """The key column of one item of ``by``: the name of a column, or the keys themselves."""
        raise NotImplementedError

    def get_values(self, name: Hashable) -> npt.NDArray[Any]:
        """The values of a column as an array ``aggregate`` takes."""
        raise NotImplementedError

    def is_numeric(self, name: Hashable) -> bool:
        """Whether the column is one of numbers - asked of the values, where the library does not say it cheaper."""
        return self.get_values(name).dtype.kind in _NUMERIC_KINDS

    def build_result(
        self, grouping: Grouping, columns: dict[Hashable, npt.NDArray[Any]], *, as_column: bool
    ) -> TResult:
        """The answer: one array of the groups a name, ``as_column`` where a single column was asked for."""
        raise NotImplementedError


class MappingFrame(Frame["dict[Hashable, Any]"]):
    """The frame of a mapping of names to arrays; the answer is a dict of the keys and the columns."""

    def __init__(self, data: Mapping[Hashable, npt.ArrayLike]) -> None:
        self._data = data

    def list_columns(self) -> list[Hashable]:
        return list(self._data)

    def has_column(self, name: Any) -> bool:
        return isinstance(name, Hashable) and name in self._data

    def get_key(self, by: Any) -> KeyColumn:
        if self.has_column(by):
            return KeyColumn(by, np.asarray(self._data[by]))
        keys = np.asarray(by)
        if keys.ndim != 1:
            # neither a column of the mapping nor a column of keys
            raise KeyError(by)
        return KeyColumn(None, keys)

    def get_values(self, name: Hashable) -> npt.NDArray[Any]:
        return np.asarray(self._data[name])

    def build_result(
        self, grouping: Grouping, columns: dict[Hashable, npt.NDArray[Any]], *, as_column: bool
    ) -> dict[Hashable, Any]:
        result: dict[Hashable, Any] = {}
        for position, (name, key) in enumerate(zip(grouping.names, grouping.keys)):
            result[f"key_{position}" if name is None else name] = key
        result.update(columns)
        return result


# the functions of the groupby: the plain form of ``aggregate`` and the one that skips the nans
_REDUCTIONS: dict[str, tuple[str, str]] = {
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
    # the count is the number of the values that are there, whatever ``skipna`` says
    "count": ("nanlen", "nanlen"),
}
# the degrees of freedom a pandas user expects; ``aggregate`` itself keeps 0
_DEFAULT_KWARGS: dict[str, dict[str, Any]] = {"std": {"ddof": 1}, "var": {"ddof": 1}}


def _reduce_by_name(name: str) -> Callable[..., Any]:
    def reduce(self: GroupBy[Any], *, skipna: bool | None = None, **kwargs: Any) -> Any:
        return self.agg(name, skipna=skipna, **kwargs)

    reduce.__name__ = reduce.__qualname__ = name
    reduce.__doc__ = f"The {name} of every group, for every selected column."
    return reduce


class GroupBy(Generic[TResult]):
    """The rows of a frame grouped by its keys.

    The keys are labelled once, when the first answer is asked for, and every
    aggregation after that is one call of ``aggregate`` a column.
    """

    def __init__(
        self,
        frame: Frame[TResult],
        by: Any,
        *,
        sort: bool = True,
        dropna: bool = True,
        skipna: bool = True,
        label: bool | None = None,
        selection: Sequence[Hashable] | None = None,
        as_column: bool = False,
        grouping: Grouping | None = None,
    ) -> None:
        self._frame = frame
        # a list is several keys, anything else is one: a name, or the keys themselves
        self._by = list(by) if isinstance(by, list) else [by]
        self._sort = sort
        self._dropna = dropna
        self._skipna = skipna
        self._label = label
        self._selection = selection
        self._as_column = as_column
        self._grouping = grouping

    @property
    def grouping(self) -> Grouping:
        """The groups of the rows; labelled at the first use."""
        if self._grouping is None:
            keys = [self._frame.get_key(by) for by in self._by]
            self._grouping = label_keys(keys, sort=self._sort, dropna=self._dropna, label=self._label)
        return self._grouping

    @property
    def ngroups(self) -> int:
        """The number of the groups."""
        return self.grouping.n_groups

    def __getitem__(self, selection: Any) -> GroupBy[TResult]:
        """The groupby of one column (a name) or of several ones (a list of names)."""
        as_column = not isinstance(selection, list)
        names = [selection] if as_column else list(selection)
        for name in names:
            if not self._frame.has_column(name):
                raise KeyError(f"Column not found: {name!r}")
        return type(self)(
            self._frame,
            self._by,
            sort=self._sort,
            dropna=self._dropna,
            skipna=self._skipna,
            label=self._label,
            selection=names,
            as_column=as_column,
            grouping=self.grouping,
        )

    def _list_value_columns(self, *, numeric_only: bool) -> list[Hashable]:
        """The selected columns - without a selection every column that is no key, numeric where asked."""
        if self._selection is not None:
            return list(self._selection)
        key_names = [by for by in self._by if self._frame.has_column(by)]
        names = [name for name in self._frame.list_columns() if name not in key_names]
        if numeric_only:
            names = [name for name in names if self._frame.is_numeric(name)]
        return names

    def _reduce_column(self, name: Hashable, func: str, skipna: bool, kwargs: dict[str, Any]) -> npt.NDArray[Any]:
        """One function over one column, by the groups."""
        if func not in _REDUCTIONS:
            raise ValueError(f"groupby: unknown function {func!r}; known are {sorted([*_REDUCTIONS, 'size'])}.")
        values = self._frame.get_values(name)
        plain, skipping = _REDUCTIONS[func]
        # only the dtypes with a missing value have something to skip
        core_func = skipping if skipna and values.dtype.kind in _KINDS_WITH_MISSING else plain
        if func == "count" and values.dtype.kind not in _KINDS_WITH_MISSING:
            core_func = "len"
        grouping = self.grouping
        own = {**_DEFAULT_KWARGS.get(func, {}), **kwargs}
        return grouping.select(_aggregate(grouping.group_idx, values, core_func, grouping.size, **own))

    def agg(self, func: Any = None, *, skipna: bool | None = None, **kwargs: Any) -> TResult:
        """Aggregate the selected columns.

        ``func`` is the name of a function for every column, or a dict of the
        function per column.  Without it the keywords name the columns of the
        answer: ``agg(total=("x", "sum"), mean_y=("y", "mean"))``.  ``skipna``
        overrides the one the groupby was made with.
        """
        skip = self._skipna if skipna is None else skipna
        columns: dict[Hashable, npt.NDArray[Any]] = {}
        if func is None:
            if not kwargs:
                raise TypeError("agg: a function or named aggregations are needed.")
            for out_name, (name, column_func) in kwargs.items():
                columns[out_name] = self._reduce_column(name, column_func, skip, {})
            return self._frame.build_result(self.grouping, columns, as_column=False)
        if isinstance(func, Mapping):
            for name, column_func in func.items():
                columns[name] = self._reduce_column(name, column_func, skip, kwargs)
            return self._frame.build_result(self.grouping, columns, as_column=False)
        if not isinstance(func, str):
            raise TypeError("agg: the function is given by its name, or a dict of the names by column.")
        if func == "size":
            return self.size()
        for name in self._list_value_columns(numeric_only=func not in ("count", "nunique", "first", "last")):
            columns[name] = self._reduce_column(name, func, skip, kwargs)
        return self._frame.build_result(self.grouping, columns, as_column=self._as_column)

    aggregate = agg

    def size(self) -> TResult:
        """The number of the rows of every group."""
        grouping = self.grouping
        counts = grouping.select(_aggregate(grouping.group_idx, grouping.group_idx, "len", grouping.size))
        selected = self._selection[0] if self._as_column and self._selection else None
        return self._frame.build_result(grouping, {SizeColumn(selected): counts}, as_column=True)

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


def groupby(
    data: Any, by: Any, *, sort: bool = True, dropna: bool = True, skipna: bool = True, label: bool | None = None
) -> GroupBy[Any]:
    """Group the rows of ``data`` by the keys ``by``.

    ``data`` is a mapping of names to arrays, or a ``DataFrame`` or a
    ``Series`` of pandas or of polars - the answers are of the kind the data is.  ``by`` is the name
    of a column, the keys themselves, or a list of either.

        >>> g = groupby({"key": ["b", "a", "b"], "x": [1.0, 2.0, 3.0]}, "key")
        >>> g["x"].sum()
        {'key': array(['a', 'b'], dtype='<U1'), 'x': array([2., 4.])}

    ``sort`` orders the groups by their keys, ``dropna`` leaves the rows with
    a missing key out, and ``skipna`` picks the functions that skip the nans
    of the values (``nansum``) over the ones that do not (``sum``).

    The keys are labelled when the first answer is asked for, and only where
    that is needed: integer keys from zero on are taken as the group labels
    they are.  ``label=True`` labels in any case; ``label=False`` never does
    and answers every label up to the largest as a group, as ``aggregate``.
    """
    # the library is told by the type, so it is imported only for its own objects
    library = type(data).__module__.partition(".")[0]
    if library == "pandas":
        from numpy_groupies import pandas_flavor  # noqa: PLC0415 - optional dependency

        return pandas_flavor.groupby(data, by, sort=sort, dropna=dropna, skipna=skipna, label=label)
    if library == "polars":
        from numpy_groupies import polars_flavor  # noqa: PLC0415 - optional dependency

        return polars_flavor.groupby(data, by, sort=sort, dropna=dropna, skipna=skipna, label=label)
    if isinstance(data, Mapping):
        return GroupBy(MappingFrame(data), by, sort=sort, dropna=dropna, skipna=skipna, label=label)
    raise TypeError(
        f"groupby: no grouping of a {type(data).__name__}; a mapping of arrays, a pandas or a polars object is."
    )
