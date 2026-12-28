"""The groupby of the package for pandas: ``npg.groupby(df, by)`` and ``df.npg.groupby(by)``.

This is the one module of the package that imports pandas.  The package
imports it the first time a pandas object is grouped; importing it by hand
registers the ``npg`` accessor of the ``DataFrame`` and the ``Series``.

The results are a ``Series`` or a ``DataFrame`` with the keys as the index,
as pandas answers its own groupby.  What differs is said in ``docs/pandas.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from numpy_groupies.grouping import (
    Frame,
    GroupBy,
    Grouping,
    GroupingFunctions,
    KeyColumn,
    SizeColumn,
    ValueColumn,
    check_dtype_taken,
    check_integers_held,
    is_hashable,
    read_package_functions,
    read_positional_keys,
)
from numpy_groupies.labeling import is_missing_object
from numpy_groupies.validation import (
    GROUPBY_COLUMNS_NESTED,
    GROUPBY_NAME_AMBIGUOUS,
    GROUPBY_SERIES_KEY_NOT_UNIQUE,
)

__all__ = ["PandasFrame", "groupby", "is_numeric_dtype", "read_values"]


def _compose_key(
    name: Hashable, keys: pd.Series | pd.Index, positions: npt.NDArray[np.intp] | None = None
) -> KeyColumn:
    """The key column of a pandas one: numpy dtypes as they are, for ``to_labels`` to label, other columns through
    their codes (a categorical's own, else ``pd.factorize``).

    ``positions`` are the ones of the keys of the rows, where they are not the keys as they stand; a row at -1 has
    a missing key.  With such a row numbers go through their codes as well, which leaves the values as they are:
    ``reindex`` makes floats of integers, and one key of two beyond 2**53.
    """
    restore: Callable[[npt.NDArray[Any]], Any]
    dtype = keys.dtype
    is_lacking = positions is not None and bool(positions.min(initial=0) < 0)
    integers = getattr(dtype, "numpy_dtype", None)
    if not is_lacking and isinstance(integers, np.dtype) and integers.kind in "iu" and not keys.hasnans:
        # the integers of pandas without a missing one are the keys as they are, as the ones of numpy
        values = keys.to_numpy(dtype=integers)
        return KeyColumn(
            name, values if positions is None else values[positions], restore=partial(pd.Index, dtype=dtype)
        )
    if isinstance(dtype, np.dtype) and (dtype.kind == "O" or not is_lacking):
        values = keys.to_numpy()
        if positions is not None:
            # (a nan at -1, also of a key without a row)
            values = pd.api.extensions.take(values, positions, allow_fill=True)
        if dtype.kind != "O":
            return KeyColumn(name, values)
        # (the hash table of pandas, twice as fast as a dict)
        codes, distinct = pd.factorize(values)
        restore = partial(_restore_objects, dtype=dtype)
        return KeyColumn(name, codes, restore=restore, distinct=np.append(distinct, [None]))
    if isinstance(dtype, pd.CategoricalDtype):
        codes = keys.cat.codes if isinstance(keys, pd.Series) else keys.codes

        def restore(uniques: npt.NDArray[Any]) -> Any:
            # pandas gives a missing key the code -1
            return pd.Categorical.from_codes(uniques, dtype=dtype)

    else:
        # sorted here, so the order of the codes is the one of the keys
        codes, categories = pd.factorize(keys, sort=True)
        # integers and bools of numpy, and intervals of them, have no missing value: objects beside a missing key
        held = getattr(dtype, "subtype", dtype)
        has_missing_value = not (isinstance(held, np.dtype) and held.kind in "iub")

        def restore(uniques: npt.NDArray[Any]) -> Any:
            # the code of a missing key is -1, and its key the missing value of the dtype
            is_held = has_missing_value or not (uniques < 0).any()
            kept = categories if is_held else categories.astype(object)
            return pd.Index(kept.array.take(uniques, allow_fill=True), dtype=kept.dtype)

    codes = np.asarray(codes)
    if positions is not None:
        codes = pd.api.extensions.take(codes, positions, allow_fill=True, fill_value=-1)
    return KeyColumn(name, codes, restore=restore, missing=-1)


def _find_positions(labels: pd.Index, index: pd.Index) -> npt.NDArray[np.intp] | None:
    """The position in ``labels`` of every label of ``index``, -1 where it is not there; None where the two are equal.
    Aligned as pandas aligns a ``Series``, which joins a flat index with the level of its name in a ``MultiIndex``
    (``Index.reindex`` does not); duplicate ``labels`` are refused, as by its own groupby."""
    if labels.equals(index):
        return None
    if not labels.is_unique:
        raise ValueError(GROUPBY_SERIES_KEY_NOT_UNIQUE)
    positions = pd.Series(np.arange(len(labels), dtype=np.intp), index=labels)
    return np.asarray(positions.reindex(index, fill_value=-1).to_numpy())


def _restore_objects(uniques: npt.NDArray[Any], dtype: np.dtype[Any] | None = None) -> pd.Index:
    """The keys among objects as pandas has them in its index, a missing one the nan: of the ``dtype`` of their column,
    without one the dtype pandas finds (strings are ``str``)."""
    keys = uniques.astype(object)
    keys[pd.isna(keys)] = np.nan
    return pd.Index(keys, dtype=dtype)


def _compose_strings(values: np.ma.MaskedArray[Any, Any]) -> Any:
    """The strings of an answer with missing ones, missing where masked, in the dtype pandas gives a
    column of numpy strings: ``str`` from pandas 3 on, ``object`` before."""
    return pd.Series(values.data).mask(np.ma.getmaskarray(values)).array


def read_values(column: pd.Series | pd.Index | pd.api.extensions.ExtensionArray, func: str) -> ValueColumn:
    """The values of a column, of a frame or a mapping, for a function: numpy's as they are, the nullable numbers with a
    missing one as floats, strings and the values of a categorical as pandas hands them over; every other dtype is
    refused."""
    dtype = column.dtype
    # (the ``array`` of a ``Series`` of numpy's values has a dtype of its own)
    if isinstance(dtype, np.dtype) or isinstance(column, pd.arrays.NumpyExtensionArray):
        values = np.asarray(column.to_numpy())
        return ValueColumn(values, column.isna if values.dtype.kind == "O" else None)
    # (a ``Sparse`` column has no such dtype)
    is_nullable = is_numeric_dtype(dtype) and hasattr(dtype, "numpy_dtype")
    if is_nullable:
        held = np.float64 if column.isna().any() else dtype.numpy_dtype
        values = np.asarray(column.to_numpy(dtype=held, na_value=np.nan))
    else:
        values = np.asarray(column.to_numpy())
    # dates with a time zone, periods and intervals are objects to numpy, of the dtype strings have
    is_text = isinstance(dtype, pd.CategoricalDtype) or dtype.type in (str, np.object_)
    is_read = is_nullable or is_text or not (is_numeric_dtype(dtype) or values.dtype.kind == "O")
    check_dtype_taken(func, dtype, is_read=is_read)
    if values.dtype.kind == "f" and getattr(dtype, "categories", column).dtype.kind in "iu":
        # (the array selects faster than a ``Series``)
        check_integers_held(func, values, pd.array(column, copy=False).__getitem__)
    # (the nans are the missing values: of a nullable column and among categories, which hold none)
    return ValueColumn(values, column.isna if values.dtype.kind in ("f", "O") else None)


def is_numeric_dtype(dtype: Any) -> bool:
    """Whether a dtype is one of numbers or booleans, and not of categories of them."""
    is_numeric = pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
    return bool(is_numeric and not isinstance(dtype, pd.CategoricalDtype))


class PandasFrame(Frame[Any]):
    """The frame of a ``DataFrame``, or of a ``Series`` as its only column."""

    def __init__(self, data: pd.DataFrame | pd.Series) -> None:
        self._is_series = isinstance(data, pd.Series)
        if not self._is_series and isinstance(data.columns, pd.MultiIndex):
            raise NotImplementedError(GROUPBY_COLUMNS_NESTED)
        self._data = data

    def _get_column(self, position: int) -> pd.Series:
        if self._is_series:
            return self._data
        columns = self._data.columns
        # (by its name, twice as fast, where it is the only one of it)
        return self._data[columns[position]] if columns.is_unique else self._data.iloc[:, position]

    def list_columns(self) -> list[int]:
        return [0] if self._is_series else list(range(len(self._data.columns)))

    def find_columns(self, name: Any) -> list[int]:
        # the column of a ``Series`` is asked for by no name
        if self._is_series:
            return []
        columns = self._data.columns
        if isinstance(name, str):
            # pandas finds a date by its string, which is not the name of the column
            is_name = not isinstance(columns, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex))
        else:
            # (None and a nan are the label of a column without a name)
            is_name = is_hashable(name) and not is_missing_object(name)
        if not is_name or name not in columns:
            return []
        # a position (of numpy in an ``IntervalIndex``), or a slice or a mask of several ones
        found = columns.get_loc(name)
        return [int(found)] if isinstance(found, (int, np.integer)) else np.arange(len(columns))[found].tolist()

    def name_column(self, column: int) -> Hashable:
        name: Hashable = self._data.name if self._is_series else self._data.columns[column]
        return name

    def name_columns(self, columns: list[int]) -> Sequence[Hashable]:
        # in the type and with the name of the column index; a ``Series`` has none, and no result of several columns
        return [] if self._is_series else self._data.columns.take(np.asarray(columns, dtype=np.intp))

    def count_rows(self) -> int:
        return len(self._data)

    def get_key(self, by: Any) -> KeyColumn:
        # a key as pandas reads it: a Series by its index, an Index and the other keys themselves by position (an
        # array of pandas in its dtype, a MultiIndex as one key of its tuples), anything hashable as a name
        if isinstance(by, pd.Series):
            return _compose_key(by.name, by, _find_positions(by.index, self._data.index))
        if isinstance(by, pd.api.extensions.ExtensionArray):
            by = pd.Index(by)
        elif not isinstance(by, pd.Index) and is_hashable(by):
            named = self._get_named_key(by)
            if named is not None:
                return _compose_key(by, named)
        if isinstance(by, pd.MultiIndex):
            by = by.to_flat_index()
        if isinstance(by, pd.Index):
            return _compose_key(by.name, by)
        keys = read_positional_keys(by)
        return KeyColumn(None, keys, restore=_restore_objects if keys.dtype.kind in "TO" else None)

    def _get_named_key(self, name: Hashable) -> pd.Series | pd.Index | None:
        """The column or the level of the index with the name, None where there is none."""
        index = self._data.index
        # (None is the name of an unnamed level, and no key)
        n_levels = 0 if name is None else index.names.count(name)
        columns = self.find_columns(name)
        if n_levels + len(columns) > 1:
            raise ValueError(GROUPBY_NAME_AMBIGUOUS.format(name=name))
        if n_levels:
            # (an index of one level reads an int as a position, though it is its name)
            return index.get_level_values(name) if isinstance(index, pd.MultiIndex) else index
        return self._get_column(columns[0]) if columns else None

    def is_numeric(self, column: int) -> bool:
        return is_numeric_dtype(self._get_column(column).dtype)

    def get_values(self, column: int, func: str) -> ValueColumn:
        return read_values(self._get_column(column), func)

    def compose_result_names(
        self, key_names: Sequence[Hashable], column_names: Sequence[Hashable]
    ) -> Sequence[Hashable]:
        # the keys are the index, whose names are apart from the ones of the columns
        return column_names

    def build_result(
        self, grouping: Grouping, names: Sequence[Hashable], columns: list[npt.NDArray[Any]], *, as_column: bool
    ) -> Any:
        if len(grouping.keys) == 1:
            index = pd.Index(grouping.keys[0], name=grouping.names[0])
        else:
            index = pd.MultiIndex.from_arrays(grouping.keys, names=grouping.names)
        composed = [_compose_strings(values) if isinstance(values, np.ma.MaskedArray) else values for values in columns]
        if as_column:
            name = names[0]
            # the row count of pandas has the name of the one column that was selected, and none without one
            return pd.Series(composed[0], index=index, name=name.column if isinstance(name, SizeColumn) else name)
        # by position: several columns may have one name
        result = pd.DataFrame(dict(enumerate(composed)), index=index)
        result.columns = names
        return result


def groupby(
    data: pd.DataFrame | pd.Series,
    by: Any,
    functions: GroupingFunctions,
    *,
    sort: bool = True,
    dropna: bool = True,
    skipna: bool = True,
    label: bool | None = None,
) -> GroupBy[Any]:
    """The groupby of the rows of a ``DataFrame`` or a ``Series`` by the keys ``by``.

    ``by`` is the name of a column or of a level of the index, a ``Series`` of keys (read by its
    index, as pandas reads it), an ``Index`` or an array of keys (by position), or a list of them;
    ``functions`` are the ones of the implementation it computes with.  See :func:`numpy_groupies.groupby`.
    """
    is_series = isinstance(data, pd.Series)
    frame = PandasFrame(data)
    return GroupBy(
        frame,
        by,
        functions,
        sort=sort,
        dropna=dropna,
        skipna=skipna,
        label=label,
        selection=frame.list_columns() if is_series else None,
        as_column=is_series,
    )


class _Accessor:
    """``df.npg`` and ``series.npg``: the groupby of numpy-groupies on the object."""

    def __init__(self, data: pd.DataFrame | pd.Series) -> None:
        self._data = data

    def groupby(
        self, by: Any, *, sort: bool = True, dropna: bool = True, skipna: bool = True, label: bool | None = None
    ) -> GroupBy[Any]:
        """The groupby of the rows by the keys ``by`` - see :func:`numpy_groupies.groupby`."""
        functions = read_package_functions()
        return groupby(self._data, by, functions, sort=sort, dropna=dropna, skipna=skipna, label=label)


pd.api.extensions.register_dataframe_accessor("npg")(_Accessor)
pd.api.extensions.register_series_accessor("npg")(_Accessor)
