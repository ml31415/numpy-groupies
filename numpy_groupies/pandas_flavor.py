"""The groupby of the package for pandas: ``npg.groupby(df, by)`` and ``df.npg.groupby(by)``.

This is the one module of the package that imports pandas.  The package
imports it the first time a pandas object is grouped; importing it by hand
registers the ``npg`` accessor of the ``DataFrame`` and the ``Series``.

The results are a ``Series`` or a ``DataFrame`` with the keys as the index,
as pandas answers its own groupby.  What differs is said in ``docs/pandas.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from numpy_groupies.grouping import (
    SERIES_COLUMN,
    Frame,
    GroupBy,
    Grouping,
    GroupingFunctions,
    KeyColumn,
    SizeColumn,
    is_code_missing,
    is_hashable,
    read_package_functions,
    resolve_positional_keys,
)
from numpy_groupies.validation import GROUPBY_KEY_NAME_AMBIGUOUS

__all__ = ["PandasFrame", "groupby"]


def _compose_key(name: Hashable, keys: pd.Series | pd.Index) -> KeyColumn:
    """The key column of a pandas one: numpy dtypes as they are, other columns through their codes
    (a categorical's own, else ``pd.factorize``)."""
    dtype = keys.dtype
    if isinstance(dtype, np.dtype) and dtype.kind != "O":
        return KeyColumn(name, keys.to_numpy())
    restore: Callable[[npt.NDArray[Any]], Any]
    if isinstance(dtype, pd.CategoricalDtype):
        codes = keys.cat.codes if isinstance(keys, pd.Series) else keys.codes

        def restore(uniques: npt.NDArray[Any]) -> Any:
            # pandas gives a missing key the code -1
            return pd.Categorical.from_codes(uniques, dtype=dtype)

    else:
        # sorted here, so the order of the codes is the one of the keys
        codes, categories = pd.factorize(keys, sort=True)

        def restore(uniques: npt.NDArray[Any]) -> Any:
            # the code of a missing key is -1, and its key the missing value of the dtype
            return pd.Index(categories.array.take(uniques, allow_fill=True), dtype=categories.dtype)

    return KeyColumn(name, np.asarray(codes), restore=restore, is_missing=is_code_missing)


def _compose_strings(values: np.ma.MaskedArray[Any, Any]) -> Any:
    """The strings of an answer with missing ones, missing where masked, in the dtype pandas gives a
    column of numpy strings: ``str`` from pandas 3 on, ``object`` before."""
    return pd.Series(values.data).mask(np.ma.getmaskarray(values)).array


def _is_same_memory(left: pd.Series, right: pd.Series) -> bool:
    """Whether two series are the same values in memory, told without a look at the values."""
    dtype = left.dtype
    if dtype != right.dtype or len(left) != len(right):
        return False
    if isinstance(dtype, np.dtype):
        arrays = left.to_numpy(), right.to_numpy()
    elif isinstance(dtype, (pd.DatetimeTZDtype, pd.PeriodDtype)):
        # (pandas wraps these anew at every access)
        arrays = left.array.view("i8"), right.array.view("i8")
    else:
        return left.array is right.array
    return bool(arrays[0].ctypes.data == arrays[1].ctypes.data and arrays[0].strides == arrays[1].strides)


class PandasFrame(Frame[Any]):
    """The frame of a ``DataFrame``, or of a ``Series`` as its only column."""

    def __init__(self, data: pd.DataFrame | pd.Series) -> None:
        self._is_series = isinstance(data, pd.Series)
        self._data = data

    def list_columns(self) -> list[Hashable]:
        return [SERIES_COLUMN] if self._is_series else list(self._data.columns)

    def count_rows(self) -> int:
        return len(self._data)

    def has_column(self, name: Any) -> bool:
        if self._is_series:
            return isinstance(name, str) and name == SERIES_COLUMN
        return is_hashable(name) and name in self._data.columns

    def _is_column(self, key: Any) -> bool:
        """Whether a key is a column of the frame itself, ``df["k"]``.  A ``Series`` that has only the name of a
        column is another key."""
        if not isinstance(key, pd.Series) or not self.has_column(key.name):
            return False
        column = self._data[key.name]
        # (several columns of one name are a frame)
        return column.ndim == 1 and _is_same_memory(key, column) and key.index.equals(column.index)

    def list_key_columns(self, by: Sequence[Any]) -> list[Hashable]:
        return super().list_key_columns([key.name if self._is_column(key) else key for key in by])

    def get_key(self, by: Any) -> KeyColumn:
        # a key as pandas reads it: a column, a level of the index by its name, a Series by its index, a
        # MultiIndex as one key of its tuples, an Index, an array of pandas (of its dtype) and the other keys
        # themselves by position
        index = self._data.index
        # (None is the name of an unnamed level, and no key)
        n_levels = list(index.names).count(by) if by is not None and is_hashable(by) else 0
        is_column = not self._is_series and self.has_column(by)
        # (several columns of one name are a frame)
        if is_column + n_levels > 1 or (is_column and self._data[by].ndim != 1):
            raise ValueError(GROUPBY_KEY_NAME_AMBIGUOUS.format(name=by))
        if is_column:
            return _compose_key(by, self._data[by])
        if n_levels:
            # (an index of one level reads an int as a position, though it is its name)
            by = index.get_level_values(by) if isinstance(index, pd.MultiIndex) else index
        elif isinstance(by, pd.Series) and not by.index.equals(index):
            # the rows of a label the key lacks have a missing key; a key of duplicate labels is refused by
            # pandas, as by its own groupby
            by = by.reindex(index)
        elif isinstance(by, pd.api.extensions.ExtensionArray):
            by = pd.Index(by)
        if isinstance(by, pd.MultiIndex):
            by = by.to_flat_index()
        if isinstance(by, (pd.Series, pd.Index)):
            return _compose_key(by.name, by)
        return _compose_key(None, pd.Series(resolve_positional_keys(by)))

    def is_numeric(self, name: Hashable) -> bool:
        dtype = (self._data if self._is_series else self._data[name]).dtype
        return bool(pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype))

    def get_values(self, name: Hashable) -> npt.NDArray[Any]:
        column = self._data if self._is_series else self._data[name]
        dtype = column.dtype
        if isinstance(dtype, np.dtype):
            return np.asarray(column.to_numpy())
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
            # the nullable numbers: the missing ones are nans, as ``aggregate`` knows them
            if column.hasnans:
                return np.asarray(column.to_numpy(dtype=np.float64, na_value=np.nan))
            return np.asarray(column.to_numpy(dtype=dtype.numpy_dtype))
        return np.asarray(column.to_numpy())

    def find_missing_objects(self, name: Hashable, values: npt.NDArray[np.object_]) -> npt.NDArray[np.bool_]:
        column = self._data if self._is_series else self._data[name]
        # the nan of ``str``, the NA of ``string`` and None alike
        return np.asarray(column.isna().to_numpy(), dtype=bool)

    def build_result(self, grouping: Grouping, columns: dict[Hashable, npt.NDArray[Any]], *, as_column: bool) -> Any:
        if len(grouping.keys) == 1:
            index = pd.Index(grouping.keys[0], name=grouping.names[0])
        else:
            index = pd.MultiIndex.from_arrays(grouping.keys, names=grouping.names)
        columns = {
            name: _compose_strings(values) if isinstance(values, np.ma.MaskedArray) else values
            for name, values in columns.items()
        }
        if as_column or self._is_series:
            (name, values), *_ = columns.items()
            if self._is_series:
                name = self._data.name
            elif isinstance(name, SizeColumn):
                # the row count of pandas has the name of the one column that
                # was selected, and none without one
                name = name.column
            return pd.Series(values, index=index, name=name)
        return pd.DataFrame(columns, index=index)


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

    ``by`` is the name of a column or of a level of the index, a ``Series`` of keys (read by its index, as
    pandas reads it), an ``Index`` or an array of keys (by position), or a list of them; ``functions`` are the
    ones of the implementation it computes with.  See :func:`numpy_groupies.groupby`.
    """
    is_series = isinstance(data, pd.Series)
    return GroupBy(
        PandasFrame(data),
        by,
        functions,
        sort=sort,
        dropna=dropna,
        skipna=skipna,
        label=label,
        selection=[SERIES_COLUMN] if is_series else None,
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
