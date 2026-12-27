"""The groupby of the package for pandas: ``npg.groupby(df, by)`` and ``df.npg.groupby(by)``.

This is the one module of the package that imports pandas.  The package
imports it the first time a pandas object is grouped; importing it by hand
registers the ``npg`` accessor of the ``DataFrame`` and the ``Series``.

The results are a ``Series`` or a ``DataFrame`` with the keys as the index,
as pandas answers its own groupby.  What differs is said in ``docs/pandas.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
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
from numpy_groupies.labeling import is_missing_object
from numpy_groupies.validation import GROUPBY_COLUMNS_NESTED, GROUPBY_KEY_NAME_AMBIGUOUS, GROUPBY_KEY_NAME_TAKEN

__all__ = ["PandasFrame", "groupby"]


def _compose_key(
    name: Hashable, keys: pd.Series | pd.Index, positions: npt.NDArray[np.intp] | None = None
) -> KeyColumn:
    """The key column of a pandas one: numpy dtypes as they are, other columns through their codes
    (a categorical's own, else ``pd.factorize``).

    ``positions`` are the ones of the keys of the rows, where they are not the keys as they stand; a row at -1 has
    a missing key.  Such keys go through their codes whatever their dtype is, which leaves the values as they are:
    ``reindex`` makes floats of integers, and one key of two beyond 2**53.
    """
    dtype = keys.dtype
    has_lacking = positions is not None and bool((positions < 0).any())
    if isinstance(dtype, np.dtype) and dtype.kind != "O" and not has_lacking:
        values = keys.to_numpy()
        return KeyColumn(name, values if positions is None else values[positions])
    restore: Callable[[npt.NDArray[Any]], Any]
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
            is_held = has_missing_value or not is_code_missing(uniques).any()
            kept = categories if is_held else categories.astype(object)
            return pd.Index(kept.array.take(uniques, allow_fill=True), dtype=kept.dtype)

    codes = np.asarray(codes)
    if positions is not None:
        codes = pd.api.extensions.take(codes, positions, allow_fill=True, fill_value=-1)
    return KeyColumn(name, codes, restore=restore, is_missing=is_code_missing)


def _compose_strings(values: np.ma.MaskedArray[Any, Any]) -> Any:
    """The strings of an answer with missing ones, missing where masked, in the dtype pandas gives a
    column of numpy strings: ``str`` from pandas 3 on, ``object`` before."""
    return pd.Series(values.data).mask(np.ma.getmaskarray(values)).array


class PandasFrame(Frame[Any]):
    """The frame of a ``DataFrame``, or of a ``Series`` as its only column."""

    def __init__(self, data: pd.DataFrame | pd.Series) -> None:
        self._is_series = isinstance(data, pd.Series)
        if not self._is_series and isinstance(data.columns, pd.MultiIndex):
            raise NotImplementedError(GROUPBY_COLUMNS_NESTED)
        self._data = data

    def list_columns(self) -> list[Hashable]:
        return [SERIES_COLUMN] if self._is_series else list(self._data.columns)

    def count_rows(self) -> int:
        return len(self._data)

    def has_column(self, name: Any) -> bool:
        if self._is_series:
            return isinstance(name, str) and name == SERIES_COLUMN
        columns = self._data.columns
        if isinstance(name, str) and isinstance(columns, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
            # pandas finds a date by its string, which is not the name of the column
            return False
        # (None and a nan are the label of a column without a name)
        return is_hashable(name) and not is_missing_object(name) and name in columns

    def check_result_names(self, key_names: Sequence[Hashable], column_names: Iterable[Hashable] = ()) -> None:
        """Nothing to refuse: the keys are the index, whose names are apart from the ones of the columns."""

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
        elif isinstance(by, pd.Series):
            if self.has_column(by.name):
                raise ValueError(GROUPBY_KEY_NAME_TAKEN.format(name=by.name))
            # None where the index is the one of the data; a key of duplicate labels is refused by pandas, as by its
            # own groupby
            _, positions = by.index.reindex(index)
            return _compose_key(by.name, by, positions)
        elif isinstance(by, pd.api.extensions.ExtensionArray):
            by = pd.Index(by)
        if isinstance(by, pd.MultiIndex):
            by = by.to_flat_index()
        if isinstance(by, pd.Index):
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

    ``by`` is the name of a column or of a level of the index, a ``Series`` of keys of another name (read by
    its index, as pandas reads it), an ``Index`` or an array of keys (by position), or a list of them;
    ``functions`` are the ones of the implementation it computes with.  See :func:`numpy_groupies.groupby`.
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
