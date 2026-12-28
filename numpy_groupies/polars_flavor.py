"""The groupby of the package for polars: ``npg.groupby(df, by)`` and ``df.npg.groupby(by)``.

This is the one module of the package that imports polars.  The package
imports it the first time a polars object is grouped; importing it by hand
registers the ``npg`` namespace of the ``DataFrame`` and the ``Series``.

The results are a ``DataFrame`` with the keys as its first columns, as polars
answers its own ``group_by``.  The frames are the eager ones, and the functions
are given by their names - no ``LazyFrame`` and no expressions.

A ``null`` of polars is a nan here: the values are handed to ``aggregate`` as
numpy arrays, which know the one missing value.  ``skipna`` decides about both.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from numpy_groupies.grouping import (
    Frame,
    GroupBy,
    Grouping,
    GroupingFunctions,
    KeyColumn,
    ValueColumn,
    check_dtype_taken,
    check_integers_held,
    read_package_functions,
    read_positional_keys,
)
from numpy_groupies.labeling import find_missing_labeled, read_labeled_values
from numpy_groupies.validation import GROUPBY_POLARS_UNIT_NOT_HELD

__all__ = ["PolarsFrame", "groupby", "is_numeric_dtype", "read_values"]

# the name of the answer of a series without a name
_UNNAMED_VALUES = "value"
# the dates and durations of numpy that polars has a dtype for (it reads the steps of ``M8[10us]`` as microseconds)
_HELD_TIMES = frozenset(map(np.dtype, ("M8[D]", "M8[ms]", "M8[us]", "M8[ns]", "m8[ms]", "m8[us]", "m8[ns]")))


# the numbers numpy has no dtype for
_NUMBERS_NOT_READ = (pl.Decimal, pl.Int128, pl.UInt128)
# the dtypes beside the numbers whose values numpy has, or whose objects tell (strings among them)
_READ_DTYPES = (pl.String, pl.Categorical, pl.Enum, pl.Date, pl.Datetime, pl.Duration, pl.Object, pl.Null)


def is_numeric_dtype(dtype: pl.DataType) -> bool:
    """Whether a dtype is one of numbers or booleans."""
    return dtype.is_numeric() or isinstance(dtype, pl.Boolean)


def _is_number(dtype: pl.DataType) -> bool:
    """Whether a dtype is one of the numbers and booleans numpy has: no decimal, no integer of 128 bits."""
    return is_numeric_dtype(dtype) and not isinstance(dtype, _NUMBERS_NOT_READ)


def _compose_key(name: Hashable, keys: pl.Series) -> KeyColumn:
    """The key column of a polars one.

    Numbers without a null are the keys as they are, and python objects are labeled as the ones of numpy.  Every other
    column is labeled by the dense ranks of its values; a null, and the nan of a float column, are the missing key
    (code -1).
    """
    if _is_number(keys.dtype) and keys.null_count() == 0:
        return KeyColumn(name, keys.to_numpy())
    if keys.dtype == pl.Object:
        return KeyColumn(name, read_labeled_values(keys), restore=_restore_objects)
    ranks = keys.rank("dense") - 1
    present = keys.drop_nulls()
    if keys.dtype.is_float():
        ranks = pl.select(pl.when(keys.is_nan()).then(None).otherwise(ranks)).to_series()
        present = present.drop_nans()
    codes = ranks.fill_null(-1).to_numpy().astype(np.intp)
    categories = present.unique().sort()

    def restore(uniques: npt.NDArray[Any]) -> pl.Series:
        # the code of a missing key is -1, and its key the null
        positions = pl.Series(uniques, dtype=pl.Int64)
        return categories.gather(pl.when(positions >= 0).then(positions).otherwise(None))

    return KeyColumn(name, codes, restore=restore, missing=-1)


def _restore_objects(uniques: npt.NDArray[Any]) -> pl.Series | npt.NDArray[np.object_]:
    """The keys among objects as polars reads them: a missing one, a nan among strings as well, is its null."""
    keys = uniques.astype(object)
    keys[find_missing_labeled(uniques)] = None
    # (the first object tells polars the dtype, and a None in front of strings tells none)
    is_text = all(key is None or isinstance(key, str) for key in keys)
    return pl.Series(keys.tolist(), dtype=pl.String) if is_text else keys


def read_values(column: pl.Series, func: str) -> ValueColumn:
    """The values of a column, of a frame or a mapping, for a function: numbers with a null as floats, every other dtype
    numpy has the values of as polars hands them over; the others are refused."""
    dtype = column.dtype
    is_number = _is_number(dtype)
    check_dtype_taken(func, dtype, is_read=is_number or isinstance(dtype, _READ_DTYPES))
    has_nulls = is_number and column.null_count() > 0
    # the nulls are nans, as ``aggregate`` knows the missing values
    values = np.asarray((column.cast(pl.Float64) if has_nulls else column).to_numpy())
    if has_nulls and dtype.is_integer():
        check_integers_held(func, values, column.filter)
    return ValueColumn(values, column.is_null if values.dtype.kind in ("f", "O") else None)


class PolarsFrame(Frame["pl.DataFrame"]):
    """The frame of a ``DataFrame``, or of a ``Series`` as its only column."""

    def __init__(self, data: pl.DataFrame | pl.Series) -> None:
        self._data = data

    def _get_column(self, name: str) -> pl.Series:
        return self._data if isinstance(self._data, pl.Series) else self._data[name]

    def list_columns(self) -> list[str]:
        if isinstance(self._data, pl.Series):
            return [self._data.name or _UNNAMED_VALUES]
        return list(self._data.columns)

    def find_columns(self, name: Any) -> list[str]:
        # the column of a ``Series`` is asked for by no name
        if isinstance(self._data, pl.Series) or not isinstance(name, str):
            return []
        return [name] if name in self._data.columns else []

    def count_rows(self) -> int:
        return len(self._data)

    def is_numeric(self, column: str) -> bool:
        return is_numeric_dtype(self._get_column(column).dtype)

    def get_key(self, by: Any) -> KeyColumn:
        if self.find_columns(by):
            return _compose_key(by, self._get_column(by))
        if isinstance(by, pl.Series):
            return _compose_key(by.name or None, by)
        keys = read_positional_keys(by)
        if keys.dtype.kind in "mM" and keys.dtype not in _HELD_TIMES:
            raise NotImplementedError(GROUPBY_POLARS_UNIT_NOT_HELD.format(dtype=keys.dtype, kind=keys.dtype.kind))
        return KeyColumn(None, keys, restore=_restore_objects if keys.dtype.kind in "TO" else None)

    def get_values(self, column: str, func: str) -> ValueColumn:
        return read_values(self._get_column(column), func)

    def build_result(
        self, grouping: Grouping, names: Sequence[Hashable], columns: list[npt.NDArray[Any]], *, as_column: bool
    ) -> pl.DataFrame:
        composed = [
            pl.Series(values.tolist(), dtype=pl.String) if isinstance(values, np.ma.MaskedArray) else values
            for values in columns
        ]
        return pl.DataFrame([pl.Series(str(name), column) for name, column in zip(names, [*grouping.keys, *composed])])


def groupby(
    data: pl.DataFrame | pl.Series,
    by: Any,
    functions: GroupingFunctions,
    *,
    sort: bool = True,
    dropna: bool = True,
    skipna: bool = True,
    label: bool | None = None,
) -> GroupBy[pl.DataFrame]:
    """The groupby of the rows of a ``DataFrame`` or a ``Series`` by the keys ``by``.

    ``by`` is the name of a column, a ``Series`` or an array of keys, or a
    list of them; ``functions`` are the ones of the implementation it computes with.  See
    :func:`numpy_groupies.groupby`.
    """
    is_series = isinstance(data, pl.Series)
    frame = PolarsFrame(data)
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


class _Namespace:
    """``df.npg`` and ``series.npg``: the groupby of numpy-groupies on the object."""

    def __init__(self, data: pl.DataFrame | pl.Series) -> None:
        self._data = data

    def groupby(
        self, by: Any, *, sort: bool = True, dropna: bool = True, skipna: bool = True, label: bool | None = None
    ) -> GroupBy[pl.DataFrame]:
        """The groupby of the rows by the keys ``by`` - see :func:`numpy_groupies.groupby`."""
        functions = read_package_functions()
        return groupby(self._data, by, functions, sort=sort, dropna=dropna, skipna=skipna, label=label)


pl.api.register_dataframe_namespace("npg")(_Namespace)
pl.api.register_series_namespace("npg")(_Namespace)
