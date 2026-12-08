"""The groupby of the package for polars: ``npg.groupby(df, by)`` and ``df.npg.groupby(by)``.

This is the one module of the package that imports polars.  The package
imports it the first time a polars object is grouped; importing it by hand
registers the ``npg`` namespace of the ``DataFrame`` and the ``Series``.

The answers are a ``DataFrame`` with the keys as its first columns, as polars
answers its own ``group_by``.  The frames are the eager ones, and the functions
are given by their names - no ``LazyFrame`` and no expressions.

A ``null`` of polars is a nan here: the values are handed to ``aggregate`` as
numpy arrays, which know the one missing value.  ``skipna`` decides about both.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from numpy_groupies.grouping import Frame, GroupBy, Grouping, KeyColumn

__all__ = ["PolarsFrame", "groupby"]

_SERIES_COLUMN = "__npg_series__"
# the name of the answer of a series without a name
_UNNAMED_VALUES = "value"


def _is_plain_number(column: pl.Series) -> bool:
    """Whether the column is one of numbers or booleans without a null: numpy reads those as they are."""
    return bool((column.dtype.is_numeric() or column.dtype == pl.Boolean) and column.null_count() == 0)


def _is_code_missing(codes: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    return codes < 0


def _compose_key(name: Hashable, keys: pl.Series) -> KeyColumn:
    """The key column of a polars one.

    The numbers without a null are the keys as they are - integers from zero
    on are group labels then, and nothing is labelled.  Every other column -
    the strings, the dates, the categories, the ones with a null - is labelled
    through the ranks of its values, which polars counts in the order of the
    sorted values; a null has no rank and is the missing key.  The nan of a
    float column is a missing key as well, as it is where the column holds no
    null and is read as it is: polars ranks it behind every number, so the
    codes of the numbers do not move when it is taken out.
    """
    if _is_plain_number(keys):
        return KeyColumn(name, keys.to_numpy())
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

    return KeyColumn(name, codes, restore=restore, is_missing=_is_code_missing)


class PolarsFrame(Frame["pl.DataFrame"]):
    """The frame of a ``DataFrame``, or of a ``Series`` as its only column."""

    def __init__(self, data: pl.DataFrame | pl.Series) -> None:
        self._is_series = isinstance(data, pl.Series)
        self._data = data

    def _get_column(self, name: Hashable) -> pl.Series:
        if isinstance(self._data, pl.Series):
            return self._data
        return self._data[str(name)]

    def list_columns(self) -> list[Hashable]:
        if isinstance(self._data, pl.Series):
            return [_SERIES_COLUMN]
        return list(self._data.columns)

    def has_column(self, name: Any) -> bool:
        return isinstance(name, str) and name in self.list_columns()

    def is_numeric(self, name: Hashable) -> bool:
        dtype = self._get_column(name).dtype
        return bool(dtype.is_numeric() or dtype == pl.Boolean)

    def get_key(self, by: Any) -> KeyColumn:
        if not self._is_series and self.has_column(by):
            return _compose_key(by, self._get_column(by))
        if isinstance(by, pl.Series):
            return _compose_key(by.name or None, by)
        keys = np.asarray(by)
        if keys.ndim != 1 or len(keys) != len(self._data):
            raise KeyError(by)
        return KeyColumn(None, keys)

    def get_values(self, name: Hashable) -> npt.NDArray[Any]:
        column = self._get_column(name)
        if self.is_numeric(name) and column.null_count():
            # the nulls are nans, as ``aggregate`` knows the missing values
            return np.asarray(column.cast(pl.Float64).to_numpy())
        return np.asarray(column.to_numpy())

    def build_result(
        self, grouping: Grouping, columns: dict[Hashable, npt.NDArray[Any]], *, as_column: bool
    ) -> pl.DataFrame:
        series: list[pl.Series] = []
        for position, (name, key) in enumerate(zip(grouping.names, grouping.keys)):
            series.append(pl.Series(f"key_{position}" if name is None else str(name), key))
        for name, values in columns.items():
            if name == _SERIES_COLUMN:
                name = self._data.name if isinstance(self._data, pl.Series) and self._data.name else _UNNAMED_VALUES
            series.append(pl.Series(str(name), values))
        return pl.DataFrame(series)


def groupby(
    data: pl.DataFrame | pl.Series,
    by: Any,
    *,
    sort: bool = True,
    dropna: bool = True,
    skipna: bool = True,
    label: bool | None = None,
) -> GroupBy[pl.DataFrame]:
    """Group the rows of a ``DataFrame`` or a ``Series`` by the keys ``by``.

    ``by`` is the name of a column, a ``Series`` or an array of keys, or a
    list of them.  See :func:`numpy_groupies.grouping.groupby`.
    """
    if not isinstance(data, (pl.DataFrame, pl.Series)):
        raise TypeError(f"groupby: no grouping of a polars {type(data).__name__}; collect it into a DataFrame first.")
    is_series = isinstance(data, pl.Series)
    return GroupBy(
        PolarsFrame(data),
        by,
        sort=sort,
        dropna=dropna,
        skipna=skipna,
        label=label,
        selection=[_SERIES_COLUMN] if is_series else None,
        as_column=is_series,
    )


class _Namespace:
    """``df.npg`` and ``series.npg``: the groupby of numpy-groupies on the object."""

    def __init__(self, data: pl.DataFrame | pl.Series) -> None:
        self._data = data

    def groupby(
        self, by: Any, *, sort: bool = True, dropna: bool = True, skipna: bool = True, label: bool | None = None
    ) -> GroupBy[pl.DataFrame]:
        """Group the rows by the keys ``by`` - see :func:`numpy_groupies.groupby`."""
        return groupby(self._data, by, sort=sort, dropna=dropna, skipna=skipna, label=label)


pl.api.register_dataframe_namespace("npg")(_Namespace)
pl.api.register_series_namespace("npg")(_Namespace)
