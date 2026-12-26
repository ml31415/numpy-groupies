# Coming from pandas or polars

`npg.groupby` is the groupby of this package over named columns. It labels the key columns, hands the value columns to
`aggregate` and answers the groups with their keys - a `Series` or a `DataFrame` where it was given one.

```python
import pandas as pd
import numpy_groupies as npg

npg.groupby(df, "key")["value"].mean()        # a Series, the keys as the index
npg.groupby(df, ["key", "day"])[["x", "y"]].sum()   # a DataFrame with a MultiIndex
df.npg.groupby("key").mean()                  # the same through the accessor
```

pandas is no dependency of the package and `import numpy_groupies` does not import it. The `npg` accessor of the
`DataFrame` and the `Series` is registered

- at `import numpy_groupies`, where pandas was imported before it,
- with the first pandas object given to `npg.groupby`,
- or by hand, with `import numpy_groupies.pandas_flavor`.

`pip install numpy-groupies[pandas]` installs the two together.

## polars

The same groupby takes the eager objects of polars, `pl.DataFrame` and `pl.Series`, and answers a `pl.DataFrame` with
the keys as its first columns:

```python
import polars as pl
import numpy_groupies as npg

npg.groupby(df, "key")[["x", "y"]].sum()
df.npg.groupby(["key", "day"]).mean()      # the namespace, registered as the accessor of pandas is
```

polars is no dependency either (`numpy-groupies[polars]` installs the two together), and the module is
`numpy_groupies.polars_flavor`. What is said below about the functions, the options and the labeling holds for polars
as well, with these differences:

- **A `null` is a nan.** The values are handed to `aggregate` as numpy arrays, which know one missing value.
  `skipna=True` skips both and `skipna=False` lets both poison the group - polars itself skips the nulls and lets the
  nans through. An integer column with nulls is computed as `float64`, and a group without a value answers a nan and not
  a null. A null string is skipped as the missing strings of pandas are, and a group without a string answers a null.
- **The groups are sorted by their keys** unless `sort=False` asks for the order of their first appearance (the
  `maintain_order=True` of polars). The rows of a null key are left out; `dropna=False` keeps them as the last group.
- **No `LazyFrame` and no expressions.** The functions are given by their names; collect a lazy frame first.
- **The key columns.** Numbers and booleans without a null are read as they are, without a copy - integers from zero on
  are group labels already. Every other key column (strings, categories, dates, columns with a null) is labeled through
  the ranks polars gives its values.
- The answer of `size()` is a column named `size`.

## Without pandas

The same groupby takes a mapping of names to arrays and answers a dict of the key columns and the result columns:

```python
g = npg.groupby({"key": ["b", "a", "b"], "x": [1.0, 2.0, 3.0]}, "key")
g["x"].sum()
# {'key': array(['a', 'b'], dtype='<U1'), 'x': array([2., 4.])}
```

Its columns have one length, as the ones of a frame: a column of another length is refused when the keys are labeled,
whether it is asked for or not.

A missing string (`None`, or a `nan` in an object array) is skipped as in a frame. Where a group answers a missing
string (`first`, `last`, `min`, `max`), the column is a masked array of numpy strings, masked at those groups:

```python
g = npg.groupby({"key": [0, 0, 1], "word": ["b", "a", None]}, "key")
g["word"].min()
# {'key': array([0, 1]), 'word': masked_array(data=['a', --], mask=[False,  True], ...)}
```

## What is there

| Call | Meaning |
| ---- | ------- |
| `npg.groupby(data, by, sort=True, dropna=True, skipna=True, label=None)` | `by`: the name of a column, the keys themselves (array, `Series`), or a list of either |
| `g["x"]`, `g[["x", "y"]]` | one column (answers a `Series`) or several (a `DataFrame`) |
| `sum prod mean median std var min max first last any all nunique count quantile(q)` | the reductions; without a selection over every numeric column that is no key |
| `g.size()` | the rows of every group |
| `g.agg("sum")`, `g.agg({"x": "sum", "y": "mean"})`, `g.agg(total=("x", "sum"))` | by name, by column, or named |
| `g.ngroups`, `g.grouping` | the number of the groups; the group labels of the rows and the keys of the groups |

Beside it the package has the names a pandas user looks for: `npg.agg` is `npg.aggregate`, and `npg.count` and
`npg.size` are `npg.len`.

## When the keys are labeled

The labeling of the keys is the larger part of the time of a groupby, so it is done only where it is needed, and once:

- Nothing is labeled before the first answer is asked for (the selection `g["x"]` included), and the labels are kept:
  hold on to `g` and every further answer reuses them. A new `df.npg.groupby(...)` labels anew.
- A key has one value per row of the data (a `Series` once it is read by its index, see below): a key of another
  length is refused there, for every answer alike, with both lengths named.
- Integer and boolean keys from zero on are group labels already and are taken as they are - the categorical columns of
  pandas through their codes. The labels no row has are left out of the answer. Several such keys are combined without a
  labeling as long as their combinations are not far more than the rows.
- Everything else is labeled by `to_labels`: floats, datetimes, negative or far apart integers, and the keys with a
  missing value.
- `label=True` labels in any case. `label=False` never does: the keys have to be labels, and every label up to the
  largest is a group of the answer, whether a row has it or not - the answer of `aggregate` itself, without a pass over
  the keys.

## Where it answers as pandas does

| Topic | Behaviour |
| ----- | --------- |
| Order of the groups | sorted by the keys; `sort=False` counts them by their first appearance |
| Missing keys (nan, NaT, None, `NA`) | the rows are left out; `dropna=False` gives them a group, the last one when sorted |
| Categorical keys | ordered by their categories, the answer keeps the categorical index; only the categories that occur are groups (`observed=True`) |
| Several keys | a `MultiIndex` |
| A `Series` as the keys | read by its index, aligned to the rows of the data (`key.reindex(data.index)`): a row whose label the key lacks has a missing key, and a key of duplicate labels is refused unless its index equals the one of the data; an array or an `Index` is read by position |
| `std`, `var` | `ddof=1` - `npg.std` itself keeps `ddof=0` |
| `count` | the values that are not missing; `size` counts the rows |
| Missing strings (`None`, `nan`, `NA`) | the rows are skipped for that column alone, as the nans of numbers: `first`, `last`, `min`, `max` answer the other strings, and a missing value (`nan` in a `str` column) where a group has none; `count` and `nunique` count the others. `skipna=False`: `first` and `last` answer the missing value where the first or last row of the group has it, `nunique` counts it as one more value (`nunique(dropna=False)`) |
| `size()` | a `Series` of the rows of every group - without a name, or with the name of the one column the groupby was narrowed to (`g["x"].size()`) |

## Where it differs

- **The nans of the values are skipped or they poison, by name.** `skipna=True` (the default, as in pandas) calls
  `nansum`, `nanmean`, ...; `skipna=False` calls `sum`, `mean`, ... and a nan in a group makes the answer of the group a
  nan. The argument is taken by `groupby` and by every reduction. Nothing in between exists: there is no `min_count`.
- **`npg.count` is not the `count` of pandas.** As a function of the package it is `len` and counts every value; the
  `count` of the groupby object is `nanlen`.
- **`min` and `max` of strings without `skipna` answer a missing value** where a string of the group is missing, as
  pandas documents its `skipna` and as for numbers; the grouped `min` and `max` of pandas skip a missing string even
  with `skipna=False`.
- **The nullable dtypes are computed as floats.** A column of `Int64` with missing values is aggregated as `float64`
  with nans, and the answer is of a numpy dtype.
- **Functions are given by their names.** `agg` takes no callable and no list of functions, and there is no `apply` and
  no `transform`; `aggregate` with the labels of `g.grouping.group_idx` does what they would.
- **A keyword of `agg` goes to the functions that take it.** `g.agg({"x": "std", "y": "sum"}, ddof=0)` computes the
  `std` with `ddof=0` and the `sum` without it (pandas hands the keywords of a dict to none of its functions); a keyword
  that none of the functions takes is a `TypeError`, named by the functions as written (`sum takes no argument 'ddof'`),
  and so is one a single function does not take (`g.sum(ddof=0)`).
- **No `idxmax`/`idxmin`.** `npg.argmax` answers the position in the array, not the label of the index.
- **Unused categories are no groups**, and `as_index=False` is not there: `result.reset_index()` does it.

## Speed

Two million rows, two float columns, six threads, integer keys that are labels already (milliseconds):

| Groups | Function | `npg.groupby` | pandas |
| ------ | -------- | ------------- | ------ |
| 10 | `sum` | 7.1 | 24.0 |
| 10 | `mean` | 5.7 | 30.6 |
| 10 | `median` | 35.9 | 96.2 |
| 1 000 | `sum` | 6.5 | 25.6 |
| 1 000 | `mean` | 5.7 | 27.2 |
| 1 000 | `median` | 28.2 | 99.7 |
| 100 000 | `sum` | 12.9 | 58.2 |
| 100 000 | `mean` | 17.7 | 58.8 |
| 100 000 | `median` | 54.3 | 132.5 |

Keys that have to be labeled cost the labeling on top: about 5 ms for a thousand distinct values here, 35 ms for 100
000. String keys of pandas are labeled by `pandas.factorize` itself, so a groupby over them takes about as long as the
one of pandas.
