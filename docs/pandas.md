# Coming from pandas

`npg.groupby` is the groupby of this package over named columns. It labels the key columns, hands the value columns to `aggregate` and answers the groups with their keys - a `Series` or a `DataFrame` where it was given one.

```python
import pandas as pd
import numpy_groupies as npg

npg.groupby(df, "key")["value"].mean()        # a Series, the keys as the index
npg.groupby(df, ["key", "day"])[["x", "y"]].sum()   # a DataFrame with a MultiIndex
df.npg.groupby("key").mean()                  # the same through the accessor
```

pandas is no dependency of the package and `import numpy_groupies` does not import it. The `npg` accessor of the `DataFrame` and the `Series` is registered

- at `import numpy_groupies`, where pandas was imported before it,
- with the first pandas object given to `npg.groupby`,
- or by hand, with `import numpy_groupies.pandas_flavor`.

`pip install numpy-groupies[pandas]` installs the two together.

## Without pandas

The same groupby takes a mapping of names to arrays and answers a dict of the key columns and the result columns:

```python
g = npg.groupby({"key": ["b", "a", "b"], "x": [1.0, 2.0, 3.0]}, "key")
g["x"].sum()
# {'key': array(['a', 'b'], dtype='<U1'), 'x': array([2., 4.])}
```

## What is there

| Call | Meaning |
| ---- | ------- |
| `npg.groupby(data, by, sort=True, dropna=True, skipna=True)` | `by`: the name of a column, the keys themselves (array, `Series`), or a list of either |
| `g["x"]`, `g[["x", "y"]]` | one column (answers a `Series`) or several (a `DataFrame`) |
| `sum prod mean median std var min max first last any all nunique count quantile(q)` | the reductions; without a selection over every numeric column that is no key |
| `g.size()` | the rows of every group |
| `g.agg("sum")`, `g.agg({"x": "sum", "y": "mean"})`, `g.agg(total=("x", "sum"))` | by name, by column, or named |
| `g.ngroups`, `g.grouping` | the number of the groups; the group labels of the rows and the keys of the groups |

Beside it the package has the names a pandas user looks for: `npg.agg` is `npg.aggregate`, and `npg.count` and `npg.size` are `npg.len`.

## Where it answers as pandas does

| Topic | Behaviour |
| ----- | --------- |
| Order of the groups | sorted by the keys; `sort=False` counts them by their first appearance |
| Missing keys (nan, NaT, None) | the rows are left out; `dropna=False` gives them a group, the last one when sorted |
| Categorical keys | ordered by their categories, the answer keeps the categorical index; only the categories that occur are groups (`observed=True`) |
| Several keys | a `MultiIndex` |
| `std`, `var` | `ddof=1` - `npg.std` itself keeps `ddof=0` |
| `count` | the values that are not missing; `size` counts the rows |

## Where it differs

- **The nans of the values are skipped or they poison, by name.** `skipna=True` (the default, as in pandas) calls `nansum`, `nanmean`, ...; `skipna=False` calls `sum`, `mean`, ... and a nan in a group makes the answer of the group a nan. The argument is taken by `groupby` and by every reduction. Nothing in between exists: there is no `min_count`.
- **`npg.count` is not the `count` of pandas.** As a function of the package it is `len` and counts every value; the `count` of the groupby object is `nanlen`.
- **The nullable dtypes are computed as floats.** A column of `Int64` with missing values is aggregated as `float64` with nans, and the answer is of a numpy dtype.
- **Functions are given by their names.** `agg` takes no callable and no list of functions, and there is no `apply` and no `transform`; `aggregate` with the labels of `g.grouping.group_idx` does what they would.
- **No `idxmax`/`idxmin`.** `npg.argmax` answers the position in the array, not the label of the index.
- **Unused categories are no groups**, and `as_index=False` is not there: `result.reset_index()` does it.

## Speed

Two million rows, a thousand groups, two float columns, six threads; the labelling of the keys included:

| Keys | `sum` | `mean` | `std` | `median` |
| ---- | ----- | ------ | ----- | -------- |
| `int64` | 1.8x | 2.8x | 2.6x | 2.2x |
| `float64` | 2.8x | 3.0x | 2.7x | 2.9x |
| categorical | 2.4x | 2.3x | 2.3x | 3.1x |
| two integer keys | 1.5x | 1.7x | 1.5x | 1.8x |
| strings (`str` dtype) | 1.0x | 1.0x | 1.0x | 1.2x |

The numbers are the time of pandas over the time of `df.npg.groupby`. The string keys are labelled by `pandas.factorize` itself, so nothing is won there; the aggregation alone is far ahead of pandas (see [benchmarks.md](benchmarks.md)), and what is left of the time is the labelling.
