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
  `skipna=True` skips both and `skipna=False` lets both poison the group - polars itself skips the nulls, and the nans
  in its `min` and `max` alone. Numbers with nulls are computed as `float64`, and where polars answers a null for a
  group of them without a value, the answer is a nan. A null string is skipped as the missing strings of pandas are, and
  a group without a string answers a null, as one without a date does.
- **A nan key is a missing key**, as a null is: polars has a group for each of the two. Its rows are left out, and with
  `dropna=False` the nans and the nulls are one group, its key the null (the nan in a column without a null).
- **`quantile` interpolates** between two values, as pandas does; the default of polars is the nearest one. The
  `quantile`, the `median` and the `mean` of a `Date` column are dates, cut to the day; polars answers the time of the
  day as well.
- **The groups are sorted by their keys** unless `sort=False` asks for the order of their first appearance (the
  `maintain_order=True` of polars). The rows of a null key are left out; `dropna=False` keeps them as the last group.
- **No `LazyFrame` and no expressions.** The functions are given by their names; collect a lazy frame first.
- **The key columns.** Numbers and booleans without a null are read as they are, numbers in one chunk without a copy -
  integers from zero on are group labels already. Every other key column (strings, categories, dates, decimals, columns
  with a null) is labeled through the ranks polars gives its values, a column of python objects as an array of them.
- **Keys that are an array of dates or durations** have a unit polars has as well: days, `ms`, `us` or `ns` for dates,
  `ms`, `us` or `ns` for durations. Any other (`datetime64[s]`) is refused; `keys.astype("M8[ms]")` converts dates,
  `keys.astype("m8[ms]")` durations.
- The answer of `size()` is a column named `size`.
- **A tuple is a name**, as in pandas: polars reads it as several names, here a list is several keys.
- **The keys are columns of the answer**, so a result named as a key is refused
  (see [Without pandas](#without-pandas)): `npg.groupby(df, df["k"] > 1).sum()` would have two columns `k`, where
  polars leaves the values of `k` out without a word. Select other columns or rename the key. A list that names a
  column twice is refused for the same reason.

## Without pandas

The same groupby takes a mapping of names to arrays and answers a dict of the key columns and the result columns:

```python
g = npg.groupby({"key": ["b", "a", "b"], "x": [1.0, 2.0, 3.0]}, "key")
g["x"].sum()
# {'key': array(['a', 'b'], dtype='<U1'), 'x': array([2., 4.])}
```

Its columns have one length, as the ones of a frame, whether they are asked for or not; a scalar stands for every row
of a value column, and is no key. They are read by position: pandas `Series` among them have one index, and are refused
where their indexes differ (`pd.DataFrame(data)` aligns them, `to_numpy()` hands them over by position).

A list of values is read as a list of keys is, by the rules of [`npg.to_labels`](functions.md#labels): a nan or `None`
among strings is a missing string, and a list of mixed kinds (`[1, "a"]`) is refused. A masked array is refused, also
the one of strings the groupby itself answers (below): `result["word"].tolist()` hands it over again, a `None` for every
missing string.

The keys are columns of the answer, so no result may have the name of a key: `npg.groupby({"size": [7, 3, 7]},
"size").size()` and `g.agg(key=("x", "sum"))` are refused, and so is one key given twice. A key without a name is
`key_0`, `key_1`, ... by its position in `by`.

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
| `npg.groupby(data, by, sort=True, dropna=True, skipna=True, label=None)` | `by`: a key or a list of keys, see [The keys](#the-keys) |
| `g["x"]`, `g[["x", "y"]]` | one column (answers a `Series`) or several (a `DataFrame`); a selection is not narrowed by another one |
| `sum prod mean median std var min max first last any all nunique count quantile(q)` | the reductions, see [Without a selection](#without-a-selection) for the columns they cover |
| `g.size()` | the rows of every group |
| `g.agg("sum")`, `g.agg({"x": "sum", "y": "mean"})` | by name, or by column |
| `g.agg(total=("x", "sum"))`, `g["x"].agg(total="sum")` | named (also with `pd.NamedAgg`): a frame of the results; the second one for one column, or a `Series`. `"size"` counts the rows here as well. A selected column may be named again, which pandas refuses: `g["x"].agg(total=("x", "sum"))`, `g["x"].agg({"x": "sum"})` |
| `g.ngroups`, `g.grouping` | the number of the groups; the group labels of the rows and the keys of the groups |

### Without a selection

A reduction covers the columns that are no key and that it is defined for:

| Functions | Columns |
| --------- | ------- |
| `count`, `nunique`, `first`, `last` | every one; a column whose values are not taken (see [The values](#the-values)) is refused by its name |
| `min`, `max` | numbers, booleans, dates, durations and strings, python objects that are all strings but for the missing ones among them; every other column is left out, as categories and dates with a time zone |
| the others | numbers and booleans; `g["day"].median()` or `g.agg({"day": "median"})` asks for the one of dates |

Beside it the package has the names a pandas user looks for: `npg.agg` is `npg.aggregate`, and `npg.count` and
`npg.size` are `npg.len`.

## The keys

`by` is one key or a list of keys; a list is always several keys. Every key has one value per row of the data: one of
another length is refused when the keys are labeled, by every answer alike and with both lengths named.

What a key may hold is what [`npg.to_labels`](functions.md#labels) takes: the keys are labeled by it, missing by its
default (`None`, nan, NaT, `NA`), and refused in its words (`[1, "1"]`, a masked array, two dimensions).

| Key | How it is read |
| --- | -------------- |
| A name | the column of that name, which is then no value; of pandas also a level of the index by its name, the only names a `Series` has. A name of more than one column or level is refused. A tuple is a name |
| A pandas `Series`, for pandas data | the keys themselves whatever its name is, so every column stays a value. It is aligned to the rows of the data by its index, as pandas aligns it, an index named like a level of a `MultiIndex` by that level. A row whose label the key lacks has a missing key. A key of duplicate labels is refused unless its index equals the one of the data |
| A pandas `Series`, for a mapping or polars data | by position, as an array: there is no index to align it with |
| A pandas `Index` | by position; a `MultiIndex` as one key of its tuples, as pandas groups by it |
| An array | by position; for pandas data also an array of pandas (a `pd.Categorical`), in its dtype, and for polars data a `pl.Series` |
| A list, as a column of a mapping or within the list of keys (`[values]`) | by position |
| A column of pandas or polars, for data that is not of its library | by position, as `npg.to_labels` reads it: categories are ordered by their values, integers with a missing one are refused |
| A name that is no column (or level), a callable, a `pd.Grouper` | refused with a `KeyError` that says what a key is |

## The values

Numbers, booleans, dates, durations and strings are aggregated. A column whose values numpy does not hold is refused by
its name; `size` counts the rows of any. A column of pandas or polars is read by the same rules in a frame and in a
mapping:

| Column | What is answered |
| ------ | ---------------- |
| Nullable numbers and booleans with a missing value | computed as `float64`; integers a float does not hold (2\*\*53 + 1) are refused with a `LossyConversionError`, but for `count`, `any` and `all` |
| Categories of strings or numbers, `pl.Enum` | `count`, `nunique`, `first` and `last`, which hand out the value and not the dtype of the categories; of numbers `any` and `all` as well. `min`, `max` and arithmetic are refused: numpy does not know the order of the categories |
| Dates with a time zone | in polars `count`, `nunique`, `any` and `all`; in pandas refused |
| Periods, intervals, sparse numbers, decimals, integers of 128 bits, times of day, lists, structs | refused |
| Python objects | taken as strings, where all but the missing ones are; other objects are refused |

Convert the column (`astype`, `cast`), or select the others. numpy's strings end before a null character at their end:
`"a\x00"` is answered as `"a"`, and `nunique` counts the two as one.

## When the keys are labeled

The labeling of the keys is the larger part of the time of a groupby, so it is done only where it is needed, and once:

- Nothing is labeled before the first answer is asked for (the selection `g["x"]` included), and the labels are kept:
  hold on to `g` and every further answer reuses them. A new `df.npg.groupby(...)` labels anew. The data are read when
  they are needed and not copied: leave them unchanged as long as `g` is used.
- Integer and boolean keys from zero on are group labels already and are taken as they are - the categorical columns of
  pandas through their codes. The labels no row has are left out of the answer. Several such keys are combined without a
  labeling as long as their combinations are not far more than the rows; beyond that the combinations are labeled.
- Everything else is labeled by `to_labels`: floats, datetimes, negative or far apart integers, and the keys with a
  missing value.
- `label=True` labels in any case. `label=False` never does: the keys are group labels already, as the `group_idx` of
  `aggregate`, integers from zero on however large. Every other key is refused, whatever its dtype: strings, categories,
  booleans, dates, floats, objects, a negative or a missing integer. The dtype of the key as handed over tells: for
  pandas data integers are the dtypes of NumPy and `Int64` and its like, not a `Sparse` column or categories of
  integers; a column of a mapping is read as an array of NumPy first, which has integers for both. Every label up to
  the largest is a group of the answer, whether a row has it or not - the answer of `aggregate` itself, in the order of
  the labels whatever `sort` says.

## Where it answers as pandas does

| Topic | Behaviour |
| ----- | --------- |
| Order of the groups | sorted by the keys; `sort=False` counts them by their first appearance |
| Missing keys (nan, NaT, None, `NA`) | the rows are left out; `dropna=False` gives them a group, the last one when sorted |
| Categorical keys | ordered by their categories, the answer keeps the categorical index; only the categories that occur are groups (`observed=True`) |
| Several keys | a `MultiIndex` |
| The keys | columns or levels of the index by their names, a `Series` by its index, an `Index` or an array by position, a `MultiIndex` by its tuples (see [The keys](#the-keys)) |
| `std`, `var` | `ddof=1` - `npg.std` itself keeps `ddof=0` |
| `count` | the values that are not missing; `size` counts the rows |
| Missing strings (`None`, `nan`, `NA`) | the rows are skipped for that column alone, as the nans of numbers: `first`, `last`, `min`, `max` answer the other strings, and a missing value (`nan` in a `str` column) where a group has none; `count` and `nunique` count the others. `skipna=False`: `first` and `last` answer the missing value where the first or last row of the group has it, `nunique` counts it as one more value (`nunique(dropna=False)`) |
| `size()` | a `Series` of the rows of every group - without a name, or with the name of the one column the groupby was narrowed to (`g["x"].size()`) |

## Where it differs

- **The nans of the values are skipped or they poison, by name.** `skipna=True` (the default, as in pandas) calls
  `nansum`, `nanmean`, ...; `skipna=False` calls `sum`, `mean`, ... and a nan in a group makes the answer of the group a
  nan. `any` and `all` answer no nan: without `skipna` a nan is true, as in numpy and pandas, and where the missing
  value of a nullable or a categorical column would decide the answer of a group, the call is refused (pandas answers
  `NA`, and refuses categories). The argument is taken by `groupby` and by every reduction. Nothing in between exists:
  there is no `min_count`.
- **`npg.count` is not the `count` of pandas.** As a function of the package it is `len` and counts every value; the
  `count` of the groupby object is `nanlen`.
- **`min` and `max` of strings without `skipna` answer a missing value** where a string of the group is missing, as
  pandas documents its `skipna` and as for numbers; the grouped `min` and `max` of pandas skip a missing string even
  with `skipna=False`.
- **The nullable dtypes are computed as floats.** A column of `Int64` with missing values is aggregated as `float64`
  with nans, and the answer is of a numpy dtype (see [The values](#the-values)).
- **A sum of booleans or narrow integers is as narrow as the number of rows allows**: 100 rows of `bool` are summed in
  `int8`, 1000 in `int32`, and never beyond the range ([conventions.md](conventions.md#the-derived-dtype)), where pandas
  answers `int64`. Cast the column before, or the result before computing on with it.
- **Functions are given by their names.** `agg` takes no callable and no list of functions, and there is no `apply` and
  no `transform`; [`aggregate` with the labels of the groupby](#functions-of-your-own) does what they would.
- **Not there:** the arguments `numeric_only`, `min_count`, `interpolation` (`g.agg("quantile", q=0.3, method="lower")`)
  and `dropna` of `nunique` (`skipna=False` counts a missing string); `groups`, `indices`, `get_group`, `len(g)` and the
  iteration over the groups (`g.grouping` has the labels and the keys); `skew`, `cumsum`, `head`, `shift` and their
  like, which `aggregate` partly has; a column as an attribute (`g.x`), or several as an `Index` (`g[list(columns)]`).
  The options of a reduction are keywords: `g.std(ddof=0)`.
- **`sum`, `any` and `all` of strings are refused**; pandas concatenates them, and an empty string is false.
- **A keyword of `agg` goes to the functions that take it.** `g.agg({"x": "std", "y": "sum"}, ddof=0)` computes the
  `std` with `ddof=0` and the `sum` without it (pandas hands the keywords of a dict to none of its functions); a keyword
  that none of the functions takes is a `TypeError`, named by the functions as written (`sum takes no argument 'ddof'`),
  and so is one a single function does not take (`g.sum(ddof=0)`).
- **No `idxmax`/`idxmin`.** `npg.argmax` answers the position in the array, not the label of the index.
- **Unused categories are no groups**, and `as_index=False` is not there: `result.reset_index()` does it.
- **A key is a name or the keys themselves.** A callable or a dict (pandas applies them to the labels of the index)
  and a `pd.Grouper` are refused, and `groupby` has no `level=`: `data.index.map(func)` hands such keys over, and a
  level is named as a key. A list is always several keys, where pandas reads a list as long as the rows as one key of
  values unless all of them are columns: `[values]` passes them as one key.
- **A column handed as a `Series` stays a value**: `npg.groupby(df, df["key"])` aggregates `key` as well, where pandas
  drops it. To group by a column of the frame, pass its name.
- **Objects that do not compare are not sorted.** Keys without an order are refused unless `sort=False`: an `object`
  column of mixed kinds (`1` and `"1"`), where pandas puts the numbers before the strings, and tuples or a `MultiIndex`
  with a missing item beside strings (`(2, "B")` and `(2, nan)`), where pandas puts the missing item last. With
  `sort=False` the groups are the ones of pandas.
- **Integer keys stay integers** where a `Series` key lacks a label of the data; pandas makes floats of them, and one
  key of two beyond 2**53. With `dropna=False` the index is of dtype `object`, the nan beside the integers.
- **The columns are named by their labels.** A frame with `MultiIndex` columns is refused (flatten them:
  `df.columns = df.columns.to_flat_index()`), and a column named by a date is not found by its string. Several columns
  of one name are aggregated each, but a named result of one of them is refused.

## Functions of your own

`g.grouping` has what `aggregate` needs: `group_idx`, the label of every row, and `size`, the number of the labels. They
are not the positions of the groups: a label may have no row, the rows of a missing key have one as well, and with
`sort=False` the groups have another order. `select` picks the groups out of a result by label, in the order of `keys`:

```python
labels = g.grouping
by_label = npg.aggregate(labels.group_idx, df["value"].to_numpy(), func=np.ptp, size=labels.size)
pd.Series(labels.select(by_label), index=labels.keys[0])
```

`by_label[labels.group_idx]` has the result of its group for every row, as `transform` does; a row of a missing key has
the one of such rows, where pandas has a nan.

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
