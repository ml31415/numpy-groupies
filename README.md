# numpy-groupies

[![CI](https://img.shields.io/github/actions/workflow/status/ml31415/numpy-groupies/ci.yaml?branch=master&logo=github&style=flat)](https://github.com/ml31415/numpy-groupies/actions)
[![PyPI](https://img.shields.io/pypi/v/numpy-groupies.svg?style=flat)](https://pypi.org/project/numpy-groupies/)
[![Conda-forge](https://img.shields.io/conda/vn/conda-forge/numpy_groupies.svg?style=flat)](https://anaconda.org/conda-forge/numpy_groupies)
[![Python versions](https://img.shields.io/pypi/pyversions/numpy-groupies.svg?style=flat)](https://pypi.org/project/numpy-groupies/)
[![Downloads](https://img.shields.io/pypi/dm/numpy-groupies.svg?style=flat)](https://pypi.org/project/numpy-groupies/)

**Fast group-by aggregation on plain NumPy arrays.**
Give it values and a group label for each value, get back one result per group — sum, mean, std, median, min/max, argmax, cumulative sums, custom functions and more. No DataFrame required, with an optional [Numba](https://numba.pydata.org/) backend for speed.

```python
import numpy as np
import numpy_groupies as npg

group_idx = np.array([3, 0, 0, 1, 0, 3, 5, 5, 0, 4])
a = np.array([13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7])

npg.aggregate(group_idx, a, func="sum", fill_value=0)
# array([10. , -8.2,  0. , 26.6, 53.7, 92.1])
#  group:  0     1    2     3     4     5
```

Group 2 never occurs in `group_idx`, so its slot is filled with `fill_value`.

![Diagram of aggregate: values are collected by group label and reduced](https://github.com/ml31415/numpy-groupies/raw/master/docs/diagrams/aggregate.png)

**Contents:**
[Why numpy-groupies?](#why-numpy-groupies) ·
[Installation](#installation) ·
[Quickstart](#quickstart) ·
[Input forms](#input-forms) ·
[Functions](#functions) ·
[Helper tools](#helper-tools) ·
[Implementations](#implementations) ·
[Performance](#performance) ·
[Development](#development)

## Why numpy-groupies?

- **Fast.** With Numba installed, `aggregate` is the fastest group-by aggregation for plain NumPy arrays in every function we measure. See [Performance](#performance).
- **One call, many functions.** The usual reductions plus `median`, `quantile`/`percentile`, `skew`/`kurt`, `sort` (ascending or descending), `topk` (the k largest values of each group), `mode` (the most frequent value of each group), `trapezoid`, the cumulative `cumsum`/`cumprod`/`cummin`/`cummax`, `argmin`/`argmax`, `array` (collect the members of each group) and any custom callable. Every reduction has a `nan…` variant - the `topk` and the `mode` have none, their missing values are in no selection.
- **Array in, array out.** Plain NumPy arrays, no DataFrame and no index. The result is an array indexed by group label, with empty groups filled with the value you choose. Multi-dimensional output (N-D binning) and aggregation along an `axis` are built in.
- **Usable inside your own jitted code.** Every Numba kernel is `@njit`-callable, so group statistics can sit inside your own compiled loops.
- **Numerically careful.** Integer sums, running sums and variances accumulate in a dtype wide enough not to wrap around (the ladder widens with the number of the rows of the call, skipped rows included, to 32, then 64 bits, and never across the sign), products and squared sums land in the wide accumulator of the input's own sign (`int64` signed, `uint64` unsigned - `int64` and `uint64` input wrap like numpy's own), NaN handling follows NumPy, and complex and `float16` input are supported. The pure-Python implementation accumulates in Python numbers, which do not wrap: the sums and products of values at the end of the ladder are exact there where the NumPy and the Numba implementation wrap like numpy's own.
- **Light on dependencies.** NumPy is the only requirement; Numba is optional and only makes things faster. A pure-Python implementation is included as a fallback.

## Installation

```sh
pip install numpy_groupies            # NumPy implementation
pip install "numpy_groupies[fast]"    # + Numba for the fastest implementation
conda install -c conda-forge numpy_groupies
```

NumPy is the only declared dependency. Numba is optional and only the fastest implementation needs it; the pure-Python implementation runs without Numba but still imports NumPy (see [Implementations](#implementations)).

## Quickstart

**Counting, and other reductions.** The default function is `sum`; pass a scalar to count items per group (this is what `np.bincount` does under the hood in the NumPy implementation). Labels must be non-negative integers; `skip_negative_idx=True` skips the rows of a negative one instead of refusing it - the row is in no group. For strings or other objects, map them first with `np.unique(labels, return_inverse=True)` and pass the inverse as `group_idx`. `a` are the values that you want to run your reductions on.

```python
npg.aggregate(group_idx, 1)  # items per group
npg.aggregate(group_idx, a, func="mean")  # nan for the empty group 2
npg.aggregate(group_idx, a, func="mean", fill_value=-1)
```

**Ignoring NaNs.** Every common reduction has a `nan…` variant, as in NumPy.

```python
group_idx = np.array([0, 0, 0, 1, 1, 2])
a = np.array([1.0, 2.0, np.nan, 4.0, np.nan, np.nan])

npg.aggregate(group_idx, a, func="nanmean")  # array([1.5, 4. , nan])
npg.aggregate(group_idx, a, func="nanvar")  # array([0.25, 0.  , nan])
npg.aggregate(group_idx, a, func="var")  # array([nan, nan, nan])  (plain var propagates NaN)
```

**Cumulative functions** don't reduce; the output has the same length as the input.

```python
npg.aggregate(np.array([0, 1, 0, 1, 0]), np.array([1, 2, 3, 4, 5]), func="cumsum")
# array([1, 2, 4, 6, 9])
```

**Custom functions.** Any callable works. Non-numeric output needs `dtype=object` (which no named function but `array` answers in), and since the default fill value of a custom function cannot be guessed, give one explicitly. Use the NumPy implementation for this: Numba can only compile numeric functions, so with Numba installed the plain `aggregate` fails on the string example below — and it compiles *functions*, so a callable object (a `functools.partial`, a dataclass with `__call__`) is for the NumPy implementation as well.

```python
import numpy_groupies.npg_numpy as npg

group_idx = np.array([1, 0, 1, 4, 1])
a = np.array([12.0, 3.2, -15, 88, 12.9])
npg.aggregate(group_idx, a, func=lambda x: " or ".join(map(str, x)), fill_value="", dtype=object)
# array(['3.2', '12.0 or -15.0 or 12.9', '', '', '88.0'], dtype=object)
```

**Integration into own jitted functions.** Every kernel is `@njit`-callable, so group statistics can sit inside a compiled loop of your own. The Numba module carries the kernels as its attributes — they are the one thing jitted code can reach, since Numba cannot reach the attributes of a Python object:

```python
import numba as nb
import numpy as np
import numpy_groupies.npg_numba as npg

@nb.njit
def zscore(group_idx, a):
    mean = npg.mean(group_idx, a)
    std = npg.std(group_idx, a)
    scale = np.where(std > 0, std, 1.0)
    return (a - mean[group_idx]) / scale[group_idx]
```

The same call from Python reaches the same compiled code — the same arguments, the same result, only no jitted caller around it. Called from Python a kernel takes the threads of the machine where that pays, like `aggregate()`; inside jitted code it runs on the thread of its caller:

```python
npg.mean(group_idx, a)              # the mean of every group
npg.std(group_idx, a, ddof=1)       # the argument the function has of its own, by its own name
```

A kernel is a lean thing: it takes flat 1-D input with integer indices and runs none of the validation and dtype resolution of `aggregate()` — the narrow integer sum always widens to `int64`, and `dtype`/`order`/`axis`/`out` are not its business. `aggregate()` — `npg.aggregate` of the Numba module, or `npg.aggregate` of the package once Numba is installed — is the one that knows all of that.

**Multi-dimensional output.** Give `group_idx` one row per output dimension — here, 1000 values binned into a 15×15×15 cube:

```python
group_idx = np.random.randint(0, 15, size=(3, 1000))
a = np.random.random(1000)
cube = npg.aggregate(group_idx, a, func="sum", size=(15, 15, 15), order="F")
cube.shape  # (15, 15, 15)
np.isfortran(cube)  # True
```

**Aggregating along an axis** of an N-D array: the groups run along `axis`, everything else is carried along.

```python
a = np.array([[99, 2, 11, 14, 20], [33, 76, 12, 100, 71], [67, 10, -8, 1, 9]])
group_idx = np.array([3, 3, 7, 0, 0])  # one label per column

npg.aggregate(group_idx, a, axis=1)
# array([[ 34,   0,   0, 101,   0,   0,   0,  11],
#        [171,   0,   0, 109,   0,   0,   0,  12],
#        [ 10,   0,   0,  77,   0,   0,   0,  -8]])
```

**Coming from pandas?** These are equivalent:

```python
import pandas as pd

group_idx = np.array([3, 0, 0, 1, 0, 3, 5, 5, 0, 4])
a = np.array([13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7])

npg.aggregate(group_idx, a, func="sum", fill_value=0)
# array([ 10. ,  -8.2,   0. ,  26.6,  53.7,  92.1])
pd.Series(a).groupby(group_idx).sum().reindex(range(group_idx.max() + 1), fill_value=0).to_numpy()
# array([ 10. ,  -8.2,   0. ,  26.6,  53.7,  92.1])
```

## Named columns, pandas and polars

`npg.groupby` groups named columns by their keys - a mapping of arrays, or a `DataFrame` or `Series` of pandas or polars, which then answers an object of the same library:

```python
npg.groupby(df, "key")["value"].mean()
df.npg.groupby(["key", "day"])[["x", "y"]].sum()
npg.groupby({"key": keys, "x": x}, "key").sum()   # no pandas needed
```

pandas and polars are no dependencies and are not imported by the package itself. [docs/pandas.md](https://github.com/ml31415/numpy-groupies/blob/master/docs/pandas.md) says what is there and where the answers differ from the ones of pandas.

## Input forms

`aggregate(group_idx, a, func="sum", size=None, fill_value=DEFAULT, order="C", dtype=None, axis=None, ddof=0, ...)` accepts five combinations of input shapes:

| Form | `group_idx`                          | `a`        | `axis`  | Output                                          |
| :--: | ------------------------------------ | ---------- | ------- | ----------------------------------------------- |
|  1   | 1-D, length *n*                      | 1-D, len *n* | —     | 1-D, one value per group                        |
|  2   | 1-D                                  | scalar     | —       | like form 1, scalar broadcast (e.g. counting)   |
|  3   | 1-D, length `a.shape[axis]` (or broadcastable to `a.shape`) | N-D | required | `a`'s shape with `axis` replaced by the groups |
|  4   | 2-D, shape *(d, n)*                  | 1-D, len *n* | —     | *d*-dimensional; `group_idx[:, i]` is the position of `a[i]` |
|  5   | 2-D                                  | scalar     | —       | like form 4, scalar broadcast                   |

![Diagram of the five input forms](https://github.com/ml31415/numpy-groupies/raw/master/docs/diagrams/aggregate_dims.png)

Output size defaults to `max(group_idx) + 1` per dimension; pass `size=` to fix it. Without an `axis`, a `group_idx` deeper than two dimensions names no group and is refused; `axis` beside a 2-D `group_idx` is form 3 rather than a deeper form 4: the rows are then broadcast labels, and the answer keeps the shape of `a` beside `axis`. Full parameter descriptions, plus notes on memory layout and performance, are in the [reference](https://github.com/ml31415/numpy-groupies/blob/master/docs/functions.md).

## Functions

`func` can be a name, a NumPy function or builtin (`np.max`, `max`, `len`, …), or any callable. Optimised built-ins:

| Category                        | Functions |
| ------------------------------- | --------- |
| Reductions                      | `sum` `prod` `mean` `median` `quantile` `percentile` `var` `std` `skew` `kurt` `min` `max` `first` `last` `len` `nunique` `sumofsquares` `trapezoid` |
| Index of extremes               | `argmin` `argmax` |
| Boolean                         | `all` `any` `allnan` `anynan` |
| NaN-skipping variants           | `nansum` `nanmean` `nanvar` `nanmax` … — a `nan` prefix on every reduction above except `allnan`/`anynan` |
| Cumulative (size of input)      | `cumsum` `cumprod` `cummin` `cummax` |
| Sorting (size of input)         | `sort` (`reverse=True` for descending) |
| Collect group members           | `array` |

Not every implementation supports every function — the [function reference](https://github.com/ml31415/numpy-groupies/blob/master/docs/functions.md) has the exact semantics, default fill values, complex-number behaviour and a function × implementation matrix. The rules that hold across all functions and implementations (dtypes, fill values, dates, refusals) and the decisions behind them are collected in [docs/rules.md](https://github.com/ml31415/numpy-groupies/blob/master/docs/rules.md).

Every function is also a name of its own, with the function in the name instead of in the `func` argument. The name takes the arguments of its function — the `ddof` of the variance, the `q` of the quantile, the `dx` of the trapezoid, the `reverse` of the sort, the `k` and the `largest` of the topk — and the rest like `aggregate` itself:

```python
npg.mean(group_idx, a)              # the best implementation available
npg.quantile(group_idx, a, q=0.9)   # the same as func="quantile", q=0.9
```

The same names are the attributes of the module of every implementation, so an implementation can be chosen and used the same way:

```python
import numpy_groupies.npg_numpy as npg
npg.mean(group_idx, a)              # the numpy implementation
```

The Numba module carries the kernels there, and a kernel is a leaner thing than the aggregate of the module (see [above](#quickstart)).

## Helper tools

`uaggregate(group_idx, a, ...)` takes the same arguments as `aggregate` but broadcasts the result back to the size of `a`, so every element carries the result of its own group — `aggregate(...)[group_idx]` in one call:

```python
group_idx = np.array([3, 0, 0, 1, 0, 3, 5, 5, 0, 4])
a = np.array([13.2, 3.5, 3.5, -8.2, 3.0, 13.4, 99.2, -7.1, 0.0, 53.7])

npg.uaggregate(group_idx, a, func="mean")
# array([13.3 ,  2.5 ,  2.5 , -8.2 ,  2.5 , 13.3 , 46.05, 46.05,  2.5 , 53.7 ])

a - npg.uaggregate(group_idx, a, func="mean")  # demean within each group
```

The rest of the exports are small and situational: `unpack` (broadcast a per-group result back) and `unpack_into` (the same, into a preallocated array — Numba only), `step_count` and `step_indices` (runs of equal labels), `multi_arange`, and the labelling of the values and of the group indices: `to_labels` (the labels of the strings, the floats, the dates, the objects of a pandas column — counted as `pandas.factorize` counts them, and reachable under that name as well), `relabel_dense` and `relabel_masked` (close gaps in sparse labels), `label_contiguous` (the labels of the contiguous blocks of equal values; the former names `label_contiguous_1d`, `relabel_groups_unique` and `relabel_groups_masked` are kept), `combine_labels` (several label vectors into one) and `label_periods` (the periods of a calendar); `default_fill_value` and `purge_cache` (remove the cached compiles of the Numba backend, see below). All of them are described in the [reference](https://github.com/ml31415/numpy-groupies/blob/master/docs/functions.md#helper-functions).

### The cache of the compiled kernels

The Numba backend compiles its kernels on the first call and caches them on the disk, so that the next process starts without compiling them again. The cache lives in `$NUMBA_CACHE_DIR` if that variable is set and in `~/.cache/numba/numpy_groupies` otherwise — *not* next to the source, where the cache of Numba would put it: Numba never cleans its cache up, and the cache of an installed package would sit in the installation directory, survive the uninstallation and leave a broken installation behind ([numba #9312](https://github.com/numba/numba/issues/9312)).

The names of the cached kernels carry their identity: the source of the kernel and everything Numba compiles into it — the helpers it calls, the classes of its states, the constants it reads — the minor version of Numpy, the version of Numba and the settings of Numba that change the machine code. A kernel whose identity changed is compiled anew; Numba alone would serve the old machine code of a kernel whose helper changed. The compiles of different identities — of two settings of Numba, say — are kept beside each other, and each is removed a week after their last use (`NUMPY_GROUPIES_CACHE_MAX_UNUSED_DAYS` sets the days, 0 keeps them for good). The names carry a cache revision of the package as well, which goes up when the files of the versions before are to be cleaned up; Numba would leave those behind for good. The package removes them itself: the first import of a new revision sweeps the files of the older ones out of the directory.

`npg.purge_cache()` removes the cache of the package — both the directory above and the leftovers of the versions that cached next to their source — and returns the number of the files it removed. It takes no lock, so purge with no other process of the package running:

```python
npg.purge_cache()   # the compiled kernels are gone, the next call compiles them anew
```

## Implementations

`from numpy_groupies import aggregate` picks the best available implementation: **numba** if installed, otherwise **numpy**. Every implementation is a module of its own, and it is called through its `aggregate` — its functions are its attributes as well:

```python
import numpy_groupies.npg_numba as npg   # numba
import numpy_groupies.npg_numpy as npg   # numpy
import numpy_groupies.npg_purepy as npg  # pure python

npg.aggregate(group_idx, a, func="mean")  # the aggregate of that implementation
npg.mean(group_idx, a)                    # one of its functions
```

In the Numba module, the functions are the kernels — the compiled drivers, which are leaner than the aggregate of the module and are the ones jitted code can reach.

The names the package has always carried name the same implementations directly: `aggregate_np` is the aggregate of the numpy implementation, `aggregate_nb` the one of the numba implementation (`None` where numba is not installed) and `aggregate_py` the one of the pure python implementation.

```python
from numpy_groupies import aggregate_nb as aggregate  # numba
from numpy_groupies import aggregate_np as aggregate  # numpy
from numpy_groupies import aggregate_py as aggregate  # pure python
```

The modules had their names before as well, and the package still carries them: `aggregate_numpy` is `npg_numpy`, `aggregate_numba` is `npg_numba` and `aggregate_purepy` is `npg_purepy`.

```python
from numpy_groupies import aggregate_numpy as npg  # the same as npg_numpy
```

All implementations share the calling syntax, support every function and produce the same results up to floating-point error. An input or an argument an implementation does not take raises `NotImplementedError` - `out=` outside the Numba implementation, and temporal values, `axis` and labels of more dimensions in the pure Python one. The pure Python implementation answers a list of Python numbers, with a `dtype` the ones of its kind (`int` for `int64`, `float` for `float32`), not its width.

| Implementation | Needs        | Notes |
| -------------- | ------------ | ----- |
| **numba**      | numpy, numba | Fastest. Default if numba is installed. |
| **numpy**      | numpy        | Based on `np.bincount` and indexing tricks. Default without numba. |
| **pure python** | numpy        | Plain Python loops, no Numba. Very slow; useful as a fallback or for porting. |
| numpy ufunc    | numpy        | For benchmarking only: built on `ufunc.at` (`np.add.at`, …), in `numpy_groupies.benchmarks`. Incomplete. |
| pandas         | numpy, pandas | For benchmarking only: wraps `groupby` (in `numpy_groupies.benchmarks`) and answers what the package answers - a group that holds a NaN with the NaN in the plain functions, without the NaNs in the `nan` ones. |
| polars         | numpy, polars | For benchmarking only: wraps `group_by` (in `numpy_groupies.benchmarks`). |

> **Gotchas:** with Numba installed, custom callables must be Numba-compilable (numeric code). For the cases that are not, call the NumPy implementation: `import numpy_groupies.npg_numpy as npg`, then `npg.aggregate(group_idx, a, func=my_callable)`.

## Performance

Best of ten passes, every cell measured ten times in a row and the fastest of the ten counts, in milliseconds, for 500,000 values in 1,000 groups (lower is better):

| function        |   numpy |   numba | numbagg |  polars |  pandas |
| --------------- | ------: | ------: | ------: | ------: | ------: |
| `sum`           |   0.901 |   0.269 |    ---- |   2.247 |   6.540 |
| `sumofsquares`  |   1.008 |   0.199 |    ---- |   2.275 |   6.798 |
| `min`           |   1.665 |   0.280 |    ---- |   2.169 |   6.245 |
| `max`           |   1.649 |   0.299 |    ---- |   2.632 |   6.364 |
| `nunique`       |  14.524 |   2.622 |    ---- |   8.035 |  36.365 |
| `mean`          |   1.485 |   0.410 |    ---- |   2.186 |   7.188 |
| `median`        |  12.521 |   1.568 |    ---- |   3.214 |  13.974 |
| `quantile`      |  14.319 |   1.586 |    ---- |   3.252 |  22.457 |
| `mode`          |  25.836 |   2.911 |    ---- |   7.814 | 148.988 |
| `std`           |   3.047 |   0.469 |    ---- |   2.213 |   7.552 |
| `skew`          |   7.908 |   1.114 |    ---- |   2.857 |   7.871 |
| `kurt`          |   7.728 |   1.087 |    ---- |   2.903 |   9.003 |
| `sort`          |  69.728 |   5.291 |    ---- |   7.998 | 143.098 |
| `topk`          |  12.865 |   1.542 |    ---- |   9.635 |  78.457 |
| `array`         |   5.954 |   2.000 |    ---- |   6.431 |  12.257 |
| `nansum`        |   4.098 |   0.223 |   1.739 |   3.933 |   7.341 |
| `nanmean`       |   4.563 |   0.626 |   1.765 |   4.143 |   7.912 |
| `nanstd`        |   5.998 |   0.836 |   1.919 |   3.960 |   8.344 |
| `cumsum`        |  14.297 |   0.517 |    ---- |   7.029 |   6.941 |
| custom callable | 109.971 |   3.225 |    ---- |  76.413 |  18.719 |

The complete table and the benchmark setup are in [docs/benchmarks.md](https://github.com/ml31415/numpy-groupies/blob/master/docs/benchmarks.md). To run it yourself, from the repository root — `--help` explains which columns to ask for:

```sh
python -m numpy_groupies.benchmarks --numbagg --pandas --polars
```

Which calls take the parallel path, and with how many threads, is decided by a cost model that knows the cache and the cores of the machine it runs on — `python -m numpy_groupies.benchmarks.mt` measures the parallel paths against the sequential ones and shows where the machine disagrees with the model.

The `numpy` and `numba` columns above are not the whole story: NumPy 1.25 brought major [speed improvements to ufuncs](https://numpy.org/doc/stable/release/1.25.0-notes.html), which narrowed the gap between the NumPy and Numba implementations considerably. The authors hope that `ufunc.at` or an equivalent in NumPy or SciPy will eventually become fast enough to make this package redundant.

## Development

```sh
git clone https://github.com/ml31415/numpy-groupies
cd numpy-groupies
pip install -e ".[dev]"     # pytest, numba, pandas
pytest
```

The repository uses [pre-commit](https://pre-commit.com/) (`pre-commit install`). Release notes are on the [releases page](https://github.com/ml31415/numpy-groupies/releases).

## License

BSD 2-Clause — see [LICENSE.txt](LICENSE.txt).
