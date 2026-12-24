# aggregate: reference

Full reference for `numpy_groupies.aggregate`. For an introduction see the [README](../README.md). The other exports of
the package are small tools around `aggregate`, collected under [Helper functions](#helper-functions).

**Contents:**
[Signature and parameters](#signature-and-parameters) ·
[Input forms in detail](#input-forms-in-detail) ·
[Available functions](#available-functions) ·
[Function × implementation matrix](#function--implementation-matrix) ·
[Fill values](#fill-values) ·
[Temporal values](#temporal-values) ·
[Complex values](#complex-values) ·
[Strings](#strings) ·
[Object columns](#object-columns) ·
[Helper functions](#helper-functions) ·
[More examples](#more-examples)

## Signature and parameters

```python
aggregate(group_idx, a, func="sum", size=None, fill_value=DEFAULT_FILL_VALUE,
          order="C", dtype=None, axis=None, out=None, skip_negative_idx=False, **kwargs)
```

`kwargs` are the arguments of the function itself, the rows from `ddof` on below.

| Parameter    | Description |
| ------------ | ----------- |
| `group_idx`  | Array of non-negative integers used as labels to group the values in `a` (a negative one only with `skip_negative_idx=True`, which skips its row). Normally 1-D with the same length as `a`. It may also be 2-D (or nested sequences convertible to 2-D): then the size of the 0th dimension is the number of output dimensions, and `group_idx[i, j]` is the index into the *i*-th output dimension for `a[j]`. Nothing deeper than that names a group without an `axis`. |
| `a`          | Array of values to aggregate. Normally 1-D; can be a scalar in some cases (see [forms](#input-forms-in-detail)). |
| `func`       | Aggregation function. Default `'sum'`. A name from [Available functions](#available-functions), an alias, a NumPy function or builtin (`np.max`, `max`, `len`, …), or any callable. The aliases are defined in `registry.py`. A NumPy function among them (`np.argmax`, `np.nanmean`, …) is the function of the package it names in every implementation - the pure Python one takes it of the NumPy the caller has. Any other callable the NumPy and the pure Python implementation call as they are given it; the Numba one compiles its `func` into its loop over the groups and calls a function compiled with `numba.njit` there as it is, while a callable *object* (a `functools.partial`, a class instance with a `__call__`, a NumPy function the package does not name, like `np.ptp`) is no function to a compiler, so the Numba implementation hands the call to the NumPy implementation, as it does a function it fails to compile for the values and a compiled function its loop cannot call (a parallel one, one of object mode, one whose signature does not fit the values, dates and strings) and a call whose result its loop cannot store (no number or flag, `dtype=object`, a date, duration or string dtype, `float16`, an integer result in an integer dtype with values its own dtype does not hold, like `int64` results in `uint64`; in a narrower integer dtype, like `int32`, the loop computes in the dtype of the results and checks the range after it). The results of a callable decide the dtype of the answer, strings by the rules of `first` of strings, dates and durations by the rules of `first` of them: [conventions.md](conventions.md#custom-callables). A `dtype=` asked for is one of the kind of the results, refused as `first` refuses it once the callable has run (in the Numba implementation by the type it infers, before its loop): strings take strings at least as wide as the longest result (no dtype of numbers, flags, dates, durations or bytes), dates and durations their own dtype alone (no other kind or unit), numbers and flags no string, bytes, date or duration dtype, floats and complex numbers no integer dtype, complex numbers no real one and numbers no `bool`, which is the dtype of flags alone; flags and integers take any dtype of numbers, an integer one holding every result (`OutOfRangeError`), a narrower float one rounded once; `dtype=object` takes any result. Where no group has a value, the Numba implementation takes the type numba infers for the values and does not run the callable: `lambda x: x[0]` of no integers gives integers there, `float64` in NumPy. |
| `size`       | Shape of the output. `None` means: the maximum of `group_idx` (plus one) determines the size. For multi-dimensional output, give the size of every dimension (or `None`). A size is an integer, as a shape of NumPy is: a float, also a whole one (`3.0`, `(3.0, 2)`), and a flag are a `TypeError`. |
| `fill_value` | Value for the groups that never occur in `group_idx`. By default chosen per function, see [Fill values](#fill-values); `DEFAULT_FILL_VALUE` stands for that default, and `None` is a fill of its own for the object answer of `array` only. A fill is one value - a sequence is a `TypeError`, except for `array`, `sort` and `topk` - and is decided by its value: `3.0` among integers is `3`, `3+0j` among real values `3.0`. A fill is never cut. Without `dtype` the answer widens for a fill it does not hold, and is computed in the widened dtype: a fraction or a `nan` takes integers to `float64`, `300` among `int8` to `int32`, `-1` among `uint8` to `int32`, `1e300` among `float32` to `float64`, while a float that merely rounds stays (`0.1` in `float16`). With `dtype` nothing widens: a number out of its range raises an `OutOfRangeError` (`300` for `int8`), one it holds only with a loss a `LossyConversionError` (`3.5` or a `nan` for an integer dtype); both are a `DtypeValueError`, which is a `ValueError`, and an `OutOfRangeError` is an `OverflowError` as well. A fill of another kind (a string among numbers, an imaginary part among real values) raises a `TypeError`, a number beyond `float64` an `OutOfRangeError`, with or without `dtype`. The flags, the positions and the counts answer in a dtype of their own that no fill widens: the positions and the counts take a whole number (`3.0`, not `3.5`), the flags `True`, `False`, `1`, `0`, `1.0` or `0.0`. The fill is checked before the input, in every implementation. The rules: [conventions.md](conventions.md#fill-values). |
| `order`      | `'C'` (default) or `'F'`. Memory layout of multi-dimensional output. Hardly affects the speed of `aggregate`, but may matter for your downstream use of the result. |
| `dtype`      | Output dtype. `None` derives it from `a`, `func` and `fill_value`: the sums and the running sums widen with the number of the rows of the call, skipped rows included, in steps of 32, then 64 bits, never across the sign (a sum of flags is an integer, never `bool`); the products and squared sums accumulate in `int64` or `uint64` by the sign of the input; the functions that hand out values of the group (`min`, `max`, `sort`, `cummin`, `cummax`, `topk`, `mode`, `first`, `last`) keep the dtype of the values; each widens for a `fill_value` it does not hold. `int64` and `uint64` input wrap as in numpy, except in the pure Python implementation. A `dtype` of another kind than the answer is a `TypeError` before anything is computed: positions and counts take an integer dtype, `bool` is for flags alone (the result of `all`, `any`, …, and flags handed out: `first` of flags takes it, `first` of integers and `sum` of flags refuse it), dates and durations keep the dtype of the values, strings take a dtype of strings, and `dtype=object` is for `array` and custom functions only; `sort` and `topk` take no `dtype`. A `dtype` of a non-native byte order (`">f8"` on a little-endian machine) is a `ValueError` before anything is computed: cast the answer (`result.astype(">f8")`). A float answer takes no integer `dtype` (`mean`, `median`, `var`, … of integers included): cast the values before the call or the answer after it. A wider `dtype` is computed in from the start (`sum` of `int8` in `int64`, real values in a complex dtype); a narrower integer one is checked on the answer: `sum` of `[100, 100, 100]` in `int8` raises an `OutOfRangeError`, of `[1, 2, 3]` it is `6`. The pure Python implementation takes the Python number types alone (below). The rules: [conventions.md](conventions.md#the-dtype-of-the-result). |
| `axis`       | Aggregate along one axis of a multi-dimensional `a`. See form 3 below. Not supported by the pure Python implementation. |
| `skip_negative_idx` | What a negative label in `group_idx` does: refused with a `ValueError` by default (`False`), its row skipped with `True` - the row is in no group, as if it had never been there, for every function alike. The one exception is the derived dtype of a sum, which counts the rows of the call, skipped ones included: it is derived from the arguments and reads no label, so the same data with the skipped rows removed by hand may sum into a narrower dtype. A missing key, not a missing value: `nan` in `a` is the business of the `nan` functions. With `size=None` the largest label that is not negative sets the size, and no group is left where every label is negative; the functions that answer per row (`cumsum`, `sort`, …) give a skipped row the `fill_value` (the `sort`, which fills no hole of its own, a zero, an empty string or a `NaT` by default - its ticks are the `.view("i8")` of the answer, since it takes no `dtype`; the running functions of dates or durations, `cumsum`, `cummax` and the others, read the fill as a value of the input), and the positions of `argmax`/`argmin` stay the ones of the input. With a row of labels per output dimension, a row is skipped where any of its labels is negative. The Numba implementation skips the rows in its loops, the NumPy one takes them out of the call first. Unsigned labels have nothing to skip. |
| `out`        | An array the result is copied into, which has to match its shape and its dtype - the dtype of the answer, a wider one where the `fill_value` widened it (`float64` for a fraction among integers). Only the Numba implementation supports it, for a named function; the others, and the Numba one for a callable, raise `NotImplementedError`. |
| `ddof`       | Delta degrees of freedom for `var` and `std`; the divisor is `N - ddof`. Default 0. |
| `dx`         | Sample spacing for `trapezoid`. Default 1.0. |
| `reverse`    | Only for `sort`: sort descending instead of ascending. |
| `k`          | Only for `topk`: how many values of every group to keep. Default 5. |
| `largest`    | Only for `topk`: keep the largest values of every group (`True`, the default) or the smallest ones (`False`). |

A keyword that is no parameter of `aggregate` and no argument of the function is a `TypeError` in every implementation
(`sum takes no argument 'fill_valeu'`); a custom callable takes none, it is called with the values of a group alone.

A `fill_value` a `dtype` does not hold, and a `dtype` of another kind than the answer, are refused rather than silently
coerced - by the same exception in the same words in every implementation.

The pure Python implementation answers a list of Python numbers, and its `dtype` takes the Python number types alone -
`bool`, `int`, `float` or `complex`, with NumPy or without it. The answer holds the numbers of that type, and a group
without a value takes the default fill of that kind, as in the other implementations: `sum` of `[1, 2]` with
`dtype=float` is `[3.0]`. A float answer takes no `dtype=int` here either, and a fill is checked against the type as in
the other implementations. Any other `dtype` - one of NumPy in any spelling (`np.float32`, `np.dtype("f8")`, `"int64"`),
`object` or `str` - is a `TypeError`: Python numbers have no width, and the arithmetic runs in exact Python numbers -
cast the answer after the call where a width is wanted. Without `dtype` the answer holds the Python numbers of the kind
of the answer - `float` for `float32` values, also in the sequences of `array` and `topk`. It takes the input forms 1
and 2 alone: no `axis`, no labels of two dimensions, no sequence of sizes, and no NumPy array as the size (a
`TypeError`; a NumPy integer is taken). Where no group has a result, a custom
callable is asked for its result of an empty list, where the other implementations ask it for no values of the dtype of
the values: `lambda x: np.sum(x)` of integers fills with a nan here, with `0` there. Without NumPy installed, a fill
widens the kind of the results of a custom callable also where NumPy refuses it (a complex fill of integers). The real
numbers of a list holding a complex number are read as complex numbers, as in every implementation.

### The function in the name

Every function has a name of its own, with the function in the name instead of in the `func` argument. The name takes
the arguments of its function - the `ddof` of the variance, the `q` of the quantile, the `dx` of the trapezoid, the
`reverse` of the sort, the `k` and the `largest` of the topk - and the rest like `aggregate` itself:

```python
npg.mean(group_idx, a)                       # the best implementation available
npg.quantile(group_idx, a, q=0.9)            # the same as func="quantile", q=0.9
```

The same names are the attributes of the module of every implementation, so an implementation can be chosen and used the
same way:

```python
import numpy_groupies.npg_numpy as npg
npg.mean(group_idx, a)                       # the numpy implementation
```

The kernels of the Numba implementation - the compiled functions behind them, callable from jitted code and from
python - are the attributes of its module, `numpy_groupies.npg_numba`, which is the one place jitted code can reach them
(numba cannot reach the attributes of a python object):

```python
import numba as nb
import numpy_groupies.npg_numba as npg

@nb.njit
def zscore(group_idx, a):
    mean = npg.mean(group_idx, a)
    std = npg.std(group_idx, a)
    scale = np.where(std > 0, std, 1.0)
    return (a - mean[group_idx]) / scale[group_idx]
```

Calling a kernel from python is the very same call - the same arguments, the same compiled code, only no jitted caller
around it. A python call takes the threads of the machine where that pays, as `aggregate()` does; inside jitted code a
kernel runs on the thread of its caller:

```python
npg.mean(group_idx, a)          # the mean of every group
npg.var(group_idx, a, ddof=1)   # the argument the function has of its own, by its own name
npg.array(group_idx, a)         # a list of the arrays of the groups
```

What the kernels gain by being lean they pay back in rules they do not question: they take two flat 1-D arrays of one
length, of integer indices and of numeric values, the narrow integer sum always widens to `int64`, and `dtype`, `axis`,
`order` and `out` are not their business. `aggregate()` is the entry point that knows all of that - a multidimensional
`group_idx` is form 4 below rather than an error, and a scalar `a` is repeated over every label.
The dtype of a kernel's result is fixed when it is compiled, before the number of the rows is known, so a sum of three
`int8` values is `int64` from Python as from jitted code, where `aggregate()` widens it by the rows to `int32`.

An input a kernel cannot take is refused before its driver runs: from jitted code with a `TypingError`, from Python with
a `ValueError` (a `TypeError` for labels that are not integers). A python call of a kernel checks its `fill_value` as
`aggregate()` without `dtype` does. Compiled code knows the type of the fill and not its value: a float fill of integers
answers `float64`, `5.0` included; an integer fill, and a `float64` fill of `float32` values, keep the dtype of the
answer and raise an `OutOfRangeError` when the call runs where the answer cannot hold them (`300` among `int8`); a fill
of a type the answer holds no value of is refused when the call is compiled. A `float16` value array is computed in
`float32` from Python and rounded back, as `aggregate()` does (a fill beyond the range of `float16` keeps the answer in
`float32`); from jitted code it raises a `NotImplementedError`. The rules:
[conventions.md](conventions.md#the-kernels-of-the-numba-implementation).

## Input forms in detail

![The five input forms](diagrams/aggregate_dims.png)

1. **1-D / 1-D.** `group_idx` and `a` are 1-D of equal length. Output is 1-D.
2. **1-D / scalar.** `a` is broadcast to the length of `group_idx`. Mostly used for counting: `aggregate(group_idx, 1)`.
3. **1-D (or broadcastable) / N-D with `axis`.** `group_idx` has the length `a.shape[axis]`; alternatively it has the
   same number of dimensions as `a` with a shape broadcastable to `a.shape` (e.g. to use separate labels for every row).
   The groups are broadcast along the other axes of `a`, and the result has the groups in place of `axis`:

   ```python
   a = np.zeros((3, 5))
   aggregate(np.array([3, 3, 7, 0, 0]), a, axis=1).shape    # (3, 8)
   aggregate(np.array([3, 3, 7, 0, 0]), a.T, axis=0).shape  # (8, 3)
   ```

4. **2-D / 1-D.** `a` is 1-D, `group_idx` is 2-D with shape `(d, n)` and `n == len(a)`. The output has `d` dimensions;
   `group_idx[:, 99]` gives the `(x, y, z)` position of `a[99]`. A `group_idx` of more than two dimensions names no
   group without an `axis` and is refused. Passing `axis` beside such a `group_idx` does not deepen form 4: the rows are
   then the broadcast labels of form 3, and the answer keeps the shape of `a` beside `axis` instead of becoming
   `d`-dimensional.
5. **2-D / scalar.** Form 4 with a scalar `a`. Mostly used for N-D histograms.

**Performance and memory layout.** In form 4, columns of `group_idx` should be contiguous in memory (`group_idx[:, 99]`
should be one contiguous chunk). In form 3 all the data in `a` that belongs to one `group_idx[i]` should be contiguous —
for `axis=1` that means `a[:, 55]` should be contiguous.

## Available functions

Which implementation provides which function is in the [matrix](#function--implementation-matrix) below.

### Reductions

One value per group.

| Function       | Result |
| -------------- | ------ |
| `sum`          | Sum of the items. (aliases: `add`, `plus`) |
| `prod`         | Product. (aliases: `product`, `multiply`, `times`) |
| `len`          | Number of items. (alias: `count`) Equivalent to `np.bincount(group_idx)` — which is how the NumPy implementation computes it. |
| `nunique`      | Number of distinct items. The items that are equal count once — a zero and a minus zero are one item, an integer and the float of the same number as well. The NaNs of a group count once among themselves, like pandas counts them (and like polars, which counts the NaN as an item). |
| `sumofsquares` | Sum of squares. |
| `mean`         | Mean. Of dates and durations the exact mean of the ticks, the fraction of a tick cut towards zero as `np.mean` cuts it (`[0s, 3s]` → `1s`, `[-3s, 0s]` → `-1s`). Of numbers a float, which takes no integer `dtype`, see `dtype`. |
| `median`       | Median. The middle of an even group of numbers is the one the quantile at `q=0.5` takes - exact for the integers, without an overflow at the ends of the floats, the infinity between a number and an infinity or between one infinity and itself. Of durations it is the exact mean of the two middle ticks, the fraction of a tick cut towards zero as `np.median` cuts it - the quantile at `q=0.5` for temporal values too (`[0s, 3s]`: `1s` for both, where numpy's quantile answers `2s`, numpy/numpy#33692). Of numbers a float, which takes no integer `dtype`, see `dtype`. |
| `quantile`     | Quantile of the items; `q` says which one (0 to 1, 0.5 by default), `method` how to interpolate between the two values it falls between (`linear`, `lower`, `higher`, `midpoint` or `nearest`, as in `np.quantile`). Of numbers a float for every `method`, which takes no integer `dtype`. Two integers are interpolated from their exact difference, where `np.quantile` wraps (`int8` -100 and 100, the ends of `int64`); two floats further apart than the largest float, a number and an infinity, and an infinity twice by their weighted sum, where `np.quantile` answers `-inf` or a nan. On temporal input the answer is exact on the ticks for the float position `q * (n - 1)`, its fraction cut towards zero: the quantile at `q=0.5` is the median, as in pandas (numpy/numpy#33692), and `percentile(29)` of `0s, 1s, …, 100s` is `28s`, where numpy answers `29s`. `lower`, `higher` and `nearest` pick a tick as numpy does. |
| `percentile`   | Percentile of the items; the quantile in percent (`q` from 0 to 100, 50 by default). |
| `skew`         | Skewness of the items — the third central moment over the second one to the three-halves power, corrected for the size of the group the way pandas corrects it. A group of fewer than three items has no skewness, and a group whose items are all the same has none either (the answer is then 0). Where the powers of the deviations leave the range of the floats, the answer is the nan or the infinity of their arithmetic (`[1e120, -1e120, 0, 3e120]` gives `nan`), in every implementation. Of integers and flags, of any size, the deviations from the mean of the group are exact and each is rounded to a float once; their powers and the sums of them are float64 arithmetic, as for floats (the sums compensated in the Numba implementation). The NumPy implementation computes the deviations in float64 where the number of the values times their largest magnitude stays within 2**53. So `[2**62, 2**62 + 1, 2**62 + 3, 2**62 + 7]`, which float64 does not tell apart, has the skewness of `[0, 1, 3, 7]`, `1.1376…`, not the `0.0` of equal values. |
| `kurt`         | Excess kurtosis of the items — the fourth central moment over the square of the second one, minus the three of a normal distribution, corrected for the size of the group the way pandas corrects it. A group of fewer than four items has no kurtosis. Powers beyond the floats, and integers and flags, as for `skew`. (alias: `kurtosis`) |
| `var`          | Variance; the divisor is `N - ddof` (`ddof=0` by default). A group with fewer items than the `ddof` asks for has no degrees of freedom, and therefore no variance: it answers `fill_value` (`nan`), like a group whose values cannot be compared. |
| `std`          | Standard deviation; `ddof` as for `var`. |
| `min`, `max`   | Minimum / maximum. (aliases: `amin`, `minimum`; `amax`, `maximum`) |
| `mode`         | The most frequent value of every group — the smallest of the values that share the highest count, the way `scipy.stats.mode` breaks a tie. Like the `topk` the mode has no `nan…` variant: the missing values — the NaNs, the NaT of the temporal ones — are in no selection, so a missing value is never the mode, and a group that holds nothing but them has no mode at all and answers `fill_value`. |
| `first`, `last` | First / last item of the group, in the order of appearance in `a`. |
| `argmin`, `argmax` | Index *in `a`* of the minimum / maximum of each group. A group whose values include a NaN has no minimum or maximum to name and answers `fill_value` (`-1`), like a group without any item. For temporal input the NaT takes the place of the NaN: a group holding a NaT answers `fill_value` as well. numpy answers the position of the first NaN or NaT instead (`np.argmax([1.0, np.nan]) == 1`, for NaT made its API in numpy/numpy#14717); the package treats both missing values alike and names no position for either. |
| `trapezoid`    | Trapezoidal integral of the items, taken in the order they appear in `a`. `dx` sets the sample spacing. A group of fewer than two items integrates to 0. The callable `np.trapezoid` can be passed as `func` too. |

### NaN-skipping variants

Prefix with `nan` — `nansum`, `nanprod`, `nanlen`, `nansumofsquares`, `nanmean`, `nanmedian`, `nanquantile`,
`nanpercentile`, `nanvar`, `nanstd`, `nanskew`, `nankurt`, `nanmin`, `nanmax`, `nanfirst`, `nanlast`, `nanargmin`,
`nanargmax`, `nantrapezoid`, `nanall`, `nanany`, `nannunique`, and the cumulative `nancumsum`, `nancumprod`,
`nancummin`, `nancummax` — to skip NaNs instead of propagating them. `nanlen` counts the non-NaN items, and `nannunique`
counts the distinct items among the ones that are not NaN — the plain `nunique` counts the NaNs of a group as one item
of their own. A group of nothing but NaNs has no item left for `nanlen` or `nannunique`, and takes the `fill_value`. For
`nantrapezoid` this means integrating over the remaining items, bridging the gap a NaN leaves. For `nanargmin` /
`nanargmax` the two forms differ not in the value they return but in whether they return one at all: an index cannot
*be* a NaN, so the plain forms have no answer for a group holding a NaN and give `fill_value`, while the skipping ones
name the index of the extreme among the items that are left - unless every item of the group is a NaN, then nothing is
left to name and the answer is the `fill_value` as well. On temporal input the NaT is the missing value the skipping
forms leave out - again unlike numpy itself: `np.nanargmin` and `np.nanargmax` do not skip a NaT of `datetime64`, they
answer its position like `np.argmin` and `np.argmax`, while `np.nanmin` and `np.nanmax` do skip it (numpy/numpy#33207).
The contract of the nan forms says skip, and the package keeps it for every dtype. `nanall` and `nanany` leave a NaT out
as they leave a NaN out: a truthy missing value decides neither.

A NaN or an infinity that the arithmetic of a group makes - `inf - inf` in a sum, `inf * 0` in a product, an overflow -
is the answer of the group and no fault of the call: no implementation warns about it.

### Boolean

Always return booleans. Their treatment of NaN differs from the above.

| Function | Result |
| -------- | ------ |
| `all`    | `True` if all items are truthy. Note that `np.all(nan)` is `True`: NaN is truthy, and so is the NaT of dates and durations, as numpy reads it. The zero duration and the epoch date are the false values of temporal input. (alias: `and`) |
| `any`    | `True` if any item is truthy - a NaN and a NaT among them, as for `all`. (alias: `or`) |
| `allnan` | `True` if all items are NaN. |
| `anynan` | `True` if any item is NaN. |

### Cumulative and sorting

These do not reduce the data; the output has the size of the input. There are no empty groups in the output, so
`fill_value` fills no value of theirs - but the rows of a skipped label, and for `nancummin` and `nancummax`, whose
running extreme starts at the fill value, the rows before the first value of a group that is not NaN. Like every fill it
is held by the answer: without a `dtype` a fill the values do not hold widens it.

| Function | Result |
| -------- | ------ |
| `cumsum`, `cumprod`, `cummin`, `cummax` | Cumulative sum / product / minimum / maximum within each group, in order of appearance. |
| `sort`   | Sorts the items within each group, ascending; `reverse=True` for descending. The output is the input-sized array with each group's items sorted among the positions the group occupies, in the dtype of the values: the `sort` takes no `dtype`. (aliases: `sorted`, `asort`, `asorted`, `dsort`, `rsorted` — note that despite the names, the last two do *not* reverse; use `reverse=True`) |

### Collecting

| Function | Result |
| -------- | ------ |
| `array`  | The grouped items themselves, in the order they appear in `a` — one sequence per group. (aliases: `split`, `splice`) |
| `topk`  | The `k` largest values of every group (`largest=False` for the `k` smallest ones), in the order of their rank — the largest one first. The output is a matrix with one row per group and `k` columns; a group with fewer than `k` values fills the places it has none with the fill value. The matrix is of the dtype of the values - the `topk` takes no `dtype` - or of a wider one that holds the fill. The missing values - the nans, the NaT of the temporal ones - are in no selection: they are neither the largest nor the smallest value of a group, the way the `sort` of a group puts them last. A `group_idx` of more than one dimension has no place in a matrix of groups, so the `topk` refuses it — and with it the `axis` of a multi-dimensional `a`, which is what makes such an index. The `axis` of a one-dimensional `a` leaves the labels flat and the answer a matrix, and is granted. |

The NumPy and the Numba implementation hand out an object array whose entries are the arrays of the groups; the pure
Python one a list of lists. The `topk` hands out a matrix in the NumPy and the Numba implementation, and a list of lists
in the pure Python one.

## Function × implementation matrix

`x` = supported (checked against the dispatch table of each implementation).
The nan-variants are supported wherever the plain function is.

| Function                       | numpy | numba | pure python |
| ------------------------------ | :---: | :---: | :---------: |
| `sum`, `prod`, `len`           |  x    |  x    |      x      |
| `nunique`                      |  x    |  x    |      x      |
| `min`, `max`                   |  x    |  x    |      x      |
| `all`, `any`                   |  x    |  x    |      x      |
| `allnan`, `anynan`             |  x    |  x    |      x      |
| `mean`, `median`, `var`, `std` |  x    |  x    |      x      |
| `skew`, `kurt`                 |  x    |  x    |      x      |
| `quantile`, `percentile`        |  x    |  x    |      x      |
| `first`, `last`                |  x    |  x    |      x      |
| `argmin`, `argmax`             |  x    |  x    |      x      |
| `sumofsquares`                 |  x    |  x    |      x      |
| `trapezoid`                    |  x    |  x    |      x      |
| `cumsum`                       |  x    |  x    |      x      |
| `cumprod`, `cummin`, `cummax`  |  x    |  x    |      x      |
| `sort`                         |  x    |  x    |      x      |
| `array`                        |  x    |  x    |      x      |
| `topk`                         |  x    |  x    |      x      |
| `mode`                         |  x    |  x    |      x      |
| `nan…` variants of the above   |  x¹   |  x¹   |     x¹      |
| custom callables               |  x    |  x²   |      x      |

¹ For the same functions as in the plain row. The `topk` and the `mode` have no nan-variant: the missing values are in
no selection of theirs, the way the `sort` of a group puts them last. ² Numba jit-compiles custom functions, so they
must consist of numeric, Numba-compatible code, and the speed-up is modest. Anything else — for instance building
strings with `dtype=object` — fails; use the NumPy implementation (`numpy_groupies.npg_numpy`) instead.

Which implementation you get by default is explained in the [README](../README.md#implementations).

## Fill values

Groups without any item are filled with `fill_value`. By default this matches what the corresponding NumPy function
returns for empty input:

| Functions                                              | Default fill value |
| ------------------------------------------------------ | ------------------ |
| `sum`, `len`, `nunique`, `sumofsquares` (and `nan`-forms) | `0`                |
| `prod` (and `nanprod`)                                 | `1`                |
| `all`, `any`, `allnan`, `anynan`                       | `False`            |
| `mean`, `median`, `var`, `std`, `skew`, `kurt` (and `nan`-forms) | `nan`    |
| `quantile`, `percentile` (and `nan`-forms)             | `nan`              |
| `min`, `max`, `first`, `last` (and `nan`-forms)        | `nan` for floating input, `0` where the output is an integer type, which cannot hold `nan` |
| `argmax`, `argmin` (and `nan`-forms)                   | `-1` — for a group without items, and for a group whose items include a NaN (an index cannot be a NaN, so there is nothing to name); `nanargmax` / `nanargmin` name an index for such a group, unless all of its items are NaN |
| `trapezoid`, `nantrapezoid`                            | `0`, as for a single sample |
| `array`                                                | an empty sequence  |
| `sort`                                                 | `0` (`""` for strings, `NaT` for dates), for the rows of a skipped label only |
| `topk`                                                 | `nan` for floating input, `0` where the output is an integer type, which cannot hold `nan` |
| `mode`                                                 | `nan` for floating input, `0` where the output is an integer type, which cannot hold `nan` |
| a custom `func`                                        | the default of the dtype of its results: `nan` for a float or complex result, `0` for an integer one, `False` for a flag, `""` for strings, `NaT` for dates and durations |

The cumulative functions and `sort` return one value per input item, so no group is ever empty in their output and
`fill_value` fills only the rows of a skipped label - and for `nancummin` and `nancummax` the rows before the first
value of a group that is not NaN (default `0`).

A fill is never cut. A number is decided by its value: `3.0` among integers is the integer `3`, `3+0j` among real values
the real number. Without a `dtype` the answer is derived from the values and the fill together: a fill the dtype of the
values (or of their sums) does not hold widens it - a fraction or a `nan` takes integers to `float64`, a whole number
out of their range to wider integers, a float beyond the range of a float dtype to a wider float - and the answer is
computed in the widened dtype. With a `dtype` the fill has to be a value of it, and is refused otherwise: a number out
of its range with an `OutOfRangeError`, one inside it that the dtype holds only with a loss with a
`LossyConversionError`, a fill of another kind with a `TypeError` (see `fill_value` [above](#signature-and-parameters)).
A 0-d array is the scalar it holds: `np.array(300)` fills, widens and is refused as `300` does.

Query a default without repeating this table:

```python
npg.default_fill_value("prod")           # 1
npg.default_fill_value("min", int)       # 0
npg.default_fill_value("argmin")         # -1
```

The `dtype` is the dtype of the answer, not of the values: decide it first (`mean` of integers answers `float64`), then
ask for its fill. The dtype is not checked against the function: `npg.default_fill_value("mean", np.int32)` is `0`, the
fill of an integer answer, although `aggregate` refuses an integer dtype for `mean`.

## Temporal values

`datetime64` and `timedelta64` input answers in the unit of the input, and its missing value is `NaT`. A `NaT` behaves
like the NaN of floats in the reductions, `all` and `any` included: the plain forms carry it, it is truthy, and the
`nan` forms leave it out. The mean, the median and the quantiles are computed exactly on the ticks, the fraction of a
tick cut towards zero as numpy cuts the mean - one rule for the three, so the median is the quantile at `q=0.5` (where
numpy's quantile differs, numpy/numpy#33692). The position of a quantile, `q * (n - 1)`, is a float, and the answer is
exact for that float position: a decimal `q` whose position lies a few ulp below a whole index answers the tick below
it, as pandas does, where numpy anchors at the upper tick - `percentile(29)` of the 101 seconds `0s` to `100s` is `28s`.

- **The answer keeps the dtype of the values.** A `dtype` other than theirs raises a `TypeError` before anything is
  computed - a dtype of numbers (`int64`, `float64`) as well as another unit (`"M8[ms]"` for dates in seconds); `dtype=`
  the dtype of the values is taken. Who wants the ticks or another unit casts the answer: `.view("i8")`,
  `.astype("M8[ms]")`. The positions and the counts (`argmax`, `len`, ...) answer integers and take an integer `dtype`,
  the flags `bool`.
- **A fill value of the same kind** is read in the unit of the input where that unit holds it exactly:
  `np.timedelta64(5000, "ms")` fills five seconds where the values count seconds, `np.timedelta64(1500, "ms")` raises a
  `LossyConversionError` there instead of being cut to one second. A kernel called from compiled code reads it so as
  well, but for a date in years or months among dates of a shorter unit, or the other way round: that is a day of the
  calendar, which compiled code does not count, and it raises a `TypeError`. So does a pair of units one tick of which
  is more than int64 ticks of the other in lowest terms, such as a day against attoseconds.
- **A plain integer** names the tick of that unit rather than a value of it: `0` fills the epoch instant or the zero
  duration, `1` the second tick. A float names no tick, `2.0` included (see below); a 0-d array is read as the scalar it
  holds.
- **A `nan` and the unnamed default** answer the same value: `NaT` for the functions that fill with the missing value,
  the zero of the unit for the others.
- **A fill of the other kind** raises a `TypeError` — a date is no duration and the other way round. NumPy would re-read
  the ticks of the one as the other, which fills nothing.
- **A fill that names no value of them** — a fraction of a tick like `2.5`, an infinity, a string, a sequence — raises a
  `TypeError` as well, before anything is computed, in the same words in the NumPy and the Numba implementation (and on
  the bare kernels of the latter, called from Python, and from compiled code with the type of the fill in place of its
  value) and for every function that answers a value of the input:
  `fill_value 2.5 is a float, which names no duration of timedelta64[s]`. (The collecting `array` answers an object per
  group and takes any fill as that object.)
- **A temporal fill of values that hold neither** — of numbers, of flags, of strings — raises a `TypeError` too: no
  number is a date. The rule is the same in the NumPy and the Numba implementation and on the bare kernels of the
  latter, which refuse with the `TypeError` of this package and not the `TypingError` of the compiler.
- **The pure Python implementation** refuses `datetime64` and `timedelta64` values — it computes with Python objects and
  has no NumPy to reach their ticks.
- **A fill for a position or a count** raises a `TypeError` as well: `argmin`, `argmax` and their `nan` counterparts
  answer an index, `len`, `nunique` and their `nan` counterparts a count, and a date names neither. So does a date or a
  duration as the fill of a flag (`anynan`, `allnan`, `all`, `any`): it is no flag. Use a plain number for those. The
  fill of a position or a count is a whole number, for numbers and dates alike: `5.0` is the position 5, a fraction or a
  NaN raises a `LossyConversionError`, an infinity an `OutOfRangeError`, a sequence, an array, a string or a complex
  number with an imaginary part a `TypeError` in every implementation. The answer stays one of integers whatever the
  fill - a bool fill turns no position into a bool.

```python
npg.aggregate(gi, td, func="sum", fill_value=np.timedelta64(5, "s"))   # five seconds for the empty group
npg.aggregate(gi, dt, func="min", fill_value=0)                        # 1970-01-01T00:00:00 - the tick zero
npg.aggregate(gi, td, func="len", fill_value=np.timedelta64(5, "s"))   # TypeError
npg.aggregate(gi, dt, func="mean", dtype=np.float64)                   # TypeError - cast the answer instead
```

## Complex values

Complex input is supported wherever the result is well defined, following NumPy's conventions.

- **Keep the complex dtype:** `sum`, `prod`, `mean`, `median`, `quantile`, `percentile`, `trapezoid`, `sort`, `topk`,
  `mode`, `first`, `last`, `array` and the `cumsum`, `cumprod`, `cummin` and `cummax` functions. `median`, `quantile`,
  `sort`, `topk` and `mode` use NumPy's lexicographic ordering (real part first, then imaginary part) - the Numba and
  the pure Python implementations compare the two parts themselves, since neither Python nor Numba orders complex
  numbers. (NumPy's own `np.quantile` takes real values only; the quantile of a complex group is the one of this
  package.)
- **Products** (`prod`, `cumprod` and their `nan` forms) multiply by NumPy's plain formula `(ac - bd) + (ad + bc)j` in
  every implementation and on every Python version - the pure Python one too, for Python's own complex numbers, which
  Python multiplies by a formula that recovers an infinity from 3.14 on: the product of `2` and `inf+infj` is
  `nan+nanj`, not Python's `inf+infj`.
- **Return a real dtype:** `var`, `std` and `sumofsquares` measure squared magnitudes, like `np.var` on complex input.
- **Not supported:** `skew` and `kurt` raise a `TypeError` on a complex input — the third and the fourth moment of the
  deviations from the mean have no meaning for a complex value.
- **Order statistics** `min`, `max`, `argmin`, `argmax` and their `nan` counterparts follow the same lexicographic
  ordering everywhere — the real part decides, the imaginary part only breaks ties — including the Numba implementation,
  which compares the two parts itself since neither Python nor Numba orders complex numbers. As in NumPy, a value with a
  NaN in either part compares neither smaller nor greater.
- **The NumPy implementation** computes the `mean` and the `trapezoid` of complex values as numpy does, which turns the
  real number it divides or scales by into a complex one first (numpy/numpy#20332): the `mean` of `[nan+1j, 2+1j]` is
  `nan+nanj` there, `nan+1j` in the other implementations, which compute part by part.

## Strings

A column of strings - NumPy's `str` dtype (`<U...`), or Python strings for the pure Python implementation - is counted,
ordered and handed out, and nothing is computed with it:

```python
group_idx = np.array([0, 0, 1, 1, 3])
a = np.array(["pear", "apple", "fig", "kiwi", "date"])
npg.aggregate(group_idx, a, func="min")      # ['apple', 'fig', '', 'date']
npg.aggregate(group_idx, a, func="first")    # ['pear', 'fig', '', 'date']
npg.aggregate(group_idx, a, func="argmax")   # [0, 3, -1, 4]
npg.aggregate(group_idx, a, func="len")      # [2, 2, 0, 1]
npg.aggregate(group_idx, a, func="nunique")  # [2, 2, 0, 1]
```

- **The functions that take strings** are `len`, `nunique`, `first`, `last`, `min`, `max`, `argmin`, `argmax`, `mode`,
  `topk`, `sort` and `array`. A string is no missing value, so the `nan` forms of them answer what the plain ones do.
  Every other function raises a `TypeError` that names them.
- **The order** is the one of the code points, as Python and NumPy order strings: capitals before small letters, and no
  locale.
- **A group without items** holds the empty string `""` where it is answered with one of its strings - a result of
  strings has no `nan` - and its `fill_value` is a string. A count and a position are numbers and are filled with a
  number, `0` and `-1` by default.
- **The result has the dtype of the values** in the NumPy and in the Numba implementation; the pure Python one answers a
  list of strings. A `fill_value` that is longer than the longest string widens the result, and so does a `dtype` of
  wider strings - at the price of a copy of the values. A `dtype` that is none of strings, or a narrower one, raises a
  `TypeError`; the pure Python implementation takes no `dtype` of strings.
- **The kernels of the Numba implementation** take strings from compiled code as they take numbers. A type is all
  compiled code knows of the result, so a fill value longer than the values raises a `LossyConversionError` there, where
  the Python call of the kernel widens them; compiled code hands in values of a width that holds the fill
  (`a.astype('U11')`).
- **Large columns** of strings are not spread over the threads by the Numba implementation.
- **Bytes** (`S...`) raise a `TypeError` - decode them into strings. An `object` column of strings is cast into them,
  see the next section.

## Object columns

An `object` column of values is taken as a column of strings only - the form in which pandas hands over a column of
strings (`pd.Series(["a", "b"]).to_numpy()` is an `object` array). Every implementation casts it into NumPy's strings
(`<U...`) before anything else, and from then on it is a [column of strings](#strings): the same functions, the same
order, an answer of strings - in the Numba implementation as well.

- **Strings only.** Every value of the column is a `str`. Anything else - a number, a `bool`, `None`, a `nan`, a
  `Decimal`, `bytes` - raises a `TypeError` that names the type of the first one, before anything is computed. Cast a
  column of numbers into a numeric dtype, and replace a missing string (`None`, `nan`) by a string, before the call.
- **The cost** is one pass over the column that asks for the types of its values, one for the length of the longest
  string, and the cast into a copy of it.
- **A list** that NumPy reads as objects (`["b", None]`, `[Decimal("1.5"), 1]`), and a Python integer beyond `int64`
  as the values, follow the same rule in every implementation, the pure Python one included, with NumPy or without;
  that one keeps a Python integer beyond `int64`, which it computes exactly. Among floats or complex numbers, which it
  computes in floats, an integer beyond the range of a float (`[2**1100, 1j]`) is an `OutOfRangeError` there. A float
  the integers give beyond the range of a float is the infinity of its sign, as a float overflow gives it: the `mean`
  of `[2**1100, 1]` is `inf`.
- **Any other list**, and a Python number as the values, is the array NumPy makes of it (`5` is `np.array(5)`, of
  `int64`): the fill and a `dtype=` asked for are checked against that array, at the same place and in the same words.
- **`dtype=object`** as the dtype of the answer is another rule: it is the dtype of `array` and of a callable of the
  caller, see `dtype` above.

```python
gi = np.array([0, 0, 1])
npg.aggregate(gi, np.array(["b", "a", "c"], dtype=object), func="min")   # ['a', 'c'], dtype '<U1'
npg.aggregate(gi, np.array(["b", None, "c"], dtype=object), func="min")  # TypeError: ... a value of type NoneType ...
```

## Helper functions

Small tools around `aggregate`, all exported from the package root. They need NumPy; the ones marked *(Numba only)*
exist only when Numba is installed. `purge_cache()` is the exception: it needs nothing but the standard library, so that
it also works where NumPy is not installed.

| Function                                     | Result |
| -------------------------------------------- | ------ |
| `uaggregate(group_idx, a, ...)`              | Same arguments as `aggregate`, but the result is broadcast back to the size of `a`, so every element carries the result of its own group. Equivalent to `unpack(group_idx, aggregate(...))`; a function of a value per item (`cumsum`, `sort`, ...) answers the result of `aggregate` as it is. |
| `unpack(group_idx, ret)`                     | `ret[group_idx]` — expand a per-group result back to input length. An index that names no group of `ret` (from `len(ret)` on, or below `-len(ret)`) is refused with a `ValueError`. |
| `unpack_into(group_idx, ret, out)` *(Numba only)* | Same, but gathered into a caller-provided `out`, which has to match the shape of `ret[group_idx]` and the dtype of `ret`. A jitted loop, noticeably faster than fancy indexing for large contiguous 1-D inputs. |
| `step_count(group_idx)`                       | Number of runs of equal, contiguous labels in `group_idx`. |
| `step_indices(group_idx)`                     | The edges of those runs, `step_count(group_idx) + 1` values including the start and the end. |
| `multi_arange(n)`                            | The concatenation of `arange(k)` for every `k` in `n` — a vectorised `np.hstack([np.arange(k) for k in n])`. |
| `label_contiguous(X)`                   | Labels the contiguous blocks of equal (or truthy) values 1, 2, 3, …, leaving `0` or `False` as 0. |
| `relabel_dense(values)`                      | Relabels the values densely, by their ascending order — the group labels without the gaps. |
| `relabel_masked(group_idx, keep_group)`      | Drops the groups where `keep_group` is false and shifts the remaining ones down; the dropped items end up in group 0. |
| `to_labels(values, *, sort=False, dtype=np.intp)` | Labels the values by their equality, the labels counting in the order of the first appearance (as `pandas.factorize` does) or, with `sort=True`, in the sorted order of the values. Answers the labels and the values of the labels, the labels in the integer `dtype` asked for. `factorize` is the same function under the name of pandas. |
| `combine_labels(label_arrays)`               | Combines several label vectors into one, every distinct combination getting an id of its own (a mixed radix code over the columns). |
| `label_periods(values, freq="day")`       | Groups the datetimes into the periods of a calendar — `year`, `quarter`, `month`, `week`, `day`, `hour`, `minute`, `second` and the smaller ones. Answers the labels and the starts of the periods. |
| `default_fill_value(func, dtype=None)`       | The `fill_value` `aggregate` would use for empty groups, see [Fill values](#fill-values). `func` may be a name, an alias or a callable; pass the `dtype` of the answer (not of the values) to get the value that would actually be used. |
| `purge_cache()`                               | Removes the cached compiles of the Numba implementation — the directory `$NUMBA_CACHE_DIR` (or `~/.cache/numba/numpy_groupies`) and the `.nbi`/`.nbc` leftovers next to the source. Returns the number of the files removed. Needs no NumPy. Pass `cache_dir` and `source_tree` to sweep other directories than the ones of the package. |

`uaggregate` is the only one worth reaching for daily — it is `aggregate(...)[group_idx]` in one call, and a typical use
is demeaning within groups:

```python
a - npg.uaggregate(group_idx, a, func="mean")
```

Since the output size of `aggregate` is `max(group_idx) + 1`, sparse labels waste memory. The `relabel_…` functions
close those gaps:

```python
group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])

npg.relabel_dense(group_idx)
# array([0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4])     label 4 was unused, so 5 -> 4

npg.relabel_masked(group_idx, np.array([0, 1, 0, 1, 1, 1]))
# array([0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4])     group 2 dropped, its items merged into group 0
```

`keep_group[0]` is ignored — group 0 is where the dropped items go.

`label_contiguous_1d`, `relabel_groups_masked` and `relabel_groups_unique` are aliases: the first two of
`label_contiguous` and `relabel_masked`; `relabel_groups_unique` closes the gaps but keeps the label 0 for the group 0
whether an item is in it or not, where `relabel_dense` numbers the groups that are there from zero.

`to_labels` is the way to the group labels of the values that carry none — the strings, the floats, the dates:

```python
npg.to_labels(["b", "a", "b"])
# Factorization(labels=array([0, 1, 0]), uniques=array(['b', 'a'], dtype='<U1'))

npg.to_labels(["b", "a", "b"], sort=True)
# Factorization(labels=array([1, 0, 1]), uniques=array(['a', 'b'], dtype='<U1'))
```

The labels count in the order the values appear first, as `pandas.factorize` counts them; the values of the labels
follow the labels. The nan is a value like any other and gets a label of its own — the aggregations of the package know
no sentinel for the missing values. `npg.factorize` is the same function under the name pandas gives it. The labels are
`intp` unless `dtype=` asks for another integer dtype — `np.int32` halves their memory, an unsigned one is taken as
well. A dtype too narrow for the number of the values is refused with an `OutOfRangeError`, which is an `OverflowError`:
every value might be one of its own. A dtype of a non-native byte order (`">i8"` on a little-endian machine) is refused
with a `ValueError` before anything is computed, as by `aggregate`: cast the labels.

Every dtype is taken: the integers, the floats, the complex values, the dates and the durations, the fixed-width strings
and the objects — the strings of a pandas column, most of all. The objects are told apart by their hash and their
equality, as a `dict` tells them apart, so they have to be hashable but need not compare (a `None` among strings is
fine); only `sort=True` asks them to compare.

The Numba implementation labels the values with a hash table instead of a sort, which is faster where the values repeat;
`npg_numba.to_labels` is that function, `npg_numpy.to_labels` the sorting one, and their labels are the same. Jitted
code can call `npg_numba.to_labels` as well, for every dtype Numba has a type for.

`combine_labels` puts several label vectors into one — every combination gets an id, the ones that do not occur
included, so `relabel_dense` closes the gaps where they are in the way — and `label_periods` groups the datetimes into
the periods of a calendar:

```python
npg.combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
# array([0, 1, 2, 3])

npg.label_periods(np.array(["2021-05-03", "2021-05-17", "2021-06-01"], dtype="datetime64[D]"), "month").uniques
# array(['2021-05', '2021-06'], dtype='datetime64[M]')
```

`step_count` and `step_indices` look for runs of equal values as they are stored, without sorting or hashing, so they
assume a `group_idx` whose equal labels are contiguous, e.g. data sorted by group. Runs are counted as they appear,
hence a label that shows up in two separate places counts as two runs:

```python
gi = np.array([0, 0, 0, 2, 2, 5, 5, 5, 5, 1])

npg.step_count(gi)              # 4
npg.step_indices(gi)            # array([ 0,  3,  5,  9, 10])

edges = npg.step_indices(gi)
[gi[i:j] for i, j in zip(edges[:-1], edges[1:])]      # the four runs
```

`label_contiguous` labels the contiguous blocks of a boolean array, where every block of `True` is one block, or of an
array where every block of identical non-zero values is one. The result is a ready-made `group_idx` for "aggregate over
each block of …" questions:

```python
npg.label_contiguous(np.array([False, True, True, False, False, True]))
# array([0, 1, 1, 0, 0, 2])
npg.label_contiguous(np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2]))
# array([0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4])
```

`multi_arange` together with `np.bincount` gives the rank of each item *within* its group, again for data sorted by
group:

```python
npg.multi_arange(np.bincount(np.array([0, 0, 0, 1, 1, 2])))
# array([0, 1, 2, 0, 1, 0])
```

## More examples

Sums and products of consecutive integers:

```python
group_idx = np.arange(5).repeat(3)
# array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
a = np.arange(group_idx.size)
npg.aggregate(group_idx, a)             # array([ 3, 12, 21, 30, 39])      (sum is the default)
npg.aggregate(group_idx, a, "prod")     # array([   0,   60,  336,  990, 2184])
```

Trapezoidal integration, with a sample spacing:

```python
npg.aggregate(group_idx, a, func="trapezoid")                   # array([ 2.,  8., 14., 20., 26.])
npg.aggregate(group_idx, a, func="trapezoid", dx=0.5)           # array([ 1.,  4.,  7., 10., 13.])
```

Cumulative sum — same length as input:

```python
group_idx = np.array([4, 3, 3, 4, 4, 1, 1, 1, 7, 8, 7, 4, 3, 3, 1, 1])
a         = np.array([3, 4, 1, 3, 9, 9, 6, 7, 7, 0, 8, 2, 1, 8, 9, 8])
npg.aggregate(group_idx, a, func="cumsum")
# array([ 3,  4,  5,  6, 15,  9, 15, 22,  7,  0, 15, 17,  6, 14, 31, 39])
```

Custom function producing strings (NumPy implementation; Numba cannot compile this):

```python
import numpy_groupies.npg_numpy as npg

group_idx = np.array([1, 0, 1, 4, 1])
a = np.array([12.0, 3.2, -15, 88, 12.9])
npg.aggregate(group_idx, a, func=lambda x: " or maybe ".join(str(item) for item in x),
              fill_value="", dtype=object)
# array(['3.2', '12.0 or maybe -15.0 or maybe 12.9', '', '', '88.0'], dtype=object)
```
