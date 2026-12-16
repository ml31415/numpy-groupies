# Benchmarks

The complete results for `aggregate`; the [README](../README.md#performance) shows a summary.

## Setup

- 500,000 values in 1,000 groups, the group of every value drawn uniformly.
- The values are uniform on `[0, 1)`; everything above `0.8` is set to `0`, so the boolean functions see false values.
- The `nan…` functions run on a copy where the values below `0.2` are `nan` (about 20%). One group holds nothing but `nan`, one group holds none.
- Times in **milliseconds**, lower is better: every cell is called ten times in a row, and the fastest of ten passes of the whole table counts (`--repeat=10 --runs=10`). The fastest call is the one that measures the work - a slower one woke a thread pool or was moved to another core.
- `numpy` and `numba` are the two backends of this package. The other columns are the group-by of the library of the same name and numpy's `ufunc.at` - references for the comparison, not backends.
- Every participant gets the same data and calls its own library; of this package only the lookup of the function name, the number of the groups and the default fill. What the library checks, labels or sorts on its way is part of its time, as our checks are part of ours.
- Every participant answers what this package answers, and its answer is checked before it is timed: a plain function answers a group holding a `nan` with `nan`, a `nan…` function leaves the `nan` out. `----` means the participant has no function that answers the same. numbagg has `nan` functions only, so of the plain ones it answers just those it can compute on values without `nan` (`len`, `all`, `any`, `anynan`, `allnan`).
- Threads: the `numba` column uses at most the physical cores of the machine (three here, of six hardware threads), polars its pool of all hardware threads, pandas, numbagg and `ufunc.at` one. The line below a table names the machine and the thread counts.
- `arbitrary` is a Python function passed as `func`. The `numba` column compiles it, pandas does with its numba engine, polars and the `numpy` column run it in the interpreter.
- The positions of the extremes are the first ones of a tie everywhere. polars' `arg_min`/`arg_max` name any position of a tie, so its column takes the first position of the ordered group instead.

Absolute numbers depend on the machine and the library versions; compare the columns. To run it yourself, from the repository root:

```sh
python -m numpy_groupies.benchmarks --ufunc --numbagg --pandas --polars --runs=10
```

`--funcs min,max` measures the named functions only, `--threads N` sets the size of the numba pool by hand; see `--help`. A participant must not write into the data: the benchmark checks it after every function and drops a row that changed it.

## Results

| function        |        numpy |        numba |      numbagg |       polars |       pandas |        ufunc |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        0.901 |        0.269 |         ---- |        2.247 |        6.540 |        0.719 |
| prod            |        0.846 |        0.211 |         ---- |        4.678 |        5.960 |        0.717 |
| sumofsquares    |        1.008 |        0.199 |         ---- |        2.275 |        6.798 |         ---- |
| min             |        1.665 |        0.280 |         ---- |        2.169 |        6.245 |        1.519 |
| max             |        1.649 |        0.299 |         ---- |        2.632 |        6.364 |        1.525 |
| len             |        0.798 |        0.190 |        0.363 |        2.364 |        5.469 |        0.767 |
| nunique         |       14.524 |        2.622 |         ---- |        8.035 |       36.365 |         ---- |
| all             |        1.747 |        0.328 |        1.288 |        2.159 |        6.754 |        7.338 |
| any             |        2.430 |        0.284 |        1.380 |        2.114 |        6.664 |        4.984 |
| anynan          |        0.817 |        0.252 |        1.300 |        2.035 |        6.495 |        5.018 |
| allnan          |        2.024 |        0.298 |        1.368 |        2.139 |        6.335 |        7.345 |
| mean            |        1.485 |        0.410 |         ---- |        2.186 |        7.188 |         ---- |
| median          |       12.521 |        1.568 |         ---- |        3.214 |       13.974 |         ---- |
| quantile        |       14.319 |        1.586 |         ---- |        3.252 |       22.457 |         ---- |
| mode            |       25.836 |        2.911 |         ---- |        7.814 |      148.988 |         ---- |
| trapezoid       |        3.756 |        0.635 |         ---- |        9.277 |         ---- |         ---- |
| std             |        3.047 |        0.469 |         ---- |        2.213 |        7.552 |         ---- |
| var             |        3.072 |        0.450 |         ---- |        2.115 |        7.444 |         ---- |
| skew            |        7.908 |        1.114 |         ---- |        2.857 |        7.871 |         ---- |
| kurt            |        7.728 |        1.087 |         ---- |        2.903 |        9.003 |         ---- |
| first           |        1.725 |        0.201 |         ---- |        1.807 |        6.314 |         ---- |
| last            |        0.834 |        0.237 |         ---- |        1.826 |        6.354 |         ---- |
| argmax          |        2.516 |        0.346 |         ---- |        4.619 |        7.817 |         ---- |
| argmin          |        4.796 |        0.291 |         ---- |        4.936 |        7.827 |         ---- |
| sort            |       69.728 |        5.291 |         ---- |        7.998 |      143.098 |         ---- |
| topk            |       12.865 |        1.542 |         ---- |        9.635 |       78.457 |         ---- |
| array           |        5.954 |        2.000 |         ---- |        6.431 |       12.257 |         ---- |
| nansum          |        4.098 |        0.223 |        1.739 |        3.933 |        7.341 |         ---- |
| nanprod         |        4.081 |        0.219 |        1.760 |        4.686 |        6.688 |         ---- |
| nansumofsquares |        4.259 |        0.212 |        1.733 |        6.873 |        7.754 |         ---- |
| nanmin          |        4.752 |        0.373 |        1.952 |        3.875 |        6.965 |         ---- |
| nanmax          |        4.739 |        0.438 |        2.012 |        3.541 |        7.227 |         ---- |
| nanlen          |        2.434 |        0.243 |        1.708 |        2.080 |        5.839 |         ---- |
| nannunique      |       15.742 |        2.541 |         ---- |       10.017 |       34.094 |         ---- |
| nanall          |        4.850 |        0.394 |        5.036 |        4.442 |        9.246 |         ---- |
| nanany          |        5.573 |        0.235 |        2.668 |        4.346 |        7.213 |         ---- |
| nanmean         |        4.563 |        0.626 |        1.765 |        4.143 |        7.912 |         ---- |
| nanmedian       |       14.036 |        1.996 |         ---- |        3.851 |       14.286 |         ---- |
| nanquantile     |       16.944 |        2.039 |         ---- |        3.857 |       40.966 |         ---- |
| nantrapezoid    |        6.411 |        1.882 |         ---- |        9.731 |         ---- |         ---- |
| nanvar          |        5.869 |        0.818 |        1.917 |        3.670 |        8.338 |         ---- |
| nanstd          |        5.998 |        0.836 |        1.919 |        3.960 |        8.344 |         ---- |
| nanskew         |       10.029 |        1.313 |         ---- |        4.358 |        8.488 |         ---- |
| nankurt         |        9.866 |        1.233 |         ---- |        4.402 |        9.384 |         ---- |
| nanfirst        |        4.785 |        0.205 |        0.319 |        3.527 |        6.796 |         ---- |
| nanlast         |        4.082 |        0.212 |        1.601 |        3.587 |        6.822 |         ---- |
| nanargmin       |        6.109 |        0.680 |        1.941 |        6.082 |        8.843 |         ---- |
| nanargmax       |        3.804 |        0.722 |        2.028 |        5.714 |        8.920 |         ---- |
| cumsum          |       14.297 |        0.517 |         ---- |        7.029 |        6.941 |         ---- |
| cumprod         |       14.001 |        0.531 |         ---- |        7.782 |        6.649 |         ---- |
| cummax          |       13.479 |        0.724 |         ---- |        9.718 |        6.477 |         ---- |
| cummin          |       13.591 |        0.720 |         ---- |        9.644 |        6.474 |         ---- |
| arbitrary       |      109.971 |        3.225 |         ---- |       76.413 |       18.719 |         ---- |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## Two million values

The same table for 2,000,000 values in 1,000 groups (`--size 2e6 --runs=2`):

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.942 |        0.852 |         ---- |        5.375 |       26.784 |
| prod            |        3.796 |        0.765 |         ---- |       16.660 |       24.022 |
| sumofsquares    |        5.006 |        0.850 |         ---- |        5.735 |       27.994 |
| min             |        6.967 |        1.054 |         ---- |        4.973 |       24.684 |
| max             |        7.036 |        1.036 |         ---- |        5.059 |       25.401 |
| len             |        3.186 |        0.626 |        1.455 |        4.758 |       22.820 |
| nunique         |       66.125 |       11.140 |         ---- |       27.825 |      243.862 |
| all             |        7.808 |        1.248 |        5.933 |        5.937 |       28.026 |
| any             |       10.933 |        1.176 |        5.991 |        5.231 |       26.984 |
| anynan          |        4.143 |        0.897 |        5.828 |        4.925 |       25.696 |
| allnan          |        9.597 |        1.137 |        6.164 |        5.266 |       25.619 |
| mean            |        6.441 |        0.843 |         ---- |        5.371 |       28.789 |
| median          |       49.304 |        5.484 |         ---- |       12.273 |       59.560 |
| quantile        |       50.432 |        5.700 |         ---- |       11.640 |      122.169 |
| mode            |       84.527 |       12.186 |         ---- |       37.445 |      839.111 |
| trapezoid       |       14.850 |        2.755 |         ---- |       41.958 |         ---- |
| std             |       14.474 |        1.586 |         ---- |        5.280 |       31.234 |
| var             |       14.165 |        1.504 |         ---- |        5.154 |       29.977 |
| skew            |       37.040 |        4.142 |         ---- |        8.170 |       32.811 |
| kurt            |       37.069 |        3.950 |         ---- |        7.441 |       35.820 |
| first           |        7.252 |        0.609 |         ---- |        4.925 |       24.760 |
| last            |        3.471 |        0.837 |         ---- |        4.884 |       25.589 |
| argmax          |       11.283 |        1.132 |         ---- |       18.140 |       33.433 |
| argmin          |       20.886 |        1.105 |         ---- |       19.245 |       34.447 |
| sort            |      326.895 |       22.604 |         ---- |       36.812 |      819.073 |
| topk            |       67.896 |        5.830 |         ---- |       33.171 |      386.304 |
| array           |       30.145 |        6.317 |         ---- |       26.328 |       70.860 |
| nansum          |       17.529 |        1.171 |        7.222 |        8.966 |       29.700 |
| nanprod         |       17.501 |        1.092 |        7.182 |       18.762 |       26.808 |
| nansumofsquares |       18.328 |        0.837 |        7.180 |       37.082 |       31.081 |
| nanmin          |       20.212 |        1.541 |        7.914 |        8.843 |       28.209 |
| nanmax          |       20.245 |        1.438 |        8.367 |        9.002 |       27.982 |
| nanlen          |       10.861 |        0.813 |        6.943 |        4.744 |       23.182 |
| nannunique      |       74.153 |       10.503 |         ---- |       37.742 |      197.363 |
| nanall          |       20.577 |        1.651 |       20.529 |       14.995 |       42.957 |
| nanany          |       23.693 |        0.990 |       10.923 |       15.395 |       29.161 |
| nanmean         |       19.713 |        2.541 |        7.240 |        9.613 |       32.355 |
| nanmedian       |       60.392 |        7.712 |         ---- |       14.609 |       61.515 |
| nanquantile     |       60.292 |        7.347 |         ---- |       14.768 |      196.571 |
| nantrapezoid    |       26.777 |        7.588 |         ---- |       42.993 |         ---- |
| nanvar          |       25.216 |        3.135 |        7.740 |        9.447 |       30.683 |
| nanstd          |       25.581 |        3.043 |        7.882 |        9.057 |       31.048 |
| nanskew         |       44.271 |        4.741 |         ---- |       10.725 |       32.374 |
| nankurt         |       44.142 |        4.926 |         ---- |       11.956 |       35.578 |
| nanfirst        |       20.197 |        0.784 |        1.275 |        8.317 |       25.466 |
| nanlast         |       17.842 |        0.846 |        6.508 |        9.545 |       26.428 |
| nanargmin       |       25.982 |        2.738 |        7.766 |       20.655 |       44.876 |
| nanargmax       |       16.769 |        2.727 |        8.035 |       19.896 |       44.336 |
| cumsum          |       65.424 |        3.141 |         ---- |       31.739 |       24.514 |
| cumprod         |       65.387 |        2.812 |         ---- |       29.248 |       20.532 |
| cummax          |       64.939 |        3.939 |         ---- |       41.253 |       24.756 |
| cummin          |       64.986 |        3.630 |         ---- |       43.369 |       21.769 |
| arbitrary       |      534.841 |       16.666 |         ---- |      327.950 |       90.548 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`):

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       67.089 |        5.727 |        9.032 |      135.468 |
| 1000   |       70.141 |        5.289 |        7.594 |      146.020 |
| 10000  |       69.975 |        6.018 |       11.364 |      157.184 |
| 100000 |      160.223 |        6.880 |       24.845 |      214.389 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The temporal table

`--temporal` measures the functions that take `datetime64` and `timedelta64` values, one block of rows per dtype, for the two backends of this package only (`--temporal --runs=10`):

- 500,000 values in 1,000 groups as above, `datetime64[ns]` and `timedelta64[ns]`.
- The dates lie one day after the epoch, in a window as wide as the data is long; the durations stay below a millisecond, so no sum leaves `int64`.
- As in the numeric table, a fifth of the values are the tick `0`, and the `nan…` functions run on a copy where about 20% of the rest are `NaT`.
- A function a dtype refuses is left out of its block: the sums, the accumulations and the median belong to the durations alone, the moments to neither.

| function                |        numpy |        numba |
| ----------------------- | -----------: | -----------: |
| min datetime64          |        1.615 |        0.388 |
| max datetime64          |        1.304 |        0.406 |
| nanmin datetime64       |        4.886 |        0.511 |
| nanmax datetime64       |        4.389 |        0.524 |
| first datetime64        |        1.729 |        0.335 |
| last datetime64         |        0.825 |        0.317 |
| nanfirst datetime64     |        4.969 |        0.313 |
| nanlast datetime64      |        4.243 |        0.328 |
| argmin datetime64       |        5.075 |        0.466 |
| argmax datetime64       |        2.801 |        0.466 |
| nanargmin datetime64    |        8.134 |        0.726 |
| nanargmax datetime64    |        5.913 |        0.707 |
| len datetime64          |        0.780 |        0.232 |
| nanlen datetime64       |        4.186 |        0.281 |
| nunique datetime64      |       14.411 |        2.370 |
| nannunique datetime64   |       15.632 |        2.279 |
| all datetime64          |        1.801 |        0.852 |
| any datetime64          |        2.779 |        0.809 |
| allnan datetime64       |        2.197 |        0.364 |
| anynan datetime64       |        1.015 |        0.343 |
| mean datetime64         |        5.122 |        0.612 |
| nanmean datetime64      |        7.535 |        0.845 |
| quantile datetime64     |       40.952 |        1.639 |
| nanquantile datetime64  |       37.372 |        1.939 |
| mode datetime64         |       25.036 |        2.612 |
| sort datetime64         |       52.175 |        5.058 |
| array datetime64        |        6.228 |        6.369 |
| topk datetime64         |       12.355 |        1.733 |
| min timedelta64         |        1.606 |        0.411 |
| max timedelta64         |        1.303 |        0.438 |
| nanmin timedelta64      |        4.930 |        0.511 |
| nanmax timedelta64      |        4.386 |        0.529 |
| first timedelta64       |        1.780 |        0.346 |
| last timedelta64        |        0.829 |        0.327 |
| nanfirst timedelta64    |        4.990 |        0.348 |
| nanlast timedelta64     |        4.252 |        0.334 |
| argmin timedelta64      |        5.115 |        0.491 |
| argmax timedelta64      |        2.866 |        0.503 |
| nanargmin timedelta64   |        8.129 |        0.749 |
| nanargmax timedelta64   |        5.889 |        0.719 |
| len timedelta64         |        0.789 |        0.252 |
| nanlen timedelta64      |        4.237 |        0.299 |
| nunique timedelta64     |       14.294 |        2.397 |
| nannunique timedelta64  |       15.521 |        2.243 |
| all timedelta64         |        1.776 |        0.872 |
| any timedelta64         |        2.729 |        0.823 |
| allnan timedelta64      |        2.207 |        0.391 |
| anynan timedelta64      |        1.000 |        0.338 |
| mean timedelta64        |        4.977 |        0.622 |
| nanmean timedelta64     |        7.399 |        0.857 |
| quantile timedelta64    |       41.016 |        1.709 |
| nanquantile timedelta64 |       36.954 |        1.913 |
| mode timedelta64        |       24.993 |        2.570 |
| sort timedelta64        |       52.122 |        5.066 |
| array timedelta64       |        6.471 |        6.306 |
| topk timedelta64        |       12.707 |        1.741 |
| sum timedelta64         |        1.544 |        0.325 |
| nansum timedelta64      |        4.596 |        0.341 |
| cumsum timedelta64      |       12.358 |        0.701 |
| nancumsum timedelta64   |       53.532 |        0.706 |
| cummax timedelta64      |       12.399 |        0.987 |
| cummin timedelta64      |       12.183 |        0.944 |
| median timedelta64      |       39.863 |        1.613 |
| nanmedian timedelta64   |       36.269 |        1.835 |

## The calibration of the parallel path

How the parallel paths of the numba backend perform on a machine, against the sequential ones and against the thread counts the package chooses, is measured by

```sh
python -m numpy_groupies.benchmarks.mt
```

over sizes, group counts and thread counts; `--scaling` adds one process per thread count. The machine has to be idle - the tool reports the spread of the calls, and a spread of two and more makes a run worth little. `python -m numpy_groupies.benchmarks --mt` shows the sum alone over forced thread counts, in the format of the tables above.
