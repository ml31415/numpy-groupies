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
| sum             |        0.914 |        0.208 |         ---- |        2.306 |        5.990 |        0.721 |
| prod            |        0.904 |        0.201 |         ---- |        4.455 |        5.354 |        0.741 |
| sumofsquares    |        1.075 |        0.216 |         ---- |        2.339 |        6.404 |         ---- |
| min             |        1.691 |        0.265 |         ---- |        2.183 |        5.543 |        1.535 |
| max             |        1.703 |        0.267 |         ---- |        2.199 |        5.776 |        1.531 |
| len             |        0.809 |        0.155 |        0.344 |        2.088 |        4.919 |        0.769 |
| nunique         |       14.930 |        2.645 |         ---- |        8.055 |       34.357 |         ---- |
| all             |        1.791 |        0.303 |        1.295 |        2.172 |        6.122 |        7.358 |
| any             |        2.486 |        0.287 |        1.370 |        2.068 |        6.081 |        4.980 |
| anynan          |        0.845 |        0.254 |        1.292 |        2.061 |        5.817 |        5.018 |
| allnan          |        2.035 |        0.295 |        1.365 |        2.108 |        5.811 |        7.362 |
| mean            |        1.521 |        0.248 |         ---- |        1.991 |        6.453 |         ---- |
| median          |       11.934 |        1.527 |         ---- |        3.194 |       13.427 |         ---- |
| quantile        |       14.966 |        1.628 |         ---- |        3.238 |       21.852 |         ---- |
| mode            |       26.051 |        2.862 |         ---- |        7.936 |      143.764 |         ---- |
| trapezoid       |        3.717 |        0.625 |         ---- |        8.978 |         ---- |         ---- |
| std             |        3.070 |        0.413 |         ---- |        2.105 |        7.078 |         ---- |
| var             |        3.051 |        0.413 |         ---- |        2.552 |        7.002 |         ---- |
| skew            |        7.617 |        1.099 |         ---- |        2.916 |        7.317 |         ---- |
| kurt            |        7.669 |        1.090 |         ---- |        2.945 |        8.422 |         ---- |
| first           |        1.772 |        0.213 |         ---- |        1.750 |        5.620 |         ---- |
| last            |        0.847 |        0.196 |         ---- |        1.757 |        5.823 |         ---- |
| argmax          |        2.581 |        0.367 |         ---- |        4.694 |        7.251 |         ---- |
| argmin          |        4.861 |        0.278 |         ---- |        5.423 |        7.070 |         ---- |
| sort            |       70.496 |        5.346 |         ---- |        8.485 |      142.896 |         ---- |
| topk            |       13.881 |        1.532 |         ---- |        9.905 |       76.524 |         ---- |
| array           |        6.202 |        1.936 |         ---- |        7.028 |       11.872 |         ---- |
| nansum          |        4.121 |        0.208 |        1.763 |        3.979 |        6.847 |         ---- |
| nanprod         |        4.127 |        0.186 |        1.743 |        5.039 |        5.993 |         ---- |
| nansumofsquares |        4.322 |        0.193 |        1.752 |        7.663 |        7.149 |         ---- |
| nanmin          |        4.751 |        0.365 |        1.954 |        3.922 |        6.478 |         ---- |
| nanmax          |        4.792 |        0.407 |        2.004 |        3.947 |        6.520 |         ---- |
| nanlen          |        2.434 |        0.207 |        1.701 |        2.242 |        5.111 |         ---- |
| nannunique      |       15.925 |        2.555 |         ---- |       11.008 |       32.595 |         ---- |
| nanall          |        4.871 |        0.387 |        5.029 |        4.348 |        8.596 |         ---- |
| nanany          |        5.584 |        0.239 |        2.645 |        4.189 |        6.473 |         ---- |
| nanmean         |        4.599 |        0.626 |        1.755 |        3.837 |        7.315 |         ---- |
| nanmedian       |       14.174 |        2.041 |         ---- |        3.697 |       13.662 |         ---- |
| nanquantile     |       16.772 |        2.129 |         ---- |        3.745 |       39.393 |         ---- |
| nantrapezoid    |        6.484 |        1.882 |         ---- |        8.867 |         ---- |         ---- |
| nanvar          |        6.008 |        0.773 |        1.896 |        4.092 |        7.672 |         ---- |
| nanstd          |        6.038 |        0.796 |        1.906 |        3.478 |        7.726 |         ---- |
| nanskew         |        9.916 |        1.270 |         ---- |        4.450 |        7.882 |         ---- |
| nankurt         |        9.929 |        1.246 |         ---- |        4.318 |        8.760 |         ---- |
| nanfirst        |        4.830 |        0.223 |        0.314 |        3.645 |        6.224 |         ---- |
| nanlast         |        4.119 |        0.206 |        1.614 |        3.763 |        6.464 |         ---- |
| nanargmin       |        6.184 |        0.686 |        1.938 |        5.951 |        8.530 |         ---- |
| nanargmax       |        3.830 |        0.747 |        2.017 |        5.677 |        8.623 |         ---- |
| cumsum          |       14.409 |        0.519 |         ---- |        7.182 |        6.181 |         ---- |
| cumprod         |       13.619 |        0.519 |         ---- |        7.376 |        6.233 |         ---- |
| cummax          |       13.333 |        0.716 |         ---- |       10.272 |        6.244 |         ---- |
| cummin          |       12.990 |        0.721 |         ---- |       10.675 |        6.213 |         ---- |
| arbitrary       |      111.349 |        3.189 |         ---- |       76.992 |       16.882 |         ---- |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## Two million values

The same table for 2,000,000 values in 1,000 groups (`--numbagg --pandas --polars --size 2e6 --runs=2`):

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.991 |        0.755 |         ---- |        5.559 |       24.666 |
| prod            |        4.100 |        0.853 |         ---- |       19.277 |       22.088 |
| sumofsquares    |        5.628 |        0.956 |         ---- |        6.360 |       33.780 |
| min             |        7.305 |        1.300 |         ---- |        5.837 |       22.230 |
| max             |        7.059 |        1.124 |         ---- |        5.301 |       22.323 |
| len             |        3.322 |        0.556 |        1.554 |        5.321 |       20.412 |
| nunique         |       88.499 |       11.306 |         ---- |       28.803 |      221.606 |
| all             |        7.939 |        1.287 |        5.804 |        5.591 |       26.255 |
| any             |       11.335 |        1.051 |        6.124 |        5.252 |       24.946 |
| anynan          |        4.282 |        0.949 |        5.914 |        5.009 |       23.268 |
| allnan          |        9.726 |        1.278 |        6.278 |        5.057 |       23.554 |
| mean            |        6.249 |        0.823 |         ---- |        5.527 |       25.763 |
| median          |       51.426 |        5.759 |         ---- |       12.141 |       58.873 |
| quantile        |       56.066 |        5.906 |         ---- |       12.068 |      123.561 |
| mode            |      100.576 |       12.052 |         ---- |       34.866 |      846.337 |
| trapezoid       |       15.365 |        2.676 |         ---- |       43.875 |         ---- |
| std             |       14.635 |        1.487 |         ---- |        5.723 |       28.026 |
| var             |       13.439 |        1.337 |         ---- |        5.133 |       27.252 |
| skew            |       35.613 |        4.116 |         ---- |        6.959 |       28.885 |
| kurt            |       37.242 |        4.158 |         ---- |        7.344 |       32.982 |
| first           |        7.093 |        0.772 |         ---- |        5.146 |       21.900 |
| last            |        3.539 |        0.702 |         ---- |        5.381 |       22.494 |
| argmax          |       11.289 |        1.205 |         ---- |       16.670 |       35.721 |
| argmin          |       20.729 |        1.439 |         ---- |       18.725 |       35.697 |
| sort            |      325.366 |       23.184 |         ---- |       36.072 |      817.132 |
| topk            |       76.846 |        5.706 |         ---- |       34.327 |      439.464 |
| array           |       31.599 |        6.256 |         ---- |       27.756 |       74.656 |
| nansum          |       18.155 |        1.046 |        7.356 |       10.537 |       24.857 |
| nanprod         |       17.826 |        0.879 |        7.244 |       20.015 |       22.803 |
| nansumofsquares |       18.459 |        0.924 |        7.070 |       34.585 |       37.732 |
| nanmin          |       20.532 |        1.455 |        7.956 |        9.309 |       26.329 |
| nanmax          |       20.412 |        1.414 |        8.056 |        9.914 |       26.388 |
| nanlen          |       10.908 |        0.713 |        6.827 |        4.890 |       21.815 |
| nannunique      |       87.390 |       10.974 |         ---- |       33.522 |      185.909 |
| nanall          |       21.078 |        1.500 |       20.381 |       14.841 |       45.532 |
| nanany          |       23.870 |        1.250 |       11.005 |       15.381 |       26.046 |
| nanmean         |       19.652 |        2.651 |        7.247 |        9.020 |       29.500 |
| nanmedian       |       71.073 |        7.675 |         ---- |       15.732 |       60.812 |
| nanquantile     |       73.567 |        7.430 |         ---- |       14.431 |      202.285 |
| nantrapezoid    |       26.946 |        7.846 |         ---- |       43.309 |         ---- |
| nanvar          |       25.531 |        3.328 |        7.968 |       11.099 |       30.475 |
| nanstd          |       25.744 |        3.085 |        7.893 |       10.533 |       29.782 |
| nanskew         |       52.175 |        4.810 |         ---- |       10.282 |       32.804 |
| nankurt         |       52.093 |        4.824 |         ---- |       10.869 |       36.501 |
| nanfirst        |       20.374 |        0.845 |        1.255 |        8.549 |       26.490 |
| nanlast         |       17.753 |        0.817 |        6.496 |        8.478 |       27.819 |
| nanargmin       |       26.524 |        2.551 |        8.115 |       21.062 |       47.786 |
| nanargmax       |       16.643 |        2.603 |        8.049 |       20.694 |       46.643 |
| cumsum          |       65.691 |        3.161 |         ---- |       32.814 |       23.209 |
| cumprod         |       68.300 |        2.934 |         ---- |       32.842 |       21.608 |
| cummax          |       64.518 |        3.552 |         ---- |       42.841 |       21.326 |
| cummin          |       63.615 |        3.613 |         ---- |       44.157 |       22.324 |
| arbitrary       |      535.154 |       16.928 |         ---- |      331.485 |      106.845 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`):

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       67.091 |        5.741 |        9.131 |      133.870 |
| 1000   |       70.120 |        5.312 |        8.457 |      144.328 |
| 10000  |       70.040 |        6.033 |       11.036 |      157.172 |
| 100000 |      159.949 |        7.259 |       22.262 |      217.550 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The temporal table

`--temporal` measures the functions that take `datetime64` and `timedelta64` values, one block of rows per dtype, for the two backends of this package only (`--temporal --runs=10`):

- 500,000 values in 1,000 groups as above, `datetime64[ns]` and `timedelta64[ns]`.
- The dates lie one day after the epoch, in a window as wide as the data is long; the durations stay below a millisecond, so no sum leaves `int64`.
- As in the numeric table, a fifth of the values are the tick `0`, and the `nan…` functions run on a copy where about 20% of the rest are `NaT`.
- A function a dtype refuses is left out of its block: the sums, the accumulations and the median belong to the durations alone, the moments to neither.

| function                |        numpy |        numba |
| ----------------------- | -----------: | -----------: |
| min datetime64          |        1.658 |        0.402 |
| max datetime64          |        1.327 |        0.435 |
| nanmin datetime64       |        4.902 |        0.504 |
| nanmax datetime64       |        4.369 |        0.507 |
| first datetime64        |        1.761 |        0.363 |
| last datetime64         |        0.832 |        0.336 |
| nanfirst datetime64     |        4.970 |        0.318 |
| nanlast datetime64      |        4.225 |        0.355 |
| argmin datetime64       |        5.087 |        0.478 |
| argmax datetime64       |        2.827 |        0.465 |
| nanargmin datetime64    |        8.152 |        0.724 |
| nanargmax datetime64    |        5.898 |        0.698 |
| len datetime64          |        0.786 |        0.218 |
| nanlen datetime64       |        4.175 |        0.251 |
| nunique datetime64      |       13.598 |        2.212 |
| nannunique datetime64   |       15.397 |        2.445 |
| all datetime64          |        1.461 |        0.484 |
| any datetime64          |        2.425 |        0.406 |
| allnan datetime64       |        2.231 |        0.363 |
| anynan datetime64       |        1.031 |        0.309 |
| mean datetime64         |        5.010 |        0.405 |
| nanmean datetime64      |        7.563 |        0.599 |
| quantile datetime64     |       41.000 |        1.627 |
| nanquantile datetime64  |       36.812 |        1.895 |
| mode datetime64         |       25.112 |        2.504 |
| sort datetime64         |       51.831 |        5.228 |
| array datetime64        |        6.159 |        6.373 |
| topk datetime64         |       11.789 |        1.734 |
| min timedelta64         |        1.659 |        0.369 |
| max timedelta64         |        1.325 |        0.401 |
| nanmin timedelta64      |        4.875 |        0.496 |
| nanmax timedelta64      |        4.363 |        0.504 |
| first timedelta64       |        1.734 |        0.354 |
| last timedelta64        |        0.820 |        0.341 |
| nanfirst timedelta64    |        4.959 |        0.338 |
| nanlast timedelta64     |        4.253 |        0.338 |
| argmin timedelta64      |        5.090 |        0.487 |
| argmax timedelta64      |        2.817 |        0.497 |
| nanargmin timedelta64   |        8.210 |        0.714 |
| nanargmax timedelta64   |        5.880 |        0.677 |
| len timedelta64         |        0.774 |        0.217 |
| nanlen timedelta64      |        4.201 |        0.254 |
| nunique timedelta64     |       14.248 |        2.276 |
| nannunique timedelta64  |       15.574 |        2.087 |
| all timedelta64         |        1.460 |        0.452 |
| any timedelta64         |        2.404 |        0.371 |
| allnan timedelta64      |        2.254 |        0.344 |
| anynan timedelta64      |        1.018 |        0.283 |
| mean timedelta64        |        4.847 |        0.364 |
| nanmean timedelta64     |        7.298 |        0.596 |
| quantile timedelta64    |       40.707 |        1.661 |
| nanquantile timedelta64 |       37.050 |        1.833 |
| mode timedelta64        |       24.634 |        2.534 |
| sort timedelta64        |       52.163 |        5.173 |
| array timedelta64       |        6.442 |        6.186 |
| topk timedelta64        |       12.168 |        1.674 |
| sum timedelta64         |        1.538 |        0.292 |
| nansum timedelta64      |        4.621 |        0.291 |
| cumsum timedelta64      |       11.956 |        0.724 |
| nancumsum timedelta64   |       51.804 |        0.728 |
| cummax timedelta64      |       11.955 |        0.952 |
| cummin timedelta64      |       12.395 |        0.931 |
| median timedelta64      |       40.030 |        1.606 |
| nanmedian timedelta64   |       36.312 |        1.788 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0; numba up to 3 of 6 threads*

## The calibration of the parallel path

How the parallel paths of the numba backend perform on a machine, against the sequential ones and against the thread counts the package chooses, is measured by

```sh
python -m numpy_groupies.benchmarks.mt
```

over sizes, group counts and thread counts; `--scaling` adds one process per thread count. The machine has to be idle - the tool reports the spread of the calls, and a spread of two and more makes a run worth little. `python -m numpy_groupies.benchmarks --mt` shows the sum alone over forced thread counts, in the format of the tables above.
