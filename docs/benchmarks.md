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
| sum             |        0.911 |        0.284 |         ---- |        1.999 |        6.575 |        0.715 |
| prod            |        0.900 |        0.243 |         ---- |        4.223 |        5.829 |        0.737 |
| sumofsquares    |        1.052 |        0.255 |         ---- |        2.101 |        6.862 |         ---- |
| min             |        1.691 |        0.276 |         ---- |        2.166 |        5.982 |        1.522 |
| max             |        1.694 |        0.278 |         ---- |        2.146 |        6.203 |        1.520 |
| len             |        0.812 |        0.227 |        0.357 |        2.083 |        5.404 |        0.761 |
| nunique         |       14.538 |        2.637 |         ---- |        9.396 |       35.085 |         ---- |
| all             |        1.794 |        0.334 |        1.314 |        2.160 |        6.588 |        7.372 |
| any             |        2.466 |        0.276 |        1.363 |        2.344 |        6.542 |        4.970 |
| anynan          |        0.833 |        0.259 |        1.308 |        2.085 |        6.405 |        5.009 |
| allnan          |        2.059 |        0.319 |        1.386 |        2.006 |        6.257 |        7.370 |
| mean            |        1.525 |        0.305 |         ---- |        2.239 |        6.939 |         ---- |
| median          |       12.004 |        1.560 |         ---- |        3.204 |       14.078 |         ---- |
| quantile        |       14.765 |        1.648 |         ---- |        3.422 |       22.090 |         ---- |
| mode            |       25.461 |        2.888 |         ---- |        7.865 |      144.184 |         ---- |
| trapezoid       |        3.717 |        0.628 |         ---- |        8.836 |         ---- |         ---- |
| std             |        3.114 |        0.458 |         ---- |        2.609 |        7.485 |         ---- |
| var             |        3.160 |        0.455 |         ---- |        2.574 |        7.442 |         ---- |
| skew            |        7.483 |        1.089 |         ---- |        2.601 |        7.797 |         ---- |
| kurt            |        7.531 |        1.082 |         ---- |        3.730 |        8.880 |         ---- |
| first           |        1.770 |        0.220 |         ---- |        1.822 |        6.121 |         ---- |
| last            |        0.884 |        0.203 |         ---- |        1.934 |        6.274 |         ---- |
| argmax          |        2.565 |        0.345 |         ---- |        4.744 |        7.592 |         ---- |
| argmin          |        4.816 |        0.288 |         ---- |        4.897 |        7.593 |         ---- |
| sort            |       69.582 |        5.334 |         ---- |        7.885 |      145.168 |         ---- |
| topk            |       13.459 |        1.553 |         ---- |        9.794 |       76.639 |         ---- |
| array           |        5.728 |        1.932 |         ---- |        7.551 |       12.350 |         ---- |
| nansum          |        4.159 |        0.240 |        1.757 |        3.646 |        7.267 |         ---- |
| nanprod         |        4.161 |        0.246 |        1.756 |        4.850 |        6.526 |         ---- |
| nansumofsquares |        4.347 |        0.237 |        1.745 |        7.446 |        7.555 |         ---- |
| nanmin          |        4.770 |        0.373 |        1.951 |        4.144 |        6.897 |         ---- |
| nanmax          |        4.764 |        0.430 |        2.004 |        3.951 |        7.059 |         ---- |
| nanlen          |        2.435 |        0.234 |        1.712 |        2.073 |        5.585 |         ---- |
| nannunique      |       15.928 |        2.592 |         ---- |        9.756 |       33.445 |         ---- |
| nanall          |        4.872 |        0.396 |        5.041 |        4.341 |        8.990 |         ---- |
| nanany          |        5.658 |        0.251 |        2.659 |        4.172 |        6.959 |         ---- |
| nanmean         |        4.635 |        0.654 |        1.752 |        4.126 |        7.728 |         ---- |
| nanmedian       |       14.454 |        2.036 |         ---- |        3.924 |       14.198 |         ---- |
| nanquantile     |       16.800 |        2.071 |         ---- |        3.947 |       39.700 |         ---- |
| nantrapezoid    |        6.402 |        1.895 |         ---- |        9.718 |         ---- |         ---- |
| nanvar          |        6.076 |        0.844 |        1.921 |        4.028 |        8.111 |         ---- |
| nanstd          |        6.062 |        0.836 |        1.918 |        3.903 |        8.141 |         ---- |
| nanskew         |        9.890 |        1.249 |         ---- |        3.962 |        8.400 |         ---- |
| nankurt         |        9.960 |        1.236 |         ---- |        4.546 |        9.231 |         ---- |
| nanfirst        |        4.837 |        0.222 |        0.331 |        3.504 |        6.690 |         ---- |
| nanlast         |        4.137 |        0.207 |        1.591 |        3.176 |        6.940 |         ---- |
| nanargmin       |        6.110 |        0.695 |        1.966 |        5.892 |        8.435 |         ---- |
| nanargmax       |        3.800 |        0.722 |        2.014 |        5.321 |        8.618 |         ---- |
| cumsum          |       14.487 |        0.526 |         ---- |        7.026 |        6.748 |         ---- |
| cumprod         |       14.187 |        0.526 |         ---- |        7.157 |        6.682 |         ---- |
| cummax          |       13.530 |        0.745 |         ---- |        9.132 |        6.817 |         ---- |
| cummin          |       13.289 |        0.741 |         ---- |       10.067 |        6.692 |         ---- |
| arbitrary       |      111.158 |        3.186 |         ---- |       77.681 |       17.118 |         ---- |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## Two million values

The same table for 2,000,000 values in 1,000 groups (`--numbagg --pandas --polars --size 2e6 --runs=2`):

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.915 |        0.930 |         ---- |        5.110 |       25.516 |
| prod            |        3.713 |        0.770 |         ---- |       18.044 |       23.325 |
| sumofsquares    |        5.257 |        0.851 |         ---- |        5.836 |       34.738 |
| min             |        6.992 |        1.132 |         ---- |        5.110 |       24.445 |
| max             |        7.030 |        1.059 |         ---- |        5.207 |       25.157 |
| len             |        3.426 |        0.739 |        1.428 |        4.984 |       22.800 |
| nunique         |       89.707 |       11.317 |         ---- |       31.158 |      230.530 |
| all             |        7.822 |        1.758 |        5.849 |        5.687 |       26.958 |
| any             |       11.242 |        1.098 |        6.215 |        5.652 |       27.536 |
| anynan          |        4.590 |        0.942 |        6.286 |        5.493 |       24.828 |
| allnan          |        9.831 |        1.230 |        6.283 |        5.736 |       25.035 |
| mean            |        6.149 |        0.985 |         ---- |        5.275 |       27.704 |
| median          |       53.739 |        5.781 |         ---- |       11.707 |       58.639 |
| quantile        |       53.078 |        5.864 |         ---- |       13.921 |      123.720 |
| mode            |      100.192 |       11.835 |         ---- |       36.019 |      858.124 |
| trapezoid       |       14.855 |        2.695 |         ---- |       39.682 |         ---- |
| std             |       14.387 |        1.522 |         ---- |        5.609 |       29.828 |
| var             |       14.231 |        1.590 |         ---- |        5.645 |       29.725 |
| skew            |       36.792 |        3.950 |         ---- |        8.156 |       30.690 |
| kurt            |       36.488 |        4.245 |         ---- |        7.725 |       31.220 |
| first           |        7.313 |        0.736 |         ---- |        4.942 |       20.098 |
| last            |        3.734 |        0.689 |         ---- |        5.323 |       20.672 |
| argmax          |       11.268 |        1.495 |         ---- |       18.505 |       36.847 |
| argmin          |       20.598 |        0.962 |         ---- |       18.617 |       36.508 |
| sort            |      324.343 |       22.112 |         ---- |       31.738 |      812.507 |
| topk            |       70.220 |        5.810 |         ---- |       33.141 |      413.722 |
| array           |       31.643 |        6.786 |         ---- |       24.662 |       66.151 |
| nansum          |       17.726 |        0.941 |        7.283 |        9.617 |       25.117 |
| nanprod         |       17.629 |        0.860 |        7.323 |       19.652 |       21.603 |
| nansumofsquares |       18.803 |        1.223 |        7.503 |       32.807 |       38.655 |
| nanmin          |       20.554 |        1.380 |        8.317 |        9.875 |       23.289 |
| nanmax          |       20.400 |        1.533 |        8.361 |        9.869 |       24.054 |
| nanlen          |       11.167 |        0.923 |        7.147 |        5.727 |       18.644 |
| nannunique      |       80.244 |       10.999 |         ---- |       41.941 |      179.525 |
| nanall          |       21.047 |        1.486 |       20.655 |       15.386 |       46.015 |
| nanany          |       23.910 |        0.980 |       10.906 |       14.718 |       22.920 |
| nanmean         |       19.252 |        2.545 |        7.028 |        9.282 |       25.784 |
| nanmedian       |       66.436 |        7.459 |         ---- |       13.821 |       55.402 |
| nanquantile     |       69.600 |        7.388 |         ---- |       16.114 |      201.595 |
| nantrapezoid    |       27.114 |        7.700 |         ---- |       42.177 |         ---- |
| nanvar          |       25.507 |        3.067 |        7.783 |        9.007 |       26.998 |
| nanstd          |       25.821 |        3.112 |        7.794 |        9.170 |       27.308 |
| nanskew         |       49.395 |        5.012 |         ---- |       11.529 |       28.264 |
| nankurt         |       51.819 |        4.621 |         ---- |       12.276 |       32.006 |
| nanfirst        |       20.202 |        0.670 |        1.256 |        9.365 |       22.201 |
| nanlast         |       17.789 |        0.776 |        6.530 |       10.060 |       23.058 |
| nanargmin       |       25.850 |        2.706 |        7.938 |       22.284 |       45.138 |
| nanargmax       |       16.454 |        2.614 |        8.091 |       22.486 |       45.375 |
| cumsum          |       66.225 |        3.110 |         ---- |       31.802 |       24.368 |
| cumprod         |       64.769 |        2.823 |         ---- |       27.815 |       23.573 |
| cummax          |       64.793 |        3.717 |         ---- |       40.758 |       22.376 |
| cummin          |       63.422 |        3.741 |         ---- |       41.844 |       23.986 |
| arbitrary       |      528.673 |       16.268 |         ---- |      324.736 |      105.923 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`):

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       67.350 |        5.775 |        9.369 |      135.604 |
| 1000   |       70.035 |        5.305 |        7.853 |      146.102 |
| 10000  |       70.099 |        6.099 |       11.298 |      155.323 |
| 100000 |      160.024 |        7.133 |       24.611 |      215.942 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The temporal table

`--temporal` measures the functions that take `datetime64` and `timedelta64` values, one block of rows per dtype, for the two backends of this package only (`--temporal --runs=10`):

- 500,000 values in 1,000 groups as above, `datetime64[ns]` and `timedelta64[ns]`.
- The dates lie one day after the epoch, in a window as wide as the data is long; the durations stay below a millisecond, so no sum leaves `int64`.
- As in the numeric table, a fifth of the values are the tick `0`, and the `nan…` functions run on a copy where about 20% of the rest are `NaT`.
- A function a dtype refuses is left out of its block: the sums, the accumulations and the median belong to the durations alone, the moments to neither.

| function                |        numpy |        numba |
| ----------------------- | -----------: | -----------: |
| min datetime64          |        1.637 |        0.437 |
| max datetime64          |        1.322 |        0.429 |
| nanmin datetime64       |        4.855 |        0.538 |
| nanmax datetime64       |        4.418 |        0.553 |
| first datetime64        |        1.747 |        0.318 |
| last datetime64         |        0.839 |        0.347 |
| nanfirst datetime64     |        4.983 |        0.331 |
| nanlast datetime64      |        4.263 |        0.362 |
| argmin datetime64       |        5.094 |        0.514 |
| argmax datetime64       |        2.865 |        0.562 |
| nanargmin datetime64    |        8.168 |        0.711 |
| nanargmax datetime64    |        5.953 |        0.714 |
| len datetime64          |        0.803 |        0.284 |
| nanlen datetime64       |        4.195 |        0.306 |
| nunique datetime64      |       14.344 |        2.297 |
| nannunique datetime64   |       15.417 |        2.275 |
| all datetime64          |        1.454 |        0.479 |
| any datetime64          |        2.438 |        0.443 |
| allnan datetime64       |        2.239 |        0.355 |
| anynan datetime64       |        1.029 |        0.326 |
| mean datetime64         |        5.003 |        0.461 |
| nanmean datetime64      |        7.421 |        0.647 |
| quantile datetime64     |       41.025 |        1.688 |
| nanquantile datetime64  |       37.459 |        1.905 |
| mode datetime64         |       25.000 |        2.598 |
| sort datetime64         |       52.281 |        5.062 |
| array datetime64        |        6.490 |        6.584 |
| topk datetime64         |       12.460 |        1.787 |
| min timedelta64         |        1.654 |        0.398 |
| max timedelta64         |        1.307 |        0.430 |
| nanmin timedelta64      |        4.881 |        0.527 |
| nanmax timedelta64      |        4.366 |        0.557 |
| first timedelta64       |        1.743 |        0.348 |
| last timedelta64        |        0.824 |        0.350 |
| nanfirst timedelta64    |        4.967 |        0.311 |
| nanlast timedelta64     |        4.234 |        0.329 |
| argmin timedelta64      |        5.136 |        0.498 |
| argmax timedelta64      |        2.843 |        0.491 |
| nanargmin timedelta64   |        8.202 |        0.711 |
| nanargmax timedelta64   |        5.971 |        0.684 |
| len timedelta64         |        0.792 |        0.268 |
| nanlen timedelta64      |        4.200 |        0.298 |
| nunique timedelta64     |       14.258 |        2.314 |
| nannunique timedelta64  |       15.805 |        2.225 |
| all timedelta64         |        1.442 |        0.464 |
| any timedelta64         |        2.432 |        0.424 |
| allnan timedelta64      |        2.233 |        0.361 |
| anynan timedelta64      |        1.014 |        0.321 |
| mean timedelta64        |        4.866 |        0.427 |
| nanmean timedelta64     |        7.352 |        0.628 |
| quantile timedelta64    |       41.071 |        1.700 |
| nanquantile timedelta64 |       37.248 |        2.000 |
| mode timedelta64        |       25.112 |        2.615 |
| sort timedelta64        |       52.372 |        5.060 |
| array timedelta64       |        6.512 |        6.569 |
| topk timedelta64        |       12.885 |        1.759 |
| sum timedelta64         |        1.549 |        0.343 |
| nansum timedelta64      |        4.655 |        0.311 |
| cumsum timedelta64      |       12.731 |        0.698 |
| nancumsum timedelta64   |       51.946 |        0.705 |
| cummax timedelta64      |       12.404 |        0.997 |
| cummin timedelta64      |       12.092 |        0.875 |
| median timedelta64      |       40.192 |        1.607 |
| nanmedian timedelta64   |       36.019 |        1.830 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0; numba up to 3 of 6 threads*

## The calibration of the parallel path

How the parallel paths of the numba backend perform on a machine, against the sequential ones and against the thread counts the package chooses, is measured by

```sh
python -m numpy_groupies.benchmarks.mt
```

over sizes, group counts and thread counts; `--scaling` adds one process per thread count. The machine has to be idle - the tool reports the spread of the calls, and a spread of two and more makes a run worth little. `python -m numpy_groupies.benchmarks --mt` shows the sum alone over forced thread counts, in the format of the tables above.
