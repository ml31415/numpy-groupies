# Benchmarks

The complete results for `aggregate`; the [README](../README.md#performance) shows a summary.

## Setup

- 500,000 values in 1,000 groups, the group of every value drawn uniformly.
- The values are uniform on `[0, 1)`; everything above `0.8` is set to `0`, so the boolean functions see false values.
- The `nan…` functions run on a copy where the values below `0.2` are `nan` (about 20%). One group holds nothing but `nan`, one group holds none.
- Times in **milliseconds**, lower is better: every cell is called ten times in a row, and the fastest of ten passes of the whole table counts (`--repeat=10 --runs=10`). The fastest call is the one that measures the work - a slower one woke a thread pool or was moved to another core.
- `numpy` and `numba` are the two backends of this package. The other columns are the group-by of the library of the same name and numpy's `ufunc.at` - references for the comparison, not backends.
- Every participant gets the same data and calls its own library, nothing of this package. What the library checks, labels or sorts on its way is part of its time, as our checks are part of ours.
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
| sum             |        0.873 |        0.261 |         ---- |        2.118 |        6.167 |        0.712 |
| prod            |        0.850 |        0.216 |         ---- |        4.130 |        5.442 |        0.712 |
| sumofsquares    |        0.979 |        0.213 |         ---- |        2.328 |        6.378 |         ---- |
| min             |        1.617 |        0.281 |         ---- |        2.255 |        5.682 |        1.506 |
| max             |        1.656 |        0.271 |         ---- |        2.208 |        5.844 |        1.514 |
| len             |        0.761 |        0.187 |        0.338 |        1.927 |        5.046 |        0.759 |
| nunique         |       14.563 |        2.601 |         ---- |        7.900 |       33.316 |         ---- |
| all             |        1.749 |        0.338 |        1.292 |        2.073 |        6.225 |        7.351 |
| any             |        2.417 |        0.280 |        1.360 |        2.100 |        6.168 |        4.991 |
| anynan          |        0.769 |        0.259 |        1.298 |        2.069 |        5.921 |        5.043 |
| allnan          |        1.988 |        0.302 |        1.361 |        2.013 |        5.914 |        7.339 |
| mean            |        1.474 |        0.277 |         ---- |        2.006 |        6.665 |         ---- |
| median          |       11.432 |        1.517 |         ---- |        3.257 |       13.583 |         ---- |
| quantile        |       14.394 |        1.608 |         ---- |        3.258 |       21.759 |         ---- |
| mode            |       25.710 |        2.847 |         ---- |        7.993 |      141.922 |         ---- |
| trapezoid       |        3.688 |        0.586 |         ---- |        8.622 |         ---- |         ---- |
| std             |        3.030 |        0.448 |         ---- |        2.083 |        6.678 |         ---- |
| var             |        3.060 |        0.441 |         ---- |        2.092 |        6.964 |         ---- |
| skew            |        7.734 |        1.097 |         ---- |        2.827 |        7.149 |         ---- |
| kurt            |        7.629 |        1.054 |         ---- |        2.811 |        8.611 |         ---- |
| first           |        1.736 |        0.198 |         ---- |        1.791 |        5.667 |         ---- |
| last            |        0.818 |        0.213 |         ---- |        1.876 |        5.644 |         ---- |
| argmax          |        2.506 |        0.337 |         ---- |        5.100 |        7.425 |         ---- |
| argmin          |        4.726 |        0.274 |         ---- |        4.873 |        7.332 |         ---- |
| sort            |       69.542 |        5.381 |         ---- |        7.789 |      144.992 |         ---- |
| topk            |       13.409 |        1.513 |         ---- |        9.140 |       76.607 |         ---- |
| array           |        6.247 |        1.851 |         ---- |        6.710 |       11.725 |         ---- |
| nansum          |        4.105 |        0.199 |        1.746 |        3.356 |        7.007 |         ---- |
| nanprod         |        4.081 |        0.224 |        1.753 |        4.479 |        6.229 |         ---- |
| nansumofsquares |        4.241 |        0.207 |        1.742 |        6.754 |        7.177 |         ---- |
| nanmin          |        4.730 |        0.347 |        1.929 |        4.006 |        6.600 |         ---- |
| nanmax          |        4.748 |        0.440 |        2.091 |        3.668 |        6.649 |         ---- |
| nanlen          |        2.391 |        0.221 |        1.691 |        2.005 |        5.269 |         ---- |
| nannunique      |       16.082 |        2.499 |         ---- |        9.826 |       33.756 |         ---- |
| nanall          |        4.837 |        0.393 |        5.028 |        4.420 |        8.629 |         ---- |
| nanany          |        5.546 |        0.245 |        2.652 |        4.326 |        6.628 |         ---- |
| nanmean         |        4.545 |        0.619 |        1.747 |        3.742 |        7.475 |         ---- |
| nanmedian       |       13.671 |        1.937 |         ---- |        3.816 |       14.088 |         ---- |
| nanquantile     |       17.020 |        2.043 |         ---- |        3.730 |       39.566 |         ---- |
| nantrapezoid    |        6.407 |        1.820 |         ---- |        9.224 |         ---- |         ---- |
| nanvar          |        5.970 |        0.832 |        1.913 |        4.166 |        7.722 |         ---- |
| nanstd          |        5.862 |        0.833 |        1.900 |        3.998 |        7.838 |         ---- |
| nanskew         |       10.011 |        1.253 |         ---- |        4.182 |        7.844 |         ---- |
| nankurt         |        9.907 |        1.218 |         ---- |        4.705 |        8.876 |         ---- |
| nanfirst        |        4.746 |        0.204 |        0.306 |        3.777 |        6.399 |         ---- |
| nanlast         |        4.085 |        0.210 |        1.592 |        3.812 |        6.584 |         ---- |
| nanargmin       |        6.060 |        0.680 |        1.897 |        6.102 |        8.464 |         ---- |
| nanargmax       |        3.810 |        0.703 |        2.009 |        5.882 |        8.535 |         ---- |
| cumsum          |       14.551 |        0.546 |         ---- |        7.360 |        6.478 |         ---- |
| cumprod         |         ---- |        0.518 |         ---- |        7.032 |        6.006 |         ---- |
| cummax          |         ---- |        0.762 |         ---- |        9.340 |        6.321 |         ---- |
| cummin          |         ---- |        0.740 |         ---- |        9.701 |        6.161 |         ---- |
| arbitrary       |      133.908 |        3.068 |         ---- |       77.878 |       17.107 |         ---- |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is the fastest of every row.

## Two million values

The same table for 2,000,000 values in 1,000 groups (`--size 2e6 --runs=2`). The fixed cost of a call weighs less, and the threads have more to share:

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.661 |        0.925 |         ---- |        5.118 |       25.062 |
| prod            |        3.493 |        0.952 |         ---- |       16.620 |       22.395 |
| sumofsquares    |        5.218 |        0.940 |         ---- |        5.598 |       35.278 |
| min             |        6.790 |        0.897 |         ---- |        5.077 |       23.364 |
| max             |        6.834 |        0.968 |         ---- |        5.102 |       23.433 |
| len             |        3.257 |        0.529 |        1.404 |        4.996 |       21.517 |
| nunique         |       88.749 |       11.591 |         ---- |       28.760 |      227.121 |
| all             |        7.562 |        1.213 |        5.753 |        5.360 |       25.545 |
| any             |       10.873 |        1.155 |        6.113 |        5.336 |       25.271 |
| anynan          |        4.377 |        0.913 |        5.969 |        4.884 |       24.308 |
| allnan          |        9.761 |        1.132 |        6.281 |        5.405 |       24.566 |
| mean            |        6.076 |        0.818 |         ---- |        5.548 |       26.344 |
| median          |       51.230 |        5.693 |         ---- |       11.833 |       59.089 |
| quantile        |       53.904 |        5.851 |         ---- |       11.594 |      122.145 |
| mode            |       99.089 |       11.948 |         ---- |       34.937 |      856.032 |
| trapezoid       |       15.217 |        2.560 |         ---- |       40.626 |         ---- |
| std             |       14.365 |        1.627 |         ---- |        5.581 |       29.024 |
| var             |       14.002 |        1.804 |         ---- |        5.873 |       28.594 |
| skew            |       37.967 |        4.005 |         ---- |        6.890 |       30.207 |
| kurt            |       37.354 |        3.972 |         ---- |        7.471 |       35.308 |
| first           |        7.081 |        0.663 |         ---- |        4.499 |       23.209 |
| last            |        3.474 |        0.630 |         ---- |        5.354 |       23.807 |
| argmax          |       11.207 |        1.117 |         ---- |       16.320 |       34.992 |
| argmin          |       20.571 |        0.996 |         ---- |       19.822 |       34.979 |
| sort            |      325.838 |       23.353 |         ---- |       34.840 |      801.726 |
| topk            |       75.481 |        5.696 |         ---- |       32.235 |      403.044 |
| array           |       32.467 |        6.563 |         ---- |       25.614 |       69.428 |
| nansum          |       17.266 |        0.894 |        7.207 |        9.710 |       24.202 |
| nanprod         |       17.490 |        0.924 |        7.103 |       17.617 |       21.250 |
| nansumofsquares |       18.328 |        0.944 |        6.945 |       31.886 |       37.082 |
| nanmin          |       20.146 |        1.397 |        7.746 |        9.214 |       26.307 |
| nanmax          |       20.151 |        1.534 |        8.170 |        9.687 |       26.005 |
| nanlen          |       11.133 |        0.813 |        6.932 |        5.083 |       21.030 |
| nannunique      |       74.664 |       11.093 |         ---- |       35.983 |      191.531 |
| nanall          |       20.915 |        1.411 |       20.353 |       16.058 |       43.260 |
| nanany          |       23.303 |        0.910 |       10.894 |       15.553 |       24.852 |
| nanmean         |       19.368 |        2.269 |        7.102 |        8.877 |       27.760 |
| nanmedian       |       66.353 |        7.524 |         ---- |       14.033 |       57.870 |
| nanquantile     |       70.289 |        7.538 |         ---- |       14.552 |      196.371 |
| nantrapezoid    |       26.882 |        7.453 |         ---- |       40.908 |         ---- |
| nanvar          |       25.738 |        3.130 |        7.625 |        9.666 |       26.544 |
| nanstd          |       25.555 |        3.062 |        7.781 |        9.559 |       26.845 |
| nanskew         |       49.736 |        4.635 |         ---- |       10.422 |       31.164 |
| nankurt         |       49.474 |        4.655 |         ---- |       11.162 |       35.964 |
| nanfirst        |       20.104 |        0.683 |        1.249 |        9.171 |       24.681 |
| nanlast         |       17.739 |        0.647 |        6.557 |        8.779 |       25.584 |
| nanargmin       |       26.071 |        2.641 |        7.915 |       21.933 |       46.075 |
| nanargmax       |       16.740 |        2.573 |        7.921 |       21.256 |       46.596 |
| cumsum          |       65.731 |        3.072 |         ---- |       28.301 |       24.435 |
| cumprod         |         ---- |        3.106 |         ---- |       27.442 |       24.692 |
| cummax          |         ---- |        3.632 |         ---- |       41.108 |       25.376 |
| cummin          |         ---- |        3.701 |         ---- |       38.649 |       25.804 |
| arbitrary       |      549.073 |       15.211 |         ---- |      326.931 |       93.905 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`). Few groups are long ones and the time goes into ordering them; many groups are short ones and the time goes into placing the values:

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       66.362 |        6.022 |        8.941 |      132.468 |
| 1000   |       69.325 |        5.376 |        8.091 |      145.113 |
| 10000  |       70.329 |        6.315 |       10.854 |      154.412 |
| 100000 |      160.177 |        7.208 |       23.226 |      216.624 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column orders a long group with a quicksort of the package - numba's own sort checks for `nan` in every comparison and took twice the time - and a short group by insertion in place.

## The temporal table

`--temporal` measures the functions that take `datetime64` and `timedelta64` values, one block of rows per dtype, for the two backends of this package only:

- 500,000 values in 1,000 groups as above, `datetime64[ns]` and `timedelta64[ns]`.
- The dates lie one day after the epoch, in a window as wide as the data is long; the durations stay below a millisecond, so no sum leaves `int64`.
- As in the numeric table, a fifth of the values are the tick `0`, and the `nan…` functions run on a copy where about 20% of the rest are `NaT`.
- A function a dtype refuses is left out of its block: the sums, the accumulations and the median belong to the durations alone, the moments to neither.

| function                |        numpy |        numba |
| ----------------------- | -----------: | -----------: |
| min datetime64          |        1.622 |        0.394 |
| max datetime64          |        1.325 |        0.405 |
| nanmin datetime64       |        4.866 |        0.476 |
| nanmax datetime64       |        4.362 |        0.518 |
| first datetime64        |        1.721 |        0.314 |
| last datetime64         |        0.814 |        0.318 |
| nanfirst datetime64     |        4.933 |        0.316 |
| nanlast datetime64      |        4.220 |        0.290 |
| argmin datetime64       |        4.752 |        0.443 |
| argmax datetime64       |        2.796 |        0.497 |
| nanargmin datetime64    |        8.168 |        0.698 |
| nanargmax datetime64    |        6.173 |        0.693 |
| len datetime64          |        0.780 |        0.221 |
| nanlen datetime64       |        4.186 |        0.274 |
| nunique datetime64      |       14.122 |        2.283 |
| nannunique datetime64   |       15.521 |        2.217 |
| all datetime64          |        1.804 |        0.818 |
| any datetime64          |        2.748 |        0.767 |
| allnan datetime64       |        2.202 |        0.354 |
| anynan datetime64       |        1.001 |        0.283 |
| mean datetime64         |        5.077 |        0.633 |
| nanmean datetime64      |        7.437 |        0.839 |
| quantile datetime64     |       40.878 |        1.600 |
| nanquantile datetime64  |       36.841 |        1.854 |
| mode datetime64         |       24.081 |        2.535 |
| sort datetime64         |       52.045 |        5.065 |
| array datetime64        |        6.704 |        6.852 |
| topk datetime64         |       12.184 |        1.723 |
| min timedelta64         |        1.626 |        0.380 |
| max timedelta64         |        1.313 |        0.409 |
| nanmin timedelta64      |        4.854 |        0.476 |
| nanmax timedelta64      |        4.385 |        0.530 |
| first timedelta64       |        1.766 |        0.316 |
| last timedelta64        |        0.827 |        0.310 |
| nanfirst timedelta64    |        4.945 |        0.313 |
| nanlast timedelta64     |        4.209 |        0.302 |
| argmin timedelta64      |        4.811 |        0.454 |
| argmax timedelta64      |        2.829 |        0.466 |
| nanargmin timedelta64   |        8.186 |        0.692 |
| nanargmax timedelta64   |        6.205 |        0.697 |
| len timedelta64         |        0.804 |        0.232 |
| nanlen timedelta64      |        4.193 |        0.288 |
| nunique timedelta64     |       14.082 |        2.284 |
| nannunique timedelta64  |       15.845 |        2.202 |
| all timedelta64         |        1.773 |        0.852 |
| any timedelta64         |        2.746 |        0.777 |
| allnan timedelta64      |        2.204 |        0.350 |
| anynan timedelta64      |        1.000 |        0.293 |
| mean timedelta64        |        4.950 |        0.593 |
| nanmean timedelta64     |        7.372 |        0.829 |
| quantile timedelta64    |       40.899 |        1.617 |
| nanquantile timedelta64 |       36.926 |        1.861 |
| mode timedelta64        |       24.946 |        2.534 |
| sort timedelta64        |       52.785 |        5.132 |
| array timedelta64       |        6.791 |        6.680 |
| topk timedelta64        |       12.087 |        1.713 |
| sum timedelta64         |        1.507 |        0.296 |
| nansum timedelta64      |        4.577 |        0.300 |
| cumsum timedelta64      |       12.162 |        0.686 |
| nancumsum timedelta64   |       53.009 |        0.692 |
| cummax timedelta64      |         ---- |        0.999 |
| cummin timedelta64      |         ---- |        0.898 |
| median timedelta64      |       40.019 |        1.552 |
| nanmedian timedelta64   |       35.712 |        1.825 |

The numba backend runs the temporal functions in the kernels of the numeric ones, on the values or their int64 ticks: the mean, the median and the quantile in exact integer arithmetic, `NaT` found like `nan`. The numpy backend computes the quantile of the ticks in Python, which is why it takes ten times its median.

## The calibration of the parallel path

Which calls of the numba backend run in parallel, and with how many threads, is decided by cost models whose constants were set by hand, on the cautious side of measurements on several machines (see the comments of `numpy_groupies/npg_numba/mt.py`). What a machine makes of them is shown by

```sh
python -m numpy_groupies.benchmarks.mt
```

It measures the parallel paths against the sequential ones over sizes, group counts and thread counts - the chunked reductions, the group operations (`median`, `sort`, `topk`, `mode`, `nunique`) and the gather - and holds the measurements against the models: the measured time beside the expected one, what the package chose against the best forced thread count, and the decisions the measurements disagree with. `--scaling` adds how a call scales with the threads, one process per thread count. The machine has to be idle; the tool reports the spread of the calls, and a spread of two and more makes a run worth little.

`python -m numpy_groupies.benchmarks --mt` shows the sum alone over forced thread counts, in the format of the tables above.

What the model rests on:

- A team never takes more threads than the physical cores, and never all hardware threads - a quarter stays free - unless the pool size is set by hand. A parallel region waits for its slowest thread: with one other busy process, a team of all six cpus of a six-core machine stalled a 0.4 ms region to 6 ms in one call of ten, a team of four was not held up.
- Every thread holds a state per group. Where the states of the threads fit the cache, a byte of state costs about one and a half bytes of data; where they do not, more than two threads never helped.
- Values far beyond the caches arrive at the bandwidth of the memory: ten million values of a cheap reduction reached 1.5 to 2.6 times the sequential speed with three or four threads, and no more with six.

The model was fitted on six-core machines and checked on sixteen cores of an AMD EPYC 9655P; for larger machines a run of the tool is worth it.
