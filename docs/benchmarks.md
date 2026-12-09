# Benchmarks

Complete benchmark results for `aggregate`. A short summary is in the [README](../README.md#performance).

## Setup

- 500,000 indices, uniformly drawn from `[0, 1000)`.
- The values of `a` are uniform on `[0, 1)`, and everything above `0.8` is then set to `0`, so that there are falsy values for the boolean functions.
- For the `nan…` functions, of the remaining values those below `0.2` are set to `nan` (about 20%), leaving the rest on the interval `[0.2, 0.8]`. One group holds nothing but `nan`, and one holds none.
- Every participant answers what this package answers, and its answer is compared before its time is taken: a plain function answers a group that holds a `nan` with the `nan`, a `nan…` function leaves the `nan` out, a group of `nan` alone is a group without values. Where a library answers something else, its column pays for the difference with the means of that library, and where it has none, the cell is empty: `numbagg` has `nan` functions only, so its column is those, and of the plain functions the ones it answers on values that hold no `nan` by their making - the truth of the values, the flags of the `nan`, the count of the rows.
- A participant calls its library and nothing of this package: what the library checks, labels, hashes or sorts on its way belongs to its time, as the checks of this package belong to ours.
- Times in **milliseconds**, the fastest of ten passes of the table (`--repeat=10 --runs=10` of `numpy_groupies.benchmarks`), every cell measured ten times in a row and the fastest of the ten counts. Lower is better. An untimed call precedes them, the one whose answer is compared. A single call can be slower than the others - the threads of a pool wake up, the scheduler moves the work to another core, a parallel implementation needs a few calls in a row before it runs at its speed - and the fastest of them is the one that measures the work and not the noise.
- The `numpy` and `numba` columns are the two backends of this package - the pure numpy one and the compiled one. The `numba` one is optimized as far as we could get it: it uses the threads of the machine where that pays for itself, and it falls back to a single thread where it does not. Its team is no more than the physical cores: on the machine of this table three, of six hardware threads - the other participants take the threads they ask for themselves. The other columns are the group-by machinery of the libraries of the same name and numpy's own `ufunc.at` - reference implementations for the comparison, not backends of this package.
- The conditions are meant to be the same for every participant: the same data, the same arguments, the same machine, and the threads of the machine are as much theirs as ours: `polars` works with its pool of all the hardware threads, `pandas`, `numbagg` - whose grouped reductions have nothing to split on flat values - and `ufunc.at` work on one, and the line below the table names the counts. What a participant has to build around the data before it can work on it is its own business, and part of its time.
- The positions of the extremes are the first ones of a tie in every column. `arg_min` and `arg_max` of polars name any position of a tie since polars 2.2, and the data holds many zeros, so the polars column orders the positions of a group by its values and takes the first.
- The `nunique` counts the distinct values of a group in a hash table, which needs no ordering of the values and so is linear in their number. The counts of the groups are cut into ranges for the threads, like the order statistics.
- The row `arbitrary` is a function of the caller's own in python. The `numba` column compiles it, and so does the `pandas` column with the numba engine of pandas; `polars` and the `numpy` column run it in the interpreter.
- The machine and the software are named in the line below the table.

Absolute numbers depend heavily on the machine, Python and library versions, so rely on the ratios between columns rather than on the values. On shared machines single runs wobble, so `--runs=10` measures everything ten times and reports the fastest measurement of each cell. Re-run on your own hardware, from the repository root:

```sh
python -m numpy_groupies.benchmarks --ufunc --numbagg --pandas --polars --runs=10
```

The participants get the data as it is - they must not write into it, since that would change the results of the runs that follow. The benchmark checks the data after every function, undoes a change if there was one and reports the row as not measured.

## The temporal table

`--temporal` measures the functions that take `datetime64` and `timedelta64` values instead of the numeric table, one block of rows per dtype. The table holds the two backends of this package alone - the other libraries are not measured on temporal values:

- 500,000 indices as above; the values are `datetime64[ns]` and `timedelta64[ns]` ticks.
- The datetime values gather one day after the epoch, spread over a window as wide as the data is long: close enough that the mean of the ticks stays on the exact fast path of its kernel even with the falsy values in the group, and wide enough that `nunique` and `sort` see distinct values.
- The durations stay below a millisecond, so that the sums and the accumulations of every group stay inside `int64` - the table measures the work, not a wraparound.
- As in the numeric table, everything above a fifth of the window is set to the tick `0` (the falsy values of the boolean functions), and for the `nan…` functions about 20% of the remaining values are `NaT`.
- The functions a dtype refuses are left out of its block: the sum and the accumulations belong to the durations alone, the median does too - numpy adds two middles and has no addition of datetime64 values - while the quantile and the percentile numpy computes of both, so they are in the block of the datetime64 values as well. The moments belong to neither. `--funcs` narrows both blocks by name, and a name neither dtype knows is an error.

The result of a run on the machine of the numeric table (same conditions, `--runs=10`, milliseconds, lower is better):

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

The kernels of the temporal rows are the ones of the numeric table working on the values or their ticks: the selection of the extrema, the positions, the counts and the truth of the values orders them and finds their `NaT` as it finds a nan, the sums and the accumulations of the durations add in the compiled code, the mean and the median of the ticks answer in exact int64 arithmetic, the topk of the ticks selects the wanted ones out of the ticks of every group, and the quantile of the ticks interpolates the way numpy interpolates it - the difference of the two ticks it falls between is a duration, its product with the fraction is truncated towards zero, and the answer is a tick again. The numba backend compiles all of it: the quantile of the ticks runs in a kernel of its own, with the same counting sort and the same selection the median uses, and all five methods of numpy are in it. The numpy backend is the reference implementation and computes the quantile of the ticks in python - that is why its quantile takes ten times the time of the median. The nan variants sit at the level of their float counterparts: the check of the NaT costs what the check of the nan costs.

## The calibration of the parallel path

Which calls of the numba kernels take the parallel path, and with how many
threads, is decided by cost models with constants that were set by hand on
the cautious side of what several machines measured. What a machine makes of
them is measured by a tool of its own:

```sh
python -m numpy_groupies.benchmarks.mt
```

The tool measures the parallel paths against the sequential ones over a grid
of sizes, group counts and thread counts - the chunked path (the sum, the
count, the minimum, the mean and the std), the group path (the median, the
sort, the topk, the mode and the number of the distinct values) and the
gather - and holds the measurements against the models of the package. It
writes no file: its output is the result.

For the chunked path every case is called sequentially, with every thread
count forced, and the way the package calls it by itself. The report shows

- the measured time beside the one the model expects, by thread count and by
  regime - the values in the caches or beyond them, the states of the threads
  small, in the cache or beyond it. These are the regimes the constants of the
  model stand for, so a regime the model is off in names the constant;
- what the plan of the package took by itself, against the sequential path and
  against the best of the forced thread counts;
- the decisions of the package the measurements disagree with.

For the group path it fits the constants of the model to the measurements and
prints them beside the ones the package carries.

The table of the thread counts of the benchmark suite shows the same forced
counts for the sum alone, in the format of the other tables:

```sh
python -m numpy_groupies.benchmarks --mt
```

The constants of `numpy_groupies/npg_numba/mt.py` say where they were
measured: the thread plan on forced thread counts of two machines with six
cores and twelve hardware threads (one to twelve threads, eight operations,
a hundred thousand to a hundred million values in ten to ten million
groups), quiet and with one and three cores busy with another process. Three
things came out of it, and the model is built on them:

- A team never exceeds the physical cores and never takes all the hardware
  threads - a quarter of them stays free, one at least, where the cores are
  all there are - unless the caller sets the size of the pool by hand. A
  region waits for its slowest thread, and the chunks of a region are handed
  out once; the scheduler moves a thread past a busy cpu only where a free
  one is left. On six cpus without a second hardware thread and one of them
  busy, a region of 0.4 ms took 6 ms in one call of ten with a team of six,
  3.4 ms in one of a hundred with five, and was not held up with four. Twelve threads on six cores
  brought the cheap operations nothing, and with one other busy process a
  team of twelve took up to 160 times the sequential time - a team of six
  was not held up.
- Every thread holds a state of a cell per group. Where the states of the
  threads fit the cache together, a byte of state costs about one and a half
  bytes of data; where they do not, more than two threads were never better
  than two, and two only pay with many values a group.
- Values far beyond the caches arrive at the bandwidth of the memory: ten
  million values of a cheap operation reached 1.5 to 2.6 times the
  sequential speed with three or four threads, and no more with six.

The model was fitted on six cores and checked on sixteen cores of a server
(AMD EPYC 9655P). On a machine of many cores it uses the cores where the
values come out of the caches; for values beyond them it takes the bandwidth
of the memory to grow by a third of a core per core - the sixteen cores
reached more than that, and beyond them nothing was measured, so a machine
of many cores is worth a run of the table above.

Every kernel is measured twice: warm (the threads of the pool awake, which
is the state of a workload that is called in a loop) and cold (the pool
asleep, which is what a program that calls a kernel once pays). The
difference is the waking of the threads - about twenty times the cost of the
region itself, and the reason the floors of the model are what they are.

The machine has to be idle: the tool reports the spread between the fastest
call and the median of the calls, and a spread of two and more means that
the numbers of that run are worth little.

How the parallel path scales with the number of the threads is a question of
its own, and the tool answers it with `--scaling` - every thread count gets
a process of its own, because the threads of the pool spin after a region
and they disturb the measurement of the next one in the same process:

```sh
python -m numpy_groupies.benchmarks.mt --scaling
```

`--funcs min,max` measures the named functions only, instead of all of them. `--threads N` sets the size of the pool of the numba kernels by hand, and a pool set by hand is taken at its word. Without it a call takes no more threads than the machine has physical cores, and never all of its hardware threads. See `--help` for further options. `----` in the table below means the implementation has no such function - or, for the participants, none that answers what this package answers.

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

The `numba` column is the fastest of every row. The sort orders the values of a group with a quicksort of its own - the library sort of numba is a quicksort with a branch and a `nan` check in every comparison, and took twice the time over long groups.

## Two million values

The same table for four times the values - 2,000,000 in 1,000 groups, `--size 2e6 --runs=2`, the fastest of two passes. The fixed costs of a call weigh less here, and the threads have more to share:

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

`--sort` measures the `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`). The fewer the groups, the longer each of them is and the more of the time is the ordering itself; the more groups, the more of it is the placing of the values:

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       66.362 |        6.022 |        8.941 |      132.468 |
| 1000   |       69.325 |        5.376 |        8.091 |      145.113 |
| 10000  |       70.329 |        6.315 |       10.854 |      154.412 |
| 100000 |      160.177 |        7.208 |       23.226 |      216.624 |

*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is ahead at every count: the long groups are ordered by the quicksort of the package, the short ones by insertion where they are.
