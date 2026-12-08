# Benchmarks

Complete benchmark results for `aggregate`. A short summary is in the [README](../README.md#performance).

## Setup

- 500,000 indices, uniformly drawn from `[0, 1000)`.
- The values of `a` are uniform on `[0, 1)`, and everything above `0.8` is then set to `0`, so that there are falsy values for the boolean functions.
- For the `nan…` functions, of the remaining values those below `0.2` are set to `nan` (about 20%), leaving the rest on the interval `[0.2, 0.8]`. One group holds nothing but `nan`, and one holds none.
- Every participant answers what this package answers, and its answer is compared before its time is taken: a plain function answers a group that holds a `nan` with the `nan`, a `nan…` function leaves the `nan` out, a group of `nan` alone is a group without values. Where a library answers something else, its column pays for the difference with the means of that library, and where it has none, the cell is empty: `numbagg` has `nan` functions only, so its column is those, and of the plain functions the ones it answers on values that hold no `nan` by their making - the truth of the values, the flags of the `nan`, the count of the rows.
- A participant calls its library and nothing of this package: what the library checks, labels, hashes or sorts on its way belongs to its time, as the checks of this package belong to ours.
- Times in **milliseconds**, the fastest of ten passes of the table (`--repeat=5 --runs=10` of `numpy_groupies.benchmarks`), every cell measured five times and the fastest of the five counts. Lower is better. Two untimed calls precede the five of every cell - the one whose answer is compared, and one more: the threads of a pool spin for a moment after their region and sleep afterwards, and the first call after that would measure the waking up instead of the work. A single call can also be slower than the others - the threads of a pool wake up, the scheduler moves the work to another core - and the fastest of them is the one that measures the work and not the noise.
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
| min datetime64          |        1.614 |        0.444 |
| max datetime64          |        1.317 |        0.428 |
| nanmin datetime64       |        4.895 |        0.477 |
| nanmax datetime64       |        4.373 |        0.521 |
| first datetime64        |        1.729 |        0.351 |
| last datetime64         |        0.819 |        0.334 |
| nanfirst datetime64     |        4.960 |        0.342 |
| nanlast datetime64      |        4.261 |        0.317 |
| argmin datetime64       |        4.790 |        0.467 |
| argmax datetime64       |        2.862 |        0.490 |
| nanargmin datetime64    |        8.201 |        0.699 |
| nanargmax datetime64    |        6.236 |        0.732 |
| len datetime64          |        0.788 |        0.254 |
| nanlen datetime64       |        4.200 |        0.310 |
| nunique datetime64      |       14.438 |        2.297 |
| nannunique datetime64   |       16.055 |        2.238 |
| all datetime64          |        1.796 |        0.845 |
| any datetime64          |        2.766 |        0.763 |
| allnan datetime64       |        2.218 |        0.392 |
| anynan datetime64       |        1.000 |        0.320 |
| mean datetime64         |        5.156 |        0.651 |
| nanmean datetime64      |        7.474 |        0.852 |
| quantile datetime64     |       41.272 |        1.624 |
| nanquantile datetime64  |       37.128 |        1.956 |
| mode datetime64         |       25.457 |        2.553 |
| sort datetime64         |       52.609 |        7.371 |
| array datetime64        |        6.762 |        7.047 |
| topk datetime64         |       12.400 |        1.772 |
| min timedelta64         |        1.641 |        0.425 |
| max timedelta64         |        1.308 |        0.429 |
| nanmin timedelta64      |        4.878 |        0.476 |
| nanmax timedelta64      |        4.356 |        0.528 |
| first timedelta64       |        1.759 |        0.353 |
| last timedelta64        |        0.823 |        0.325 |
| nanfirst timedelta64    |        4.976 |        0.313 |
| nanlast timedelta64     |        4.194 |        0.314 |
| argmin timedelta64      |        4.770 |        0.440 |
| argmax timedelta64      |        2.826 |        0.511 |
| nanargmin timedelta64   |        8.165 |        0.697 |
| nanargmax timedelta64   |        6.220 |        0.717 |
| len timedelta64         |        0.778 |        0.238 |
| nanlen timedelta64      |        4.192 |        0.305 |
| nunique timedelta64     |       13.829 |        2.305 |
| nannunique timedelta64  |       15.978 |        2.199 |
| all timedelta64         |        1.766 |        0.858 |
| any timedelta64         |        2.761 |        0.797 |
| allnan timedelta64      |        2.215 |        0.377 |
| anynan timedelta64      |        1.003 |        0.322 |
| mean timedelta64        |        5.033 |        0.620 |
| nanmean timedelta64     |        7.526 |        0.838 |
| quantile timedelta64    |       40.472 |        1.609 |
| nanquantile timedelta64 |       37.273 |        1.863 |
| mode timedelta64        |       25.178 |        2.542 |
| sort timedelta64        |       51.986 |        7.397 |
| array timedelta64       |        6.559 |        6.888 |
| topk timedelta64        |       12.059 |        1.693 |
| sum timedelta64         |        1.555 |        0.350 |
| nansum timedelta64      |        4.649 |        0.349 |
| cumsum timedelta64      |       12.979 |        0.698 |
| nancumsum timedelta64   |       53.799 |        0.701 |
| cummax timedelta64      |         ---- |        1.015 |
| cummin timedelta64      |         ---- |        0.922 |
| median timedelta64      |       39.690 |        1.591 |
| nanmedian timedelta64   |       35.781 |        1.788 |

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
| sum             |        0.891 |        0.264 |         ---- |        2.270 |        6.737 |        0.879 |
| prod            |        0.865 |        0.241 |         ---- |        4.611 |        6.032 |        0.870 |
| sumofsquares    |        1.059 |        0.236 |         ---- |        2.473 |        6.994 |         ---- |
| min             |        1.667 |        0.355 |         ---- |        2.054 |        6.183 |        1.699 |
| max             |        1.660 |        0.342 |         ---- |        2.268 |        6.362 |        1.669 |
| len             |        0.804 |        0.202 |        0.351 |        2.120 |        5.494 |        0.898 |
| nunique         |       15.020 |        2.578 |         ---- |        8.286 |       35.374 |         ---- |
| all             |        1.754 |        0.325 |        1.293 |        2.150 |        6.738 |        7.586 |
| any             |        2.444 |        0.270 |        1.367 |        2.559 |        6.648 |        5.127 |
| anynan          |        0.814 |        0.272 |        1.310 |        2.155 |        6.458 |        5.197 |
| allnan          |        1.994 |        0.331 |        1.373 |        2.199 |        6.350 |        7.504 |
| mean            |        1.475 |        0.309 |         ---- |        1.992 |        7.081 |         ---- |
| median          |       11.649 |        1.481 |         ---- |        3.477 |       14.366 |         ---- |
| quantile        |       14.243 |        1.548 |         ---- |        3.425 |       22.448 |         ---- |
| mode            |       25.083 |        2.837 |         ---- |        8.292 |      145.533 |         ---- |
| trapezoid       |        3.712 |        0.584 |         ---- |        8.710 |         ---- |         ---- |
| std             |        3.003 |        0.439 |         ---- |        2.309 |        7.654 |         ---- |
| var             |        3.092 |        0.460 |         ---- |        2.395 |        7.543 |         ---- |
| skew            |        7.647 |        1.106 |         ---- |        2.808 |        7.836 |         ---- |
| kurt            |        7.687 |        1.082 |         ---- |        3.725 |        8.993 |         ---- |
| first           |        1.741 |        0.224 |         ---- |        2.079 |        6.199 |         ---- |
| last            |        0.835 |        0.209 |         ---- |        2.110 |        6.371 |         ---- |
| argmax          |        2.566 |        0.363 |         ---- |        5.174 |        7.673 |         ---- |
| argmin          |        4.759 |        0.303 |         ---- |        4.988 |        7.670 |         ---- |
| sort            |       69.958 |        9.259 |         ---- |        8.444 |      146.231 |         ---- |
| topk            |       13.714 |        1.497 |         ---- |        8.896 |       76.879 |         ---- |
| array           |        6.494 |        1.907 |         ---- |        6.823 |       12.463 |         ---- |
| nansum          |        4.152 |        0.252 |        1.759 |        4.130 |        7.469 |         ---- |
| nanprod         |        4.086 |        0.253 |        1.755 |        4.764 |        6.657 |         ---- |
| nansumofsquares |        4.276 |        0.261 |        1.751 |        7.919 |        7.707 |         ---- |
| nanmin          |        4.756 |        0.397 |        1.942 |        4.076 |        7.162 |         ---- |
| nanmax          |        4.745 |        0.452 |        2.023 |        4.174 |        7.217 |         ---- |
| nanlen          |        2.422 |        0.246 |        1.705 |        2.056 |        5.667 |         ---- |
| nannunique      |       15.899 |        2.524 |         ---- |        9.408 |       33.703 |         ---- |
| nanall          |        4.780 |        0.414 |        5.065 |        4.410 |        9.234 |         ---- |
| nanany          |        5.575 |        0.263 |        2.664 |        4.306 |        7.092 |         ---- |
| nanmean         |        4.568 |        0.620 |        1.735 |        3.763 |        7.896 |         ---- |
| nanmedian       |       13.710 |        1.952 |         ---- |        3.953 |       14.309 |         ---- |
| nanquantile     |       16.651 |        2.023 |         ---- |        4.062 |       40.320 |         ---- |
| nantrapezoid    |        6.479 |        1.830 |         ---- |        9.874 |         ---- |         ---- |
| nanvar          |        5.961 |        0.849 |        1.933 |        4.268 |        8.269 |         ---- |
| nanstd          |        5.943 |        0.834 |        1.917 |        3.604 |        8.213 |         ---- |
| nanskew         |       10.148 |        1.230 |         ---- |        4.423 |        8.506 |         ---- |
| nankurt         |       10.041 |        1.238 |         ---- |        4.435 |        9.383 |         ---- |
| nanfirst        |        4.793 |        0.237 |        0.322 |        3.837 |        6.783 |         ---- |
| nanlast         |        4.136 |        0.214 |        1.604 |        3.748 |        6.947 |         ---- |
| nanargmin       |        6.113 |        0.710 |        1.952 |        6.737 |        8.596 |         ---- |
| nanargmax       |        3.850 |        0.732 |        2.023 |        6.054 |        8.589 |         ---- |
| cumsum          |       15.161 |        0.527 |         ---- |        7.949 |        6.830 |         ---- |
| cumprod         |         ---- |        0.530 |         ---- |        7.628 |        6.498 |         ---- |
| cummax          |         ---- |        0.762 |         ---- |       10.138 |        6.749 |         ---- |
| cummin          |         ---- |        0.752 |         ---- |        9.524 |        6.753 |         ---- |
| arbitrary       |      111.519 |        3.237 |         ---- |       77.483 |       17.413 |         ---- |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is the fastest of every row but one: `polars` orders the values of a thousand groups in 8.4 ms, with all six hardware threads, where the `numba` column takes 9.3 ms with three - see the sort over the group counts below.

## Two million values

The same table for four times the values - 2,000,000 in 1,000 groups, `--size 2e6 --runs=2`, the fastest of two passes. The fixed costs of a call weigh less here, and the threads have more to share:

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.740 |        0.821 |         ---- |        5.363 |       25.906 |
| prod            |        3.656 |        1.151 |         ---- |       18.142 |       23.187 |
| sumofsquares    |        5.073 |        1.010 |         ---- |        5.771 |       39.724 |
| min             |        7.197 |        1.068 |         ---- |        5.118 |       20.817 |
| max             |        6.988 |        1.125 |         ---- |        5.691 |       20.792 |
| len             |        3.243 |        0.677 |        1.390 |        4.956 |       18.718 |
| nunique         |       89.208 |       11.474 |         ---- |       29.057 |      223.051 |
| all             |        7.491 |        1.782 |        5.732 |        5.797 |       22.937 |
| any             |       10.965 |        1.132 |        6.053 |        5.344 |       22.533 |
| anynan          |        4.488 |        1.000 |        5.888 |        5.324 |       19.187 |
| allnan          |        9.485 |        1.287 |        6.093 |        5.432 |       19.080 |
| mean            |        6.172 |        1.090 |         ---- |        5.239 |       23.681 |
| median          |       47.358 |        5.572 |         ---- |       11.756 |       54.803 |
| quantile        |       50.330 |        5.496 |         ---- |       12.261 |      119.118 |
| mode            |       97.235 |       11.858 |         ---- |       34.784 |      833.531 |
| trapezoid       |       15.109 |        2.596 |         ---- |       42.606 |         ---- |
| std             |       13.830 |        1.649 |         ---- |        5.441 |       26.282 |
| var             |       13.810 |        1.506 |         ---- |        5.596 |       25.524 |
| skew            |       36.095 |        4.012 |         ---- |        7.675 |       27.154 |
| kurt            |       37.324 |        4.191 |         ---- |        8.405 |       31.145 |
| first           |        7.027 |        0.746 |         ---- |        4.500 |       20.493 |
| last            |        3.556 |        0.695 |         ---- |        5.083 |       20.457 |
| argmax          |       10.680 |        1.098 |         ---- |       16.201 |       37.987 |
| argmin          |       20.551 |        0.982 |         ---- |       20.946 |       37.197 |
| sort            |      323.903 |       43.376 |         ---- |       32.561 |      823.650 |
| topk            |       73.503 |        5.353 |         ---- |       33.620 |      412.107 |
| array           |       31.362 |        6.447 |         ---- |       24.485 |       73.278 |
| nansum          |       17.352 |        0.692 |        7.237 |        9.279 |       24.977 |
| nanprod         |       17.459 |        0.770 |        7.392 |       20.700 |       20.859 |
| nansumofsquares |       18.966 |        1.452 |        7.293 |       32.939 |       42.624 |
| nanmin          |       20.167 |        1.311 |        8.341 |        9.606 |       23.884 |
| nanmax          |       19.971 |        1.556 |        8.404 |        9.892 |       23.874 |
| nanlen          |       10.811 |        0.752 |        7.040 |        5.652 |       18.242 |
| nannunique      |       77.268 |       11.138 |         ---- |       33.746 |      179.661 |
| nanall          |       20.227 |        1.517 |       20.311 |       14.838 |       46.364 |
| nanany          |       23.965 |        0.918 |       10.857 |       14.996 |       23.202 |
| nanmean         |       19.465 |        2.512 |        7.025 |        9.404 |       25.419 |
| nanmedian       |       68.940 |        8.065 |         ---- |       13.952 |       55.919 |
| nanquantile     |       68.261 |        7.259 |         ---- |       14.212 |      196.497 |
| nantrapezoid    |       26.638 |        7.409 |         ---- |       43.883 |         ---- |
| nanvar          |       25.494 |        3.154 |        7.989 |        9.087 |       27.075 |
| nanstd          |       25.678 |        3.150 |        7.829 |       10.873 |       26.779 |
| nanskew         |       49.654 |        4.989 |         ---- |       12.738 |       28.956 |
| nankurt         |       49.624 |        4.804 |         ---- |       11.770 |       33.174 |
| nanfirst        |       19.952 |        0.657 |        1.254 |        8.648 |       22.556 |
| nanlast         |       17.403 |        0.842 |        6.524 |        8.955 |       23.163 |
| nanargmin       |       25.762 |        2.547 |        8.005 |       21.605 |       46.939 |
| nanargmax       |       16.812 |        2.561 |        7.981 |       24.115 |       48.131 |
| cumsum          |       67.351 |        3.099 |         ---- |       29.449 |       24.059 |
| cumprod         |         ---- |        2.999 |         ---- |       29.418 |       27.090 |
| cummax          |         ---- |        3.768 |         ---- |       41.417 |       25.854 |
| cummin          |         ---- |        3.834 |         ---- |       42.862 |       25.252 |
| arbitrary       |      538.840 |       15.548 |         ---- |      370.174 |      101.321 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures the `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`). The fewer the groups, the longer each of them is and the more of the time is the ordering itself; the more groups, the more of it is the placing of the values:

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       67.245 |       12.156 |        9.242 |      134.462 |
| 1000   |       69.697 |        9.283 |        8.652 |      144.542 |
| 10000  |       69.868 |        7.986 |       11.258 |      155.111 |
| 100000 |      160.598 |        7.050 |       27.035 |      217.630 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

With few and long groups `polars` is the faster one, with many and short ones the `numba` column is.
