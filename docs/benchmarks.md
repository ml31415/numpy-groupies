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
| min datetime64          |        1.611 |        0.414 |
| max datetime64          |        1.313 |        0.447 |
| nanmin datetime64       |        4.883 |        0.487 |
| nanmax datetime64       |        4.374 |        0.521 |
| first datetime64        |        1.738 |        0.350 |
| last datetime64         |        0.821 |        0.325 |
| nanfirst datetime64     |        4.931 |        0.322 |
| nanlast datetime64      |        4.252 |        0.300 |
| argmin datetime64       |        4.781 |        0.467 |
| argmax datetime64       |        2.798 |        0.500 |
| nanargmin datetime64    |        8.069 |        0.719 |
| nanargmax datetime64    |        6.203 |        0.714 |
| len datetime64          |        0.781 |        0.241 |
| nanlen datetime64       |        4.178 |        0.298 |
| nunique datetime64      |       14.227 |        2.308 |
| nannunique datetime64   |       16.048 |        2.231 |
| all datetime64          |        1.800 |        0.851 |
| any datetime64          |        2.769 |        0.779 |
| allnan datetime64       |        2.205 |        0.394 |
| anynan datetime64       |        1.005 |        0.311 |
| mean datetime64         |        5.086 |        0.628 |
| nanmean datetime64      |        7.578 |        0.848 |
| quantile datetime64     |       40.850 |        1.642 |
| nanquantile datetime64  |       37.387 |        1.875 |
| mode datetime64         |       25.406 |        2.560 |
| sort datetime64         |       52.320 |        5.102 |
| array datetime64        |        7.090 |        7.008 |
| topk datetime64         |       12.382 |        1.759 |
| min timedelta64         |        1.630 |        0.411 |
| max timedelta64         |        1.321 |        0.430 |
| nanmin timedelta64      |        4.867 |        0.494 |
| nanmax timedelta64      |        4.373 |        0.540 |
| first timedelta64       |        1.733 |        0.345 |
| last timedelta64        |        0.831 |        0.333 |
| nanfirst timedelta64    |        4.991 |        0.317 |
| nanlast timedelta64     |        4.244 |        0.321 |
| argmin timedelta64      |        4.800 |        0.466 |
| argmax timedelta64      |        2.844 |        0.488 |
| nanargmin timedelta64   |        8.191 |        0.708 |
| nanargmax timedelta64   |        6.282 |        0.709 |
| len timedelta64         |        0.783 |        0.240 |
| nanlen timedelta64      |        4.201 |        0.314 |
| nunique timedelta64     |       14.184 |        2.297 |
| nannunique timedelta64  |       15.608 |        2.214 |
| all timedelta64         |        1.786 |        0.847 |
| any timedelta64         |        2.755 |        0.779 |
| allnan timedelta64      |        2.201 |        0.399 |
| anynan timedelta64      |        0.999 |        0.334 |
| mean timedelta64        |        4.995 |        0.604 |
| nanmean timedelta64     |        7.321 |        0.822 |
| quantile timedelta64    |       40.666 |        1.596 |
| nanquantile timedelta64 |       36.980 |        1.881 |
| mode timedelta64        |       24.747 |        2.590 |
| sort timedelta64        |       52.700 |        5.070 |
| array timedelta64       |        6.522 |        6.878 |
| topk timedelta64        |       11.920 |        1.718 |
| sum timedelta64         |        1.550 |        0.340 |
| nansum timedelta64      |        4.582 |        0.342 |
| cumsum timedelta64      |       12.632 |        0.684 |
| nancumsum timedelta64   |       53.306 |        0.687 |
| cummax timedelta64      |         ---- |        0.984 |
| cummin timedelta64      |         ---- |        0.868 |
| median timedelta64      |       39.757 |        1.564 |
| nanmedian timedelta64   |       35.911 |        1.807 |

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
| sum             |        0.904 |        0.304 |         ---- |        2.198 |        6.117 |        0.729 |
| prod            |        0.873 |        0.260 |         ---- |        4.749 |        5.341 |        0.732 |
| sumofsquares    |        1.032 |        0.293 |         ---- |        2.466 |        6.338 |         ---- |
| min             |        1.684 |        0.364 |         ---- |        2.385 |        5.603 |        1.524 |
| max             |        1.667 |        0.349 |         ---- |        2.098 |        5.799 |        1.530 |
| len             |        0.806 |        0.225 |        0.353 |        2.202 |        4.960 |        0.770 |
| nunique         |       14.796 |        2.573 |         ---- |        9.512 |       34.663 |         ---- |
| all             |        1.765 |        0.355 |        1.330 |        2.209 |        6.089 |        7.452 |
| any             |        2.445 |        0.294 |        1.387 |        2.237 |        6.115 |        5.019 |
| anynan          |        0.845 |        0.291 |        1.292 |        2.165 |        5.925 |        5.000 |
| allnan          |        2.039 |        0.355 |        1.374 |        2.025 |        5.924 |        7.354 |
| mean            |        1.513 |        0.330 |         ---- |        2.053 |        6.482 |         ---- |
| median          |       11.670 |        1.489 |         ---- |        3.197 |       14.167 |         ---- |
| quantile        |       15.063 |        1.560 |         ---- |        3.541 |       22.343 |         ---- |
| mode            |       25.913 |        2.860 |         ---- |        8.365 |      147.965 |         ---- |
| trapezoid       |        3.780 |        0.591 |         ---- |        9.867 |         ---- |         ---- |
| std             |        3.090 |        0.474 |         ---- |        2.742 |        7.115 |         ---- |
| var             |        3.111 |        0.455 |         ---- |        2.194 |        7.012 |         ---- |
| skew            |        7.878 |        1.100 |         ---- |        3.520 |        7.264 |         ---- |
| kurt            |        7.759 |        1.093 |         ---- |        3.647 |        8.473 |         ---- |
| first           |        1.717 |        0.233 |         ---- |        2.252 |        5.672 |         ---- |
| last            |        0.831 |        0.254 |         ---- |        1.908 |        5.837 |         ---- |
| argmax          |        2.605 |        0.381 |         ---- |        4.968 |        7.458 |         ---- |
| argmin          |        4.886 |        0.305 |         ---- |        5.461 |        7.386 |         ---- |
| sort            |       71.337 |        5.485 |         ---- |        8.297 |      148.664 |         ---- |
| topk            |       13.881 |        1.571 |         ---- |        9.657 |       78.645 |         ---- |
| array           |        7.086 |        1.897 |         ---- |        7.251 |       12.041 |         ---- |
| nansum          |        4.204 |        0.274 |        1.772 |        4.478 |        6.880 |         ---- |
| nanprod         |        4.150 |        0.269 |        1.775 |        5.044 |        6.104 |         ---- |
| nansumofsquares |        4.249 |        0.276 |        1.749 |        7.598 |        7.043 |         ---- |
| nanmin          |        4.773 |        0.397 |        1.947 |        4.100 |        6.450 |         ---- |
| nanmax          |        4.813 |        0.470 |        2.071 |        4.078 |        6.540 |         ---- |
| nanlen          |        2.421 |        0.306 |        1.706 |        2.205 |        5.223 |         ---- |
| nannunique      |       15.955 |        2.556 |         ---- |        9.732 |       34.046 |         ---- |
| nanall          |        4.877 |        0.390 |        5.033 |        4.659 |        8.645 |         ---- |
| nanany          |        5.735 |        0.270 |        2.681 |        4.959 |        6.510 |         ---- |
| nanmean         |        4.648 |        0.612 |        1.749 |        4.245 |        7.414 |         ---- |
| nanmedian       |       14.508 |        1.979 |         ---- |        4.199 |       14.339 |         ---- |
| nanquantile     |       16.559 |        2.037 |         ---- |        4.079 |       40.210 |         ---- |
| nantrapezoid    |        6.585 |        1.842 |         ---- |       10.010 |         ---- |         ---- |
| nanvar          |        6.107 |        0.864 |        1.916 |        4.571 |        7.765 |         ---- |
| nanstd          |        6.128 |        0.836 |        1.893 |        4.461 |        7.695 |         ---- |
| nanskew         |       10.074 |        1.262 |         ---- |        4.889 |        7.910 |         ---- |
| nankurt         |        9.924 |        1.247 |         ---- |        4.706 |        8.875 |         ---- |
| nanfirst        |        4.831 |        0.232 |        0.340 |        3.770 |        6.340 |         ---- |
| nanlast         |        4.121 |        0.260 |        1.595 |        3.606 |        6.492 |         ---- |
| nanargmin       |        6.182 |        0.698 |        1.972 |        6.672 |        8.501 |         ---- |
| nanargmax       |        3.847 |        0.731 |        2.033 |        5.665 |        8.723 |         ---- |
| cumsum          |       14.568 |        0.544 |         ---- |        7.950 |        6.654 |         ---- |
| cumprod         |         ---- |        0.525 |         ---- |        7.628 |        6.412 |         ---- |
| cummax          |         ---- |        0.772 |         ---- |       10.660 |        6.262 |         ---- |
| cummin          |         ---- |        0.763 |         ---- |       10.273 |        6.218 |         ---- |
| arbitrary       |      113.877 |        3.172 |         ---- |       77.532 |       17.562 |         ---- |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is the fastest of every row. The sort orders the values of a group with a quicksort of its own - the library sort of numba is a quicksort with a branch and a `nan` check in every comparison, and took twice the time over long groups.

## Two million values

The same table for four times the values - 2,000,000 in 1,000 groups, `--size 2e6 --runs=2`, the fastest of two passes. The fixed costs of a call weigh less here, and the threads have more to share:

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        3.792 |        1.087 |         ---- |        5.514 |       27.097 |
| prod            |        3.860 |        0.743 |         ---- |       19.127 |       24.193 |
| sumofsquares    |        5.582 |        0.888 |         ---- |        5.868 |       35.232 |
| min             |        7.002 |        1.417 |         ---- |        5.261 |       25.378 |
| max             |        6.913 |        1.277 |         ---- |        5.871 |       25.631 |
| len             |        3.292 |        0.753 |        1.421 |        5.158 |       22.941 |
| nunique         |       97.341 |       11.375 |         ---- |       32.781 |      238.874 |
| all             |        8.103 |        1.298 |        5.924 |        5.583 |       28.149 |
| any             |       11.428 |        1.225 |        6.189 |        5.810 |       27.960 |
| anynan          |        4.449 |        1.061 |        6.032 |        5.168 |       27.001 |
| allnan          |       10.068 |        1.218 |        6.377 |        5.687 |       26.701 |
| mean            |        6.367 |        1.017 |         ---- |        5.013 |       28.620 |
| median          |       52.208 |        5.956 |         ---- |       12.045 |       63.762 |
| quantile        |       53.540 |        6.031 |         ---- |       12.011 |      131.266 |
| mode            |      107.743 |       12.390 |         ---- |       37.117 |      896.429 |
| trapezoid       |       15.263 |        2.464 |         ---- |       43.428 |         ---- |
| std             |       14.156 |        1.680 |         ---- |        4.973 |       30.251 |
| var             |       14.762 |        1.573 |         ---- |        5.814 |       30.079 |
| skew            |       39.675 |        3.880 |         ---- |        8.180 |       30.712 |
| kurt            |       37.775 |        3.978 |         ---- |        8.103 |       35.684 |
| first           |        7.317 |        0.798 |         ---- |        5.052 |       23.935 |
| last            |        3.838 |        0.840 |         ---- |        5.843 |       24.488 |
| argmax          |       11.560 |        1.133 |         ---- |       16.640 |       36.964 |
| argmin          |       21.303 |        1.116 |         ---- |       18.093 |       36.361 |
| sort            |      331.034 |       24.144 |         ---- |       38.547 |      844.803 |
| topk            |       79.902 |        5.713 |         ---- |       32.855 |      418.011 |
| array           |       32.541 |        6.656 |         ---- |       28.425 |       84.223 |
| nansum          |       17.726 |        1.215 |        7.405 |       11.066 |       26.218 |
| nanprod         |       17.567 |        0.785 |        7.228 |       22.103 |       23.444 |
| nansumofsquares |       18.767 |        0.845 |        7.311 |       36.051 |       38.990 |
| nanmin          |       20.707 |        1.342 |        8.432 |       10.204 |       30.002 |
| nanmax          |       20.572 |        1.753 |        8.500 |        9.627 |       30.811 |
| nanlen          |       11.166 |        1.135 |        7.108 |        5.300 |       22.694 |
| nannunique      |       81.438 |       10.753 |         ---- |       37.400 |      194.674 |
| nanall          |       22.564 |        1.520 |       20.592 |       15.435 |       45.645 |
| nanany          |       24.013 |        0.972 |       10.987 |       15.362 |       27.913 |
| nanmean         |       19.686 |        2.407 |        7.300 |        9.502 |       32.019 |
| nanmedian       |       67.981 |        7.272 |         ---- |       15.406 |       63.712 |
| nanquantile     |       71.542 |        8.182 |         ---- |       14.796 |      202.140 |
| nantrapezoid    |       27.217 |        7.563 |         ---- |       46.314 |         ---- |
| nanvar          |       26.146 |        3.213 |        7.942 |       12.270 |       29.264 |
| nanstd          |       25.551 |        3.784 |        7.750 |       10.543 |       30.013 |
| nanskew         |       49.933 |        4.929 |         ---- |       10.668 |       34.415 |
| nankurt         |       49.157 |        4.634 |         ---- |       10.374 |       37.059 |
| nanfirst        |       20.541 |        0.642 |        1.313 |       10.209 |       27.575 |
| nanlast         |       17.672 |        1.067 |        6.602 |       10.391 |       28.150 |
| nanargmin       |       26.862 |        2.703 |        8.062 |       22.561 |       49.581 |
| nanargmax       |       17.221 |        2.647 |        8.175 |       22.916 |       50.025 |
| cumsum          |       67.721 |        3.410 |         ---- |       35.074 |       26.089 |
| cumprod         |         ---- |        3.308 |         ---- |       31.735 |       27.778 |
| cummax          |         ---- |        3.879 |         ---- |       41.578 |       26.941 |
| cummin          |         ---- |        4.017 |         ---- |       43.117 |       27.188 |
| arbitrary       |      583.071 |       15.256 |         ---- |      333.918 |       96.012 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures the `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`). The fewer the groups, the longer each of them is and the more of the time is the ordering itself; the more groups, the more of it is the placing of the values:

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       67.180 |        5.790 |        9.411 |      136.052 |
| 1000   |       70.424 |        5.488 |        8.219 |      150.822 |
| 10000  |       70.539 |        6.226 |       11.169 |      155.860 |
| 100000 |      160.496 |        7.278 |       26.605 |      217.200 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is ahead at every count: the long groups are ordered by the quicksort of the package, the short ones by insertion where they are.
