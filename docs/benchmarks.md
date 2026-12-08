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
| min datetime64          |        1.626 |        0.405 |
| max datetime64          |        1.312 |        0.429 |
| nanmin datetime64       |        4.988 |        0.504 |
| nanmax datetime64       |        4.474 |        0.534 |
| first datetime64        |        1.742 |        0.327 |
| last datetime64         |        0.817 |        0.336 |
| nanfirst datetime64     |        5.112 |        0.328 |
| nanlast datetime64      |        4.439 |        0.320 |
| argmin datetime64       |        4.899 |        0.498 |
| argmax datetime64       |        2.909 |        0.472 |
| nanargmin datetime64    |        8.313 |        0.736 |
| nanargmax datetime64    |        6.373 |        0.705 |
| len datetime64          |        0.789 |        0.266 |
| nanlen datetime64       |        4.193 |        0.319 |
| nunique datetime64      |       13.869 |        2.312 |
| nannunique datetime64   |       16.477 |        2.203 |
| all datetime64          |        1.800 |        0.898 |
| any datetime64          |        2.776 |        0.825 |
| allnan datetime64       |        2.243 |        0.405 |
| anynan datetime64       |        1.031 |        0.349 |
| mean datetime64         |        5.152 |        0.682 |
| nanmean datetime64      |        7.765 |        0.875 |
| quantile datetime64     |       41.961 |        1.600 |
| nanquantile datetime64  |       38.058 |        1.864 |
| mode datetime64         |       25.333 |        2.442 |
| sort datetime64         |       53.314 |        5.098 |
| array datetime64        |        7.351 |        6.868 |
| topk datetime64         |       12.786 |        1.736 |
| min timedelta64         |        1.640 |        0.433 |
| max timedelta64         |        1.308 |        0.442 |
| nanmin timedelta64      |        4.905 |        0.516 |
| nanmax timedelta64      |        4.375 |        0.524 |
| first timedelta64       |        1.749 |        0.345 |
| last timedelta64        |        0.838 |        0.333 |
| nanfirst timedelta64    |        4.923 |        0.318 |
| nanlast timedelta64     |        4.248 |        0.334 |
| argmin timedelta64      |        4.873 |        0.512 |
| argmax timedelta64      |        2.845 |        0.520 |
| nanargmin timedelta64   |        8.218 |        0.750 |
| nanargmax timedelta64   |        6.182 |        0.766 |
| len timedelta64         |        0.797 |        0.256 |
| nanlen timedelta64      |        4.176 |        0.331 |
| nunique timedelta64     |       14.101 |        2.222 |
| nannunique timedelta64  |       15.787 |        2.386 |
| all timedelta64         |        1.770 |        0.888 |
| any timedelta64         |        2.750 |        0.850 |
| allnan timedelta64      |        2.209 |        0.392 |
| anynan timedelta64      |        0.990 |        0.343 |
| mean timedelta64        |        4.996 |        0.750 |
| nanmean timedelta64     |        7.461 |        0.840 |
| quantile timedelta64    |       41.353 |        1.827 |
| nanquantile timedelta64 |       37.590 |        1.929 |
| mode timedelta64        |       25.252 |        2.591 |
| sort timedelta64        |       52.367 |        5.385 |
| array timedelta64       |        6.806 |        6.889 |
| topk timedelta64        |       12.342 |        1.727 |
| sum timedelta64         |        1.540 |        0.370 |
| nansum timedelta64      |        4.653 |        0.316 |
| cumsum timedelta64      |       12.583 |        0.721 |
| nancumsum timedelta64   |       53.188 |        0.724 |
| cummax timedelta64      |         ---- |        0.976 |
| cummin timedelta64      |         ---- |        0.898 |
| median timedelta64      |       39.831 |        1.705 |
| nanmedian timedelta64   |       36.365 |        1.930 |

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
| sum             |        0.877 |        0.270 |         ---- |        2.151 |        6.180 |        0.890 |
| prod            |        0.850 |        0.226 |         ---- |        4.475 |        5.471 |        0.857 |
| sumofsquares    |        1.038 |        0.261 |         ---- |        2.310 |        6.385 |         ---- |
| min             |        1.659 |        0.333 |         ---- |        2.229 |        5.732 |        1.687 |
| max             |        1.636 |        0.302 |         ---- |        2.090 |        5.876 |        1.669 |
| len             |        0.774 |        0.184 |        0.342 |        2.079 |        5.040 |        0.917 |
| nunique         |       13.974 |        2.572 |         ---- |        8.607 |       34.129 |         ---- |
| all             |        1.738 |        0.328 |        1.302 |        2.327 |        6.297 |        7.633 |
| any             |        2.434 |        0.286 |        1.373 |        2.196 |        6.303 |        5.119 |
| anynan          |        0.809 |        0.239 |        1.289 |        2.249 |        5.991 |        5.140 |
| allnan          |        1.995 |        0.311 |        1.367 |        2.191 |        5.926 |        7.399 |
| mean            |        1.489 |        0.303 |         ---- |        2.034 |        6.673 |         ---- |
| median          |       11.714 |        1.508 |         ---- |        3.192 |       13.766 |         ---- |
| quantile        |       14.307 |        1.600 |         ---- |        3.293 |       21.967 |         ---- |
| mode            |       25.601 |        2.837 |         ---- |        7.973 |      145.036 |         ---- |
| trapezoid       |        3.727 |        0.593 |         ---- |        9.566 |         ---- |         ---- |
| std             |        3.031 |        0.445 |         ---- |        2.170 |        7.144 |         ---- |
| var             |        3.066 |        0.465 |         ---- |        2.452 |        7.158 |         ---- |
| skew            |        8.006 |        1.101 |         ---- |        2.779 |        7.578 |         ---- |
| kurt            |        7.648 |        1.063 |         ---- |        2.994 |        8.544 |         ---- |
| first           |        1.748 |        0.228 |         ---- |        1.935 |        5.940 |         ---- |
| last            |        0.840 |        0.247 |         ---- |        1.950 |        5.943 |         ---- |
| argmax          |        2.554 |        0.389 |         ---- |        5.225 |        7.378 |         ---- |
| argmin          |        4.818 |        0.320 |         ---- |        5.494 |        7.322 |         ---- |
| sort            |       70.070 |        5.409 |         ---- |        8.222 |      145.019 |         ---- |
| topk            |       13.309 |        1.550 |         ---- |        9.996 |       76.962 |         ---- |
| array           |        6.319 |        1.916 |         ---- |        6.828 |       11.737 |         ---- |
| nansum          |        4.098 |        0.254 |        1.767 |        4.189 |        7.111 |         ---- |
| nanprod         |        4.131 |        0.254 |        1.765 |        5.256 |        6.211 |         ---- |
| nansumofsquares |        4.268 |        0.237 |        1.754 |        7.447 |        7.341 |         ---- |
| nanmin          |        4.759 |        0.368 |        1.954 |        4.120 |        6.665 |         ---- |
| nanmax          |        4.820 |        0.412 |        2.092 |        4.340 |        6.676 |         ---- |
| nanlen          |        2.416 |        0.233 |        1.714 |        2.044 |        5.325 |         ---- |
| nannunique      |       15.978 |        2.518 |         ---- |        9.558 |       32.430 |         ---- |
| nanall          |        4.858 |        0.399 |        5.018 |        5.040 |        8.881 |         ---- |
| nanany          |        5.606 |        0.251 |        2.646 |        4.442 |        6.688 |         ---- |
| nanmean         |        4.597 |        0.616 |        1.761 |        4.006 |        7.461 |         ---- |
| nanmedian       |       13.925 |        1.967 |         ---- |        3.899 |       13.827 |         ---- |
| nanquantile     |       16.661 |        2.026 |         ---- |        3.891 |       39.567 |         ---- |
| nantrapezoid    |        6.407 |        1.830 |         ---- |        9.786 |         ---- |         ---- |
| nanvar          |        6.023 |        0.842 |        1.918 |        4.100 |        7.848 |         ---- |
| nanstd          |        5.935 |        0.859 |        1.911 |        3.592 |        7.816 |         ---- |
| nanskew         |        9.979 |        1.258 |         ---- |        4.754 |        8.056 |         ---- |
| nankurt         |        9.966 |        1.242 |         ---- |        4.782 |        9.037 |         ---- |
| nanfirst        |        4.810 |        0.207 |        0.327 |        3.866 |        6.470 |         ---- |
| nanlast         |        4.077 |        0.236 |        1.614 |        3.372 |        6.579 |         ---- |
| nanargmin       |        5.992 |        0.679 |        1.954 |        6.350 |        8.537 |         ---- |
| nanargmax       |        3.791 |        0.744 |        2.020 |        6.287 |        8.725 |         ---- |
| cumsum          |       14.705 |        0.515 |         ---- |        7.512 |        6.490 |         ---- |
| cumprod         |         ---- |        0.522 |         ---- |        7.910 |        6.317 |         ---- |
| cummax          |         ---- |        0.744 |         ---- |        9.372 |        6.394 |         ---- |
| cummin          |         ---- |        0.721 |         ---- |       10.259 |        6.233 |         ---- |
| arbitrary       |      113.553 |        3.139 |         ---- |       76.331 |       16.814 |         ---- |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is the fastest of every row. The sort orders the values of a group with a quicksort of its own - the library sort of numba is a quicksort with a branch and a `nan` check in every comparison, and took twice the time over long groups.

## Two million values

The same table for four times the values - 2,000,000 in 1,000 groups, `--size 2e6 --runs=2`, the fastest of two passes. The fixed costs of a call weigh less here, and the threads have more to share:

| function        |        numpy |        numba |      numbagg |       polars |       pandas |
| --------------- | -----------: | -----------: | -----------: | -----------: | -----------: |
| sum             |        4.531 |        0.920 |         ---- |        6.203 |       25.436 |
| prod            |        3.824 |        0.754 |         ---- |       16.743 |       23.066 |
| sumofsquares    |        5.155 |        0.602 |         ---- |        6.085 |       36.685 |
| min             |        6.788 |        1.119 |         ---- |        5.836 |       24.488 |
| max             |        7.589 |        1.109 |         ---- |        5.980 |       25.381 |
| len             |        3.277 |        0.654 |        1.434 |        5.039 |       22.775 |
| nunique         |       94.490 |       12.041 |         ---- |       31.928 |      238.988 |
| all             |        8.032 |        1.248 |        6.087 |        5.958 |       27.001 |
| any             |       11.691 |        1.054 |        6.373 |        6.204 |       27.702 |
| anynan          |        4.520 |        0.896 |        6.147 |        5.221 |       25.706 |
| allnan          |       10.625 |        1.327 |        6.548 |        6.489 |       26.058 |
| mean            |        6.367 |        0.956 |         ---- |        5.920 |       28.161 |
| median          |       49.017 |        5.752 |         ---- |       12.077 |       62.086 |
| quantile        |       55.578 |        6.032 |         ---- |       12.120 |      125.291 |
| mode            |      108.967 |       12.037 |         ---- |       36.511 |      845.891 |
| trapezoid       |       15.191 |        2.563 |         ---- |       43.109 |         ---- |
| std             |       14.096 |        1.493 |         ---- |        5.844 |       29.248 |
| var             |       14.192 |        1.442 |         ---- |        5.736 |       29.125 |
| skew            |       38.468 |        3.965 |         ---- |        8.212 |       30.334 |
| kurt            |       41.312 |        3.966 |         ---- |        8.845 |       34.651 |
| first           |        7.430 |        0.905 |         ---- |        6.533 |       23.694 |
| last            |        3.726 |        1.040 |         ---- |        5.868 |       24.010 |
| argmax          |       11.303 |        1.143 |         ---- |       20.960 |       36.441 |
| argmin          |       20.814 |        1.027 |         ---- |       23.649 |       36.649 |
| sort            |      328.603 |       23.388 |         ---- |       40.319 |      840.474 |
| topk            |       85.722 |        5.956 |         ---- |       37.706 |      419.139 |
| array           |       32.944 |        6.768 |         ---- |       27.907 |       71.746 |
| nansum          |       17.505 |        1.185 |        7.506 |       11.775 |       24.556 |
| nanprod         |       17.475 |        0.770 |        7.836 |       24.974 |       22.204 |
| nansumofsquares |       19.260 |        0.851 |        7.298 |       38.796 |       37.196 |
| nanmin          |       20.475 |        1.347 |        8.131 |       11.574 |       26.711 |
| nanmax          |       20.623 |        1.593 |        8.313 |        9.810 |       26.703 |
| nanlen          |       11.057 |        0.912 |        7.092 |        4.918 |       21.660 |
| nannunique      |       84.917 |       11.293 |         ---- |       50.349 |      234.496 |
| nanall          |       24.046 |        1.503 |       22.296 |       21.436 |       46.335 |
| nanany          |       25.652 |        1.079 |       11.037 |       20.063 |       28.023 |
| nanmean         |       19.730 |        2.481 |        7.880 |       12.686 |       29.250 |
| nanmedian       |       70.499 |        7.433 |         ---- |       19.910 |       64.604 |
| nanquantile     |       74.123 |        8.063 |         ---- |       18.655 |      209.848 |
| nantrapezoid    |       27.533 |        7.603 |         ---- |       51.435 |         ---- |
| nanvar          |       28.080 |        3.420 |        8.706 |       11.857 |       29.256 |
| nanstd          |       27.853 |        3.304 |        8.271 |       11.248 |       30.263 |
| nanskew         |       48.290 |        6.307 |         ---- |       12.755 |       33.952 |
| nankurt         |       49.910 |        4.634 |         ---- |       13.468 |       36.271 |
| nanfirst        |       20.028 |        0.638 |        5.800 |       11.188 |       26.649 |
| nanlast         |       17.643 |        0.768 |        7.728 |       11.265 |       28.194 |
| nanargmin       |       26.934 |        2.583 |        8.325 |       29.930 |       48.060 |
| nanargmax       |       17.135 |        2.549 |        8.764 |       27.725 |       47.575 |
| cumsum          |       68.827 |        3.145 |         ---- |       36.135 |       22.301 |
| cumprod         |         ---- |        3.127 |         ---- |       36.409 |       29.835 |
| cummax          |         ---- |        3.932 |         ---- |       49.139 |       28.148 |
| cummin          |         ---- |        4.565 |         ---- |       53.871 |       28.737 |
| arbitrary       |      572.226 |       16.552 |         ---- |      326.357 |      110.367 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

## The sort over the group counts

`--sort` measures the `sort` alone, for 500,000 values in 100 to 100,000 groups (`--sort --pandas --polars --runs=10`). The fewer the groups, the longer each of them is and the more of the time is the ordering itself; the more groups, the more of it is the placing of the values:

| groups |        numpy |        numba |       polars |       pandas |
| ------ | -----------: | -----------: | -----------: | -----------: |
| 100    |       66.881 |        5.798 |        9.088 |      133.328 |
| 1000   |       69.454 |        5.403 |        7.765 |      146.019 |
| 10000  |       69.756 |        6.290 |       11.141 |      151.939 |
| 100000 |      160.448 |        7.082 |       25.641 |      218.890 |
*AMD EPYC-Milan Processor, 3 cores, 6 hardware threads; Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, Pandas 3.0.6, Polars 2.2.0; numba up to 3 of 6 threads, polars 6 threads*

The `numba` column is ahead at every count: the long groups are ordered by the quicksort of the package, the short ones by insertion where they are.
