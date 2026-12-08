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
| min datetime64          |        1.645 |        0.390 |
| max datetime64          |        1.323 |        0.422 |
| nanmin datetime64       |        4.916 |        0.482 |
| nanmax datetime64       |        4.388 |        0.515 |
| first datetime64        |        1.743 |        0.336 |
| last datetime64         |        0.833 |        0.314 |
| nanfirst datetime64     |        4.940 |        0.348 |
| nanlast datetime64      |        4.220 |        0.294 |
| argmin datetime64       |        4.773 |        0.451 |
| argmax datetime64       |        2.829 |        0.518 |
| nanargmin datetime64    |        8.117 |        0.703 |
| nanargmax datetime64    |        6.204 |        0.729 |
| len datetime64          |        0.783 |        0.242 |
| nanlen datetime64       |        4.178 |        0.310 |
| nunique datetime64      |       14.181 |        2.305 |
| nannunique datetime64   |       15.862 |        2.234 |
| all datetime64          |        1.801 |        0.869 |
| any datetime64          |        2.751 |        0.780 |
| allnan datetime64       |        2.220 |        0.387 |
| anynan datetime64       |        1.030 |        0.295 |
| mean datetime64         |        5.116 |        0.642 |
| nanmean datetime64      |        7.369 |        0.829 |
| quantile datetime64     |       40.925 |        1.624 |
| nanquantile datetime64  |       37.112 |        1.882 |
| mode datetime64         |       25.441 |        2.582 |
| sort datetime64         |       51.961 |        7.436 |
| array datetime64        |        6.716 |        6.772 |
| topk datetime64         |       12.594 |        1.749 |
| min timedelta64         |        1.649 |        0.417 |
| max timedelta64         |        1.323 |        0.437 |
| nanmin timedelta64      |        4.868 |        0.474 |
| nanmax timedelta64      |        4.377 |        0.512 |
| first timedelta64       |        1.741 |        0.355 |
| last timedelta64        |        0.825 |        0.339 |
| nanfirst timedelta64    |        4.966 |        0.336 |
| nanlast timedelta64     |        4.236 |        0.298 |
| argmin timedelta64      |        4.773 |        0.459 |
| argmax timedelta64      |        2.846 |        0.502 |
| nanargmin timedelta64   |        8.246 |        0.697 |
| nanargmax timedelta64   |        6.277 |        0.707 |
| len timedelta64         |        0.810 |        0.260 |
| nanlen timedelta64      |        4.202 |        0.303 |
| nunique timedelta64     |       14.212 |        2.315 |
| nannunique timedelta64  |       16.014 |        2.217 |
| all timedelta64         |        1.751 |        0.850 |
| any timedelta64         |        2.765 |        0.793 |
| allnan timedelta64      |        2.198 |        0.352 |
| anynan timedelta64      |        0.998 |        0.314 |
| mean timedelta64        |        4.995 |        0.626 |
| nanmean timedelta64     |        7.391 |        0.814 |
| quantile timedelta64    |       40.797 |        1.611 |
| nanquantile timedelta64 |       37.114 |        1.881 |
| mode timedelta64        |       25.162 |        2.530 |
| sort timedelta64        |       51.889 |        7.520 |
| array timedelta64       |        7.070 |        6.928 |
| topk timedelta64        |       12.640 |        1.711 |
| sum timedelta64         |        1.523 |        0.326 |
| nansum timedelta64      |        4.658 |        0.336 |
| cumsum timedelta64      |       12.894 |        0.693 |
| nancumsum timedelta64   |       54.179 |        0.715 |
| cummax timedelta64      |         ---- |        1.021 |
| cummin timedelta64      |         ---- |        0.914 |
| median timedelta64      |       40.416 |        1.572 |
| nanmedian timedelta64   |       36.347 |        1.788 |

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
| sum             |        0.902 |        0.294 |        0.472 |        2.622 |        6.666 |        0.894 |
| prod            |        0.871 |        0.241 |        0.426 |        4.775 |        5.930 |        0.859 |
| sumofsquares    |        1.022 |        0.226 |        0.454 |         ---- |         ---- |         ---- |
| min             |        1.638 |        0.312 |        0.794 |        2.838 |        6.301 |        1.682 |
| max             |        1.669 |        0.321 |        0.856 |        2.792 |        6.379 |        1.650 |
| len             |        0.771 |        0.227 |        0.452 |        2.397 |        5.307 |        0.909 |
| nunique         |       15.033 |        2.625 |         ---- |        9.597 |       55.455 |         ---- |
| all             |        1.709 |        0.337 |        1.576 |        2.351 |        6.493 |       32.467 |
| any             |        2.499 |        0.300 |        1.572 |        2.556 |        6.806 |       30.442 |
| anynan          |        0.835 |        0.275 |        2.657 |        2.667 |        6.680 |        5.369 |
| allnan          |        2.053 |        0.338 |        3.267 |        2.515 |        6.640 |        7.496 |
| mean            |        1.505 |        0.322 |        0.529 |        2.354 |        7.121 |         ---- |
| median          |       12.609 |        1.492 |         ---- |        3.606 |       15.584 |         ---- |
| quantile        |       14.740 |        1.554 |         ---- |        3.585 |       22.658 |         ---- |
| mode            |       26.048 |        2.871 |         ---- |         ---- |         ---- |         ---- |
| trapezoid       |        3.741 |        0.584 |         ---- |         ---- |         ---- |         ---- |
| std             |        3.031 |        0.458 |        0.683 |        2.425 |        7.498 |         ---- |
| var             |        3.048 |        0.467 |        0.668 |        2.503 |        7.371 |         ---- |
| skew            |        7.857 |        1.106 |         ---- |        3.511 |        9.070 |         ---- |
| kurt            |        7.825 |        1.078 |         ---- |        3.154 |       10.205 |         ---- |
| first           |        1.716 |        0.230 |        0.294 |        2.027 |        6.158 |         ---- |
| last            |        0.822 |        0.214 |        0.412 |        2.133 |        6.581 |         ---- |
| argmax          |        2.512 |        0.357 |        0.888 |        5.276 |        7.035 |         ---- |
| argmin          |        4.825 |        0.288 |        0.809 |        5.662 |        7.028 |         ---- |
| sort            |       70.467 |        9.299 |         ---- |         ---- |         ---- |         ---- |
| topk            |       14.035 |        1.505 |         ---- |         ---- |         ---- |         ---- |
| array           |        6.969 |        1.894 |         ---- |         ---- |         ---- |         ---- |
| nansum          |        4.080 |        0.253 |        1.746 |        5.957 |        8.090 |         ---- |
| nanprod         |        4.061 |        0.240 |        1.747 |        7.948 |        7.213 |         ---- |
| nansumofsquares |        4.307 |        0.264 |        1.751 |         ---- |         ---- |         ---- |
| nanmin          |        4.708 |        0.371 |        1.941 |        6.242 |        7.959 |         ---- |
| nanmax          |        4.716 |        0.449 |        2.083 |        5.873 |        7.839 |         ---- |
| nanlen          |        2.435 |        0.256 |        1.712 |        5.844 |        6.912 |         ---- |
| nannunique      |       15.826 |        2.538 |         ---- |       12.116 |       28.959 |         ---- |
| nanall          |        4.831 |        0.408 |        3.276 |        6.363 |        8.307 |         ---- |
| nanany          |        5.540 |        0.256 |        2.657 |        5.904 |        8.249 |         ---- |
| nanmean         |        4.542 |        0.612 |        1.753 |        5.846 |        8.245 |         ---- |
| nanmedian       |       13.531 |        1.937 |         ---- |        6.994 |       14.330 |         ---- |
| nanquantile     |       16.864 |        2.135 |         ---- |        7.384 |       20.535 |         ---- |
| nantrapezoid    |        6.475 |        1.824 |         ---- |         ---- |         ---- |         ---- |
| nanvar          |        5.957 |        0.839 |        1.910 |        6.616 |        8.716 |         ---- |
| nanstd          |        6.009 |        0.836 |        1.919 |        6.103 |        8.775 |         ---- |
| nanskew         |       10.153 |        1.262 |         ---- |        6.838 |        9.380 |         ---- |
| nankurt         |       10.167 |        1.239 |         ---- |        6.678 |       10.320 |         ---- |
| nanfirst        |        4.802 |        0.226 |        0.317 |        5.857 |        7.854 |         ---- |
| nanlast         |        4.165 |        0.236 |        1.602 |        5.859 |        7.960 |         ---- |
| nanargmin       |        6.080 |        0.673 |        1.931 |        6.044 |        8.039 |         ---- |
| nanargmax       |        3.800 |        0.724 |        1.994 |        5.525 |        8.186 |         ---- |
| cumsum          |       14.708 |        0.528 |         ---- |        8.209 |        7.115 |         ---- |
| cumprod         |         ---- |        0.528 |         ---- |        7.668 |        6.946 |         ---- |
| cummax          |         ---- |        0.774 |         ---- |        7.812 |        6.004 |         ---- |
| cummin          |         ---- |        0.755 |         ---- |        7.467 |        6.128 |         ---- |
| arbitrary       |      110.207 |        3.155 |         ---- |       76.718 |       93.354 |         ---- |

*Linux(x86_64), Python 3.14.7, Numpy 2.5.4, Numba 0.68.0, numbagg 0.9.6, Pandas 3.0.6, Polars 2.2.0 (6 threads max)*
