"""Benchmark of the aggregate implementations: python -m numpy_groupies.benchmarks

Prints milliseconds per call as a Markdown table, one column per
implementation; numpy and numba are always measured, ``--help`` lists the
optional columns.  ``--temporal``, ``--sort`` and ``--mt`` replace the numeric
table by the datetime64/timedelta64 table, the series of group counts of
``sort`` and the table of thread counts.
"""

import argparse
import contextlib
import gc
import os
import platform
import signal
import sys
import timeit
from collections.abc import Callable
from typing import Any

import numba
import numpy as np
from numba.np.ufunc import parallel as numba_parallel

from numpy_groupies import npg_numba, npg_numpy, npg_purepy
from numpy_groupies.benchmarks import _ufunc
from numpy_groupies.dtypes import TEMPORAL_KINDS
from numpy_groupies.machine import LOGICAL_CORES, PHYSICAL_CORES
from numpy_groupies.npg_numba import mt as npg_mt
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.registry import (
    funcs_collecting,
)

# ---------------------------------------------------------------------------
# the command line of both tools, the benchmark and the calibration


def _release_numba_resources() -> None:
    """Drop the threading-layer lock of numba, a multiprocessing semaphore, so
    that an interrupted run leaves none for the resource tracker to report."""
    # the dealloc of the lock runs its finalizer, which unlinks and
    # unregisters it; calling the finalizer here too would unlink it twice
    numba_parallel._backend_init_process_lock = None
    gc.collect()


def _exit_on_interrupt(signum: int, frame: object) -> None:
    """Leave the process with exit code 130 on an interrupt.

    A KeyboardInterrupt raised inside a ctypes callback of a compiled kernel
    (numba, numbagg) is swallowed and the run would go on, so the handler
    leaves at once, after ``_release_numba_resources``.
    """
    with contextlib.suppress(Exception):
        _release_numba_resources()
    os._exit(130)


def run_command_line(main: Callable[[], int | None]) -> None:
    """Run the ``main`` of a tool from the command line and exit with its code."""
    if hasattr(signal, "SIGPIPE"):
        # a reader that went away (``| head``) ends the run quietly, as it does for
        # any other command line filter; left alone, python prints a traceback
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    signal.signal(signal.SIGINT, _exit_on_interrupt)
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        pass
    except KeyboardInterrupt:
        # an interrupt that arrives outside of a callback of a compiled kernel
        pass


try:
    import numbagg
except ImportError:  # pragma: no cover - numbagg is optional
    numbagg = None
try:
    import pandas
except ImportError:  # pragma: no cover - pandas is optional
    pandas = None
try:
    import polars
except ImportError:  # pragma: no cover - polars is optional
    polars = None
# why an optional participant is not there: the library is missing, or it is
# one the participant cannot answer the package with
_MISSING_PARTICIPANTS: dict[str, str] = {}
try:
    from numpy_groupies.benchmarks import _numbagg
except ImportError as error:
    _numbagg = None
    _MISSING_PARTICIPANTS["numbagg"] = str(error)
try:
    from numpy_groupies.benchmarks import _pandas
except ImportError as error:
    _pandas = None
    _MISSING_PARTICIPANTS["pandas"] = str(error)
try:
    from numpy_groupies.benchmarks import _polars
except ImportError as error:
    _polars = None
    _MISSING_PARTICIPANTS["polars"] = str(error)


def arbitrary(iterator):
    tmp = 0
    for i, x in enumerate(iterator, 1):
        tmp += x**i
    return tmp


func_list = (
    np.sum,
    np.prod,
    "sumofsquares",
    np.min,
    np.max,
    len,
    "nunique",
    np.all,
    np.any,
    "anynan",
    "allnan",
    np.mean,
    np.median,
    "quantile",
    "mode",
    np.trapezoid,
    np.std,
    np.var,
    "skew",
    "kurt",
    "first",
    "last",
    "argmax",
    "argmin",
    "sort",
    "topk",
    "array",
    # the nan variants, in the order of their plain functions
    np.nansum,
    np.nanprod,
    "nansumofsquares",
    np.nanmin,
    np.nanmax,
    "nanlen",
    "nannunique",
    "nanall",
    "nanany",
    np.nanmean,
    np.nanmedian,
    "nanquantile",
    "nantrapezoid",
    np.nanvar,
    np.nanstd,
    "nanskew",
    "nankurt",
    "nanfirst",
    "nanlast",
    "nanargmin",
    "nanargmax",
    "cumsum",
    "cumprod",
    "cummax",
    "cummin",
    # a callable of the caller's own
    arbitrary,
)

# the functions of datetime64 values, and those of timedelta64 values beyond
# them: sums, accumulations and the median are refused for datetime64 as in
# numpy, and the moments have no temporal unit.  ``nan`` in the name sends a
# function to the NaT data.
temporal_datetime_funcs = (
    np.min,
    np.max,
    np.nanmin,
    np.nanmax,
    "first",
    "last",
    "nanfirst",
    "nanlast",
    "argmin",
    "argmax",
    "nanargmin",
    "nanargmax",
    len,
    "nanlen",
    "nunique",
    "nannunique",
    np.all,
    np.any,
    "allnan",
    "anynan",
    np.mean,
    "nanmean",
    "quantile",
    "nanquantile",
    "mode",
    "sort",
    "array",
    "topk",
)
temporal_timedelta_funcs = temporal_datetime_funcs + (
    np.sum,
    np.nansum,
    "cumsum",
    "nancumsum",
    "cummax",
    "cummin",
    np.median,
    np.nanmedian,
)
TEMPORAL_TABLE = (("datetime64", "M", temporal_datetime_funcs), ("timedelta64", "m", temporal_timedelta_funcs))
# nanosecond ticks one day after the epoch, see temporal_benchmark_data
TEMPORAL_UNIT = "ns"
TEMPORAL_BASE = "1970-01-02"


def benchmark_data(size=5e5, seed=100, groups=1000):
    rnd = np.random.RandomState(seed=seed)
    group_idx = rnd.randint(0, int(groups), int(size))
    a = rnd.random_sample(group_idx.size)
    a[a > 0.8] = 0
    nana = a.copy()
    nana[(nana < 0.2) & (nana != 0)] = np.nan
    if groups >= 100:
        # a group of nans alone and a group without one, which tell a function
        # that leaves the nans out from one that does not
        nana[group_idx == 0] = np.nan
        nana[group_idx == 1] = a[group_idx == 1]
    nan_share = np.mean(np.isnan(nana))
    assert 0.15 < nan_share < 0.25, f"{nan_share * 100:3f}% nans"
    return a, nana, group_idx


def temporal_benchmark_data(size=5e5, seed=100, groups=1000, *, kind):
    """The temporal twin of ``benchmark_data``: a tick per value, a fifth of
    them the zero of the dtype and a fifth of the rest NaT in ``nana``.

    The ticks one day after the epoch keep the mean on the exact fast path
    of its kernel; the durations below a millisecond keep every sum in int64.
    """
    rnd = np.random.RandomState(seed=seed)
    group_idx = rnd.randint(0, int(groups), int(size))
    span = int(size)
    base = np.datetime64(TEMPORAL_BASE, TEMPORAL_UNIT).view(np.int64) if kind == "M" else 0
    if kind == "m":
        span = min(span, 1_000_000)
    ticks = base + rnd.randint(0, span, int(size))
    a = ticks.astype(np.dtype(f"{kind}8[{TEMPORAL_UNIT}]"))
    # the tick 0: the epoch, or no duration
    zero = a.dtype.type(0, TEMPORAL_UNIT)
    nat = a.dtype.type("NaT", TEMPORAL_UNIT)
    a[ticks - base > int(span * 0.8)] = zero
    nana = a.copy()
    # about a fifth of the rest NaT, like the nans of the numeric data
    relative = nana.view(np.int64) - base
    nana[(relative < int(span * 0.2)) & (relative != -base)] = nat
    nat_share = np.mean(np.isnat(nana))
    assert 0.15 < nat_share < 0.25, f"{nat_share * 100:3f}% NaT"
    return a, nana, group_idx


# the values and the groups of the cases of ``--mt``: the states grow with the
# groups, from well inside the cache to beyond it
MT_CASES = (
    (10_000_000, 1_000),
    (10_000_000, 10_000),
    (10_000_000, 100_000),
    (10_000_000, 1_000_000),
    (100_000_000, 1_000_000),
    (100_000_000, 10_000_000),
)

# the sizes of the temporaries of the participants
_ALLOCATOR_WARMUP_MIN = 1 << 16
_ALLOCATOR_WARMUP_MAX = 1 << 26


def _warm_up_allocator() -> None:
    """Fault in the allocator's blocks of 64 kB to 64 MB once, so that the
    first rows of a table do not pay for fresh pages."""
    itemsize = np.dtype(np.float64).itemsize
    size = _ALLOCATOR_WARMUP_MIN
    while size <= _ALLOCATOR_WARMUP_MAX:
        block = np.empty(size // itemsize)
        # every page of the block, not only its two ends
        block[:: 4096 // itemsize] = 1.0
        del block
        size <<= 1


def _byte_snapshot(*arrays: np.ndarray) -> tuple[bytes, ...]:
    """The bytes of the arrays, for ``_restore`` to undo a participant that
    wrote into the data.  Bytes, not a hash (24x slower) and not
    ``np.array_equal`` (a NaN is not equal to itself)."""
    return tuple(array.tobytes() for array in arrays)


def _restore(arrays: tuple[np.ndarray, ...], snapshot: tuple[bytes, ...]) -> bool:
    """Write the snapshot back into the arrays; True if any had changed."""
    changed = False
    for array, data in zip(arrays, snapshot):
        if array.tobytes() != data:
            array[...] = np.frombuffer(data, dtype=array.dtype).reshape(array.shape)
            changed = True
    return changed


def _assert_same_result(got, want, func_name):
    """Assert that two results of one function agree: group by group for the
    collecting functions, exactly for temporal answers, else to 6 decimals."""
    if func_name in funcs_collecting:
        groups = list(got) if isinstance(got, list) else np.ravel(got)
        expected = list(want) if isinstance(want, list) else np.ravel(want)
        assert len(groups) == len(expected), f"{len(groups)} groups against {len(expected)}"
        for one, other in zip(groups, expected):
            if one is None or other is None:
                assert one is None and other is None, f"{one!r} != {other!r}"
            else:
                np.testing.assert_array_equal(one, other)
        return
    if getattr(want, "dtype", None) is not None and want.dtype.kind in TEMPORAL_KINDS:
        np.testing.assert_array_equal(got, want)
        return
    np.testing.assert_array_almost_equal(got, want)


def _func_name(func: Any) -> str:
    """The name of a function of ``func_list``: the one the table shows."""
    return getattr(func, "__name__", func)


def single_run(
    implementations,
    group_idx,
    a,
    nana,
    *,
    repeat,
    raise_errors,
    funcs=func_list,
    on_row=None,
    snapshot: tuple[bytes, ...] | None = None,
):
    """One measurement pass: ``{func_name: [cell, ...]}`` with a cell in
    milliseconds, None where the implementation has no such function, or
    ``ERROR_CELL``/``FAIL_CELL``.

    The fastest of ``repeat`` timed calls counts (capped per column by
    ``MAX_REPEAT``).  ``on_row(func_name, cells)`` gets every row as it is
    measured; a row in which a participant changed the data (against
    ``snapshot``) is reported as errors.
    """
    table = {}
    for func in funcs:
        func_name = _func_name(func)
        used_a = nana if "nan" in func_name else a
        cells: list[Any] = []
        first_result = None
        for name, aggregate_fn in implementations:
            try:
                res = aggregate_fn(group_idx, used_a, func=func)
            except NotImplementedError:
                cells.append(None)
                continue
            except Exception:
                if raise_errors:
                    raise
                cells.append(ERROR_CELL)
            else:
                # the first result is the one the others are compared to
                if first_result is None:
                    first_result = res
                try:
                    _assert_same_result(res, first_result, func_name)
                except (AssertionError, TypeError, ValueError):
                    # a disagreement, or two answers that cannot be compared
                    cells.append(FAIL_CELL)
                else:
                    # the fastest of the calls in a row counts: a pool wake-up
                    # or a move to another core is no part of the work
                    timer = timeit.Timer(lambda: aggregate_fn(group_idx, used_a, func=func))
                    n_repeats = min(repeat, MAX_REPEAT.get(name, repeat))
                    t0 = min(timer.repeat(repeat=n_repeats, number=1))
                    cells.append(t0 * 1000)
        if snapshot is not None and _restore((group_idx, a, nana), snapshot):
            print(
                f"{func_name}: a participant changed the data - the row is not reported",
                file=sys.stderr,
                flush=True,
            )
            cells = [ERROR_CELL] * len(cells)
        table[func_name] = cells
        if on_row is not None:
            on_row(func_name, cells)
    return table


def _merge_runs(tables):
    """Per-cell minimum over the complete runs - filters the system noise
    (cpu frequency, background load) that makes single runs wobble."""
    if len(tables) == 1:
        return tables[0]
    table = {}
    for func_name in tables[0]:
        merged = []
        for col in zip(*(t[func_name] for t in tables)):
            failures = [c for c in col if c in (ERROR_CELL, FAIL_CELL)]
            if failures:
                # a run that failed speaks for all of them
                merged.append(failures[0])
                continue
            numbers = [c for c in col if isinstance(c, float)]
            if numbers:
                merged.append(min(numbers))
            else:
                merged.append(next((c for c in col if c is not None), None))
        table[func_name] = merged
    return table


# the padded cells read in a terminal as well as rendered
CELL_WIDTH = 12
NO_IMPL = "----"
ERROR_CELL = "ERROR"
FAIL_CELL = "FAIL"
# the reference paths are timed once whatever --repeat says: their number is
# a ratio, not a result
MAX_REPEAT = {"purepy": 1, "grouploop": 1}


def _cell_text(cell):
    """The cell as text: the milliseconds, ``NO_IMPL`` or the marker."""
    if cell is None:
        return NO_IMPL
    if isinstance(cell, float):
        return f"{cell:.3f}"
    return str(cell)


def _table_row(label, cells, label_width):
    return "| " + " | ".join([label.ljust(label_width)] + [_cell_text(cell).rjust(CELL_WIDTH) for cell in cells]) + " |"


def _table_rule(header, implementations, label_width):
    """The header and the rule of a Markdown table, the numeric columns
    right-aligned."""
    names = [name for name, _ in implementations]
    return [
        "| " + " | ".join([header.ljust(label_width)] + [name.rjust(CELL_WIDTH) for name in names]) + " |",
        "| " + " | ".join(["-" * label_width] + ["-" * (CELL_WIDTH - 1) + ":" for _ in names]) + " |",
    ]


def _table_lines(header, rows, implementations, label_width):
    """``rows`` are (row label, cells) pairs - the complete Markdown table."""
    return [
        *_table_rule(header, implementations, label_width),
        *(_table_row(label, cells, label_width) for label, cells in rows),
    ]


def _open_report(header, implementations, labels, runs):
    """The stream the rows go to as they are measured, and the width of the
    label column: stdout with the header printed for a single run, None for
    several, whose merged table is printed at the end."""
    label_width = max(len(header), *(len(label) for label in labels))
    if runs > 1:
        return None, label_width
    print(*_table_rule(header, implementations, label_width), sep="\n", flush=True)
    return sys.stdout, label_width


def _version_of(package):
    """The version of a package, if it is there."""
    return getattr(package, "__version__", "unknown")


def read_cpu_model() -> str:
    """The name the processor of the machine goes by."""
    try:
        with open("/proc/cpuinfo") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def compose_threads_note(implementation_names: list[str]) -> str:
    """The threads of the numba and the polars column; the other columns
    work on one thread."""
    notes = []
    if "numba" in implementation_names:
        pool = numba.get_num_threads()
        team = npg_mt.mt_thread_count()
        notes.append(f"numba {team} threads" if team == pool else f"numba up to {team} of {pool} threads")
    if "polars" in implementation_names:
        notes.append(f"polars {polars.thread_pool_size()} threads")
    return ", ".join(notes)


def compose_machine_note() -> str:
    """The processor, its cores and hardware threads, the system, Python and NumPy."""
    return (
        f"{read_cpu_model()}, {PHYSICAL_CORES} cores, {LOGICAL_CORES} hardware threads; "
        f"{platform.system()}({platform.machine()}), Python {sys.version.split()[0]}, Numpy {np.version.version}"
    )


def _versions_line(implementations):
    """The setup of this run as an italic Markdown paragraph."""
    implementation_names = [name for name, _ in implementations]
    postfix = ""
    if "numba" in implementation_names:
        postfix += f", Numba {numba.__version__}"
    if "numbagg" in implementation_names:
        postfix += f", numbagg {_version_of(numbagg)}"
    if "pandas" in implementation_names:
        postfix += f", Pandas {_version_of(pandas)}"
    if "polars" in implementation_names:
        postfix += f", Polars {_version_of(polars)}"
    threads = compose_threads_note(implementation_names)
    if threads:
        postfix += f"; {threads}"
    # an empty line first, or Markdown takes it for a row of the table
    return f"\n*{compose_machine_note()}{postfix}*"


def _parse_function_names(names: str, known: dict[str, Any]) -> list[str]:
    """The names of a comma-separated list; a name not in ``known`` ends the run."""
    wanted = [name.strip() for name in names.split(",") if name.strip()]
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise SystemExit(f"unknown function(s): {', '.join(unknown)} - known are: {', '.join(known)}")
    return wanted


def select_funcs(names: str | None) -> tuple[Any, ...]:
    """The functions of ``func_list`` named in ``names`` (``--funcs``), or all of them."""
    if not names:
        return func_list
    known = {_func_name(func): func for func in func_list}
    return tuple(known[name] for name in _parse_function_names(names, known))


def select_temporal_funcs(names: str | None) -> dict[str, tuple[Any, ...]]:
    """The temporal functions named in ``names`` per dtype, or all of them; a
    name one dtype lacks is left out of its block (``--funcs min,sum`` is the
    sum of the durations only)."""
    known: dict[str, Any] = {}
    for _, _, kind_funcs in TEMPORAL_TABLE:
        known.update({_func_name(func): func for func in kind_funcs})
    if not names:
        return {label: tuple(kind_funcs) for label, _, kind_funcs in TEMPORAL_TABLE}
    wanted = _parse_function_names(names, known)
    return {
        label: tuple(known[name] for name in wanted if name in {_func_name(f) for f in kind_funcs})
        for label, _, kind_funcs in TEMPORAL_TABLE
    }


def _measure_table(implementations, header, blocks, *, repeat, raise_errors, runs):
    """Measure the blocks of a table and print it: the rows as they are
    measured for a single run, the per-cell minimum of several at the end.

    A block is ``(prefix, make_data, funcs, label_of)``: ``make_data()``
    answers ``(a, nana, group_idx)`` when the block is measured,
    ``label_of(func_name)`` is the label of a row, and ``prefix`` leads the
    counter of the runs.
    """
    _warm_up_allocator()
    labels = [label_of(_func_name(func)) for _, _, funcs, label_of in blocks for func in funcs]
    out, label_width = _open_report(header, implementations, labels, runs)

    def report(label, cells):
        if out is not None:
            print(_table_row(label, cells, label_width), file=out, flush=True)

    rows = []
    for prefix, make_data, funcs, label_of in blocks:
        a, nana, group_idx = make_data()
        snapshot = _byte_snapshot(group_idx, a, nana)
        tables = []
        for run in range(runs):
            if runs > 1:
                print(f"{prefix}run {run + 1}/{runs}", file=sys.stderr, flush=True)
            tables.append(
                single_run(
                    implementations,
                    group_idx,
                    a,
                    nana,
                    repeat=repeat,
                    raise_errors=raise_errors,
                    funcs=funcs,
                    on_row=lambda func_name, cells, label_of=label_of: report(label_of(func_name), cells),
                    snapshot=snapshot,
                )
            )
        merged = _merge_runs(tables)
        rows.extend((label_of(_func_name(func)), merged[_func_name(func)]) for func in funcs)

    if runs > 1:
        print(*_table_lines(header, rows, implementations, label_width), _versions_line(implementations), sep="\n")
    else:
        print(_versions_line(implementations))


def benchmark(implementations, repeat=10, size=5e5, seed=100, groups=1000, raise_errors=False, runs=1, funcs=None):
    block = (
        "",
        lambda: benchmark_data(size=size, seed=seed, groups=groups),
        func_list if funcs is None else funcs,
        str,
    )
    _measure_table(implementations, "function", [block], repeat=repeat, raise_errors=raise_errors, runs=runs)


# the group counts of ``--sort``: the cost of a sort turns on the size of the groups
SORT_GROUPS = (100, 1_000, 10_000, 100_000)


def sort_benchmark(implementations, *, repeat=10, size=5e5, seed=100, raise_errors=False, runs=1):
    """Measure ``func='sort'`` alone, over the group counts of ``SORT_GROUPS``."""
    blocks = [
        (
            f"groups {groups}: ",
            lambda groups=groups: benchmark_data(size=size, seed=seed, groups=min(groups, int(size))),
            ("sort",),
            lambda _func_name, groups=groups: str(groups),
        )
        for groups in SORT_GROUPS
    ]
    _measure_table(implementations, "groups", blocks, repeat=repeat, raise_errors=raise_errors, runs=runs)


def _mt_label(n_values: int, n_groups: int) -> str:
    """The label of a case of ``--mt``: "10M x 1K"."""
    return f"{_mt_scaled(n_values)} x {_mt_scaled(n_groups)}"


def _mt_scaled(number: int) -> str:
    """A number in the unit that fits it - thousands, or millions."""
    if number >= 1_000_000:
        return f"{number // 1_000_000}M"
    if number >= 1_000:
        return f"{number // 1_000}K"
    return str(number)


def mt_thread_counts(max_threads: int) -> tuple[int, ...]:
    """The thread counts of ``--mt``: one, the powers of two and ``max_threads``."""
    counts = [1]
    threads = 2
    while threads < max_threads:
        counts.append(threads)
        threads *= 2
    if max_threads > 1:
        counts.append(max_threads)
    return tuple(counts)


def _mt_case(
    aggregate: Any, n_values: int, n_groups: int, counts: tuple[int, ...], *, repeat: int, seed: int
) -> list[float]:
    """The milliseconds of a sum per forced thread count; the data lives here
    alone, the largest case does not fit beside the next."""
    rnd = np.random.RandomState(seed=seed)
    group_idx = rnd.randint(0, n_groups, n_values)
    a = rnd.random_sample(n_values)
    a[a > 0.8] = 0
    cells = []
    for threads in counts:
        numba.set_num_threads(threads)
        with npg_mt.forced_threads(threads):
            timer = timeit.Timer(lambda: aggregate(group_idx, a, func="sum"))
            best = min(timer.repeat(repeat=repeat, number=1))
        cells.append(best * 1000)
    return cells


def mt_benchmark(aggregate: Any, *, repeat: int = 10, seed: int = 100, max_threads: int | None = None) -> None:
    """Print the table of ``--mt``: the sum of every case of ``MT_CASES``, a
    column per forced thread count."""
    _warm_up_allocator()
    if max_threads is None:
        max_threads = numba.get_num_threads()
    counts = mt_thread_counts(max_threads)
    columns = [(f"T={threads}", None) for threads in counts]
    labels = [_mt_label(n_values, n_groups) for n_values, n_groups in MT_CASES]
    label_width = max(len("case"), *(len(label) for label in labels))
    print(*_table_rule("case", columns, label_width), sep="\n", flush=True)

    for (n_values, n_groups), label in zip(MT_CASES, labels):
        cells = _mt_case(aggregate, n_values, n_groups, counts, repeat=repeat, seed=seed)
        numba.set_num_threads(max_threads)
        print(_table_row(label, cells, label_width), flush=True)
        gc.collect()

    print(f"\n*{compose_machine_note()}, Numba {numba.__version__}; the thread counts forced, up to {max_threads}*")


def temporal_benchmark(
    implementations, *, repeat=10, size=5e5, seed=100, groups=1000, raise_errors=False, runs=1, funcs=None
):
    """Measure the functions of ``TEMPORAL_TABLE`` (narrowed by ``funcs``),
    a block of rows per dtype; the nan functions run on the data with NaT."""
    by_kind = select_temporal_funcs(funcs) if funcs else {label: tuple(f) for label, _, f in TEMPORAL_TABLE}
    blocks = [
        (
            f"{dtype}: ",
            lambda kind=kind: temporal_benchmark_data(size=size, seed=seed, groups=groups, kind=kind),
            by_kind[dtype],
            lambda func_name, dtype=dtype: f"{func_name} {dtype}",
        )
        for dtype, kind, _ in TEMPORAL_TABLE
    ]
    _measure_table(implementations, "function", blocks, repeat=repeat, raise_errors=raise_errors, runs=runs)


COLUMN_ORDER = ("numpy", "numba", "purepy", "grouploop", "numbagg", "polars", "pandas", "ufunc")
# of those, the ones that have to be asked for
OPTIONAL_COLUMNS = COLUMN_ORDER[2:]


def _build_implementations(args):
    """The (column name, aggregate) pairs in ``COLUMN_ORDER``, the optional
    ones where asked for."""
    aggregates = {
        "numpy": npg_numpy.aggregate,
        "numba": npg_numba.aggregate,
        "purepy": npg_purepy.aggregate,
        "grouploop": aggregate_ref,
        "ufunc": _ufunc.aggregate,
        "numbagg": _numbagg.aggregate if _numbagg is not None else None,
        "pandas": _pandas.aggregate if _pandas is not None else None,
        "polars": _polars.aggregate if _polars is not None else None,
    }
    impls = []
    for name in COLUMN_ORDER:
        if name in OPTIONAL_COLUMNS and not getattr(args, name):
            continue
        aggregate = aggregates[name]
        if aggregate is None:
            reason = _MISSING_PARTICIPANTS.get(name, f"the optional {name} package is not installed")
            raise SystemExit(f"--{name} is not available: {reason}")
        impls.append((name, aggregate))
    return impls


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m numpy_groupies.benchmarks",
        description="Benchmark the aggregate implementations against each other.\n"
        "The numpy and numba columns are always measured, the rest is asked for.",
        epilog="""The table is Markdown: milliseconds per call, '----' where an implementation
has no such function, and a line naming the versions it was measured with.  A
single run prints its rows as they are measured; a repeated run replaces them
with a counter and prints the fastest measurement of all runs once at the end.

Every participant answers what this package answers: a plain function answers
a group that holds a nan with the nan, a nan function leaves the nans out.
numbagg ships nan-guarded reductions only: its column is the nan functions,
and of the plain ones the few it answers by its own means.  Its grouped
reductions have nothing to split over the threads on flat values.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--all", action="store_true", help="include every optional column listed below")
    parser.add_argument(
        "--purepy",
        action="store_true",
        help="the pure-Python implementation, the reference the others are checked against",
    )
    parser.add_argument(
        "--grouploop",
        action="store_true",
        help="the reference implementation, the group loop the backends are measured against",
    )
    parser.add_argument(
        "--ufunc", action="store_true", help="the ufunc.at-based implementation, incomplete and for comparison only"
    )
    parser.add_argument(
        "--numbagg",
        action="store_true",
        help="the numbagg grouped reductions (optional dependency, part of the dev extras)",
    )
    parser.add_argument("--pandas", action="store_true", help="the pandas groupby wrapper (optional dependency)")
    parser.add_argument("--polars", action="store_true", help="the polars group_by wrapper (optional dependency)")
    parser.add_argument(
        "--sort",
        action="store_true",
        help=f"measure 'sort' only, over the group counts {'-'.join(str(g) for g in SORT_GROUPS)} instead of the full table",
    )
    parser.add_argument(
        "--mt",
        action="store_true",
        help=(
            "measure the table of the thread counts: the sum over the cases of the grid, one column "
            "per thread count (one, the powers of two, and the pool of the machine)"
        ),
    )
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="measure the functions that take datetime64 and timedelta64 values only, on nanosecond data of "
        "their own (the plain functions on clean values, the nan ones with a fifth of them NaT), one block "
        "of rows per dtype instead of the numeric table",
    )
    parser.add_argument(
        "--funcs",
        help="comma-separated names of the functions to measure, e.g. 'min,max' (default: all of them)",
    )
    parser.add_argument(
        "--runs", type=int, default=1, help="complete measurement passes, the per-cell minimum is reported (default: 1)"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=10,
        help=(
            "timed executions per cell, the fastest of them counts, "
            "except for the pure-Python and "
            "the group-loop column (default: 10)"
        ),
    )
    parser.add_argument("--size", type=float, default=5e5, help="number of values in the benchmark data (default: 5e5)")
    parser.add_argument(
        "--groups",
        type=float,
        default=1000,
        help="number of groups in the benchmark data (default: 1000) - the sort benchmark sweeps its own group counts",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="the number of threads of the pool of numba, which the kernels use (default: every hardware thread of the machine)",
    )
    parser.add_argument(
        "--raise-errors",
        action="store_true",
        help="abort on the first failing implementation instead of printing ERROR",
    )
    args = parser.parse_args(argv)
    if args.threads:
        numba.set_num_threads(args.threads)
    if args.all:
        for column in OPTIONAL_COLUMNS:
            setattr(args, column, True)
    if args.mt + args.sort + args.temporal > 1:
        parser.error("choose one of --mt, --sort and --temporal - each replaces the numeric table on its own")
    if args.sort:
        sort_benchmark(
            _build_implementations(args),
            repeat=args.repeat,
            size=args.size,
            raise_errors=args.raise_errors,
            runs=max(1, args.runs),
        )
        return
    if args.mt:
        mt_benchmark(npg_numba.aggregate, repeat=args.repeat)
        return
    if args.temporal:
        temporal_benchmark(
            _build_implementations(args),
            repeat=args.repeat,
            size=args.size,
            groups=args.groups,
            raise_errors=args.raise_errors,
            runs=max(1, args.runs),
            funcs=args.funcs,
        )
        return
    benchmark(
        _build_implementations(args),
        repeat=args.repeat,
        size=args.size,
        groups=args.groups,
        raise_errors=args.raise_errors,
        runs=max(1, args.runs),
        funcs=select_funcs(args.funcs),
    )


if __name__ == "__main__":
    main()
