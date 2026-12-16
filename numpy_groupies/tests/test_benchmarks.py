"""The participants of the benchmark suite, and the calibration tool.

The benchmark is a tool of its own and not part of the package, but the
participants are the implementations of this package - a mistake in one of
them would show up in the numbers of the table and nowhere else.  The
calibration tool of the multithreaded kernels is not a participant either -
it measures the kernels against each other and fits the cost model to the
measurements, and a mistake in it would show up in the constants of the
model and nowhere else.  The parts of it that decide are tested in the
second section: the measurement of a pair of calls, the crossover of the
paths and the report of the decisions.
"""

import math
import time

import numpy as np
import pytest

from numpy_groupies import aggregate_np
from numpy_groupies.benchmarks import (
    COLUMN_ORDER,
    _assert_same_result,
    _byte_snapshot,
    _numbagg,
    _restore,
    _ufunc,
    _versions_line,
    benchmark_data,
    compose_threads_note,
    func_list,
    mt,
    read_cpu_model,
    select_funcs,
    select_temporal_funcs,
    temporal_benchmark_data,
)
from numpy_groupies.benchmarks._shared import scatter_groups
from numpy_groupies.npg_numba import mt as package_mt


def test_function_names_of_package():

    assert select_funcs(None) == tuple(func_list)
    namen = [getattr(func, "__name__", func) for func in func_list]
    assert "min" in namen and "max" in namen
    chosen = select_funcs("min,max")
    assert [getattr(func, "__name__", func) for func in chosen] == ["min", "max"]


def test_temporal_functions_are_split_by_dtype_of_their_data():

    by_type = select_temporal_funcs(None)
    datetime = [getattr(func, "__name__", func) for func in by_type["datetime64"]]
    timedelta = [getattr(func, "__name__", func) for func in by_type["timedelta64"]]
    # the sum and the accumulations and the middles are refused for the
    # points in time - they belong to the durations alone
    assert "sum" not in datetime and "cumsum" not in datetime and "median" not in datetime
    assert "sum" in timedelta and "cumsum" in timedelta and "median" in timedelta
    assert "mean" in datetime and "mean" in timedelta
    # a selection by name lands in the blocks that know the name, in the
    # order the caller named them
    chosen = select_temporal_funcs("min,sum,mean")
    assert [getattr(func, "__name__", func) for func in chosen["datetime64"]] == ["min", "mean"]
    assert [getattr(func, "__name__", func) for func in chosen["timedelta64"]] == ["min", "sum", "mean"]
    with pytest.raises(SystemExit):
        select_temporal_funcs("kurt")


def test_temporal_data_is_suitable_for_kernels(rng):
    # a fifth of the values is the tick 0 (the falsy values of the boolean
    # functions), and nana holds a fifth of the rest as NaT - while the span
    # of every group stays inside the window the mean of the ticks sums
    # exactly, so the kernels stay on their fast path

    for kind in ("M", "m"):
        a, nana, group_idx = temporal_benchmark_data(size=50_000, groups=100, kind=kind)
        assert a.dtype.kind == kind and nana.dtype.kind == kind
        assert np.mean(a.view(np.int64) == 0) > 0.15
        nat_share = np.mean(np.isnat(nana))
        assert 0.15 < nat_share < 0.25
        # every group fits the window the kernel sums its deviations in
        counts = np.bincount(group_idx)
        for grp in np.flatnonzero(counts):
            span = int(a[group_idx == grp].view(np.int64).max()) - int(a[group_idx == grp].view(np.int64).min())
            assert span * int(counts[grp]) < 2**63 - 1


def test_participant_writing_into_data_is_undone(rng):
    # the participants must not write into the data: one that does would
    # change the results of the runs that follow, silently.  The snapshot is
    # the bytes of the data as they were at the start of the run, and a change
    # is put back.

    values = rng.random(1000)
    snapshot = _byte_snapshot(values)
    values[0] = 42.0
    assert _restore((values,), snapshot)
    np.testing.assert_array_equal(values, np.frombuffer(snapshot[0], dtype=values.dtype))


def test_pandas_column_does_not_copy_data(rng):
    # the benchmark goes from the array to the array: a participant that
    # copies the data pays for the copy, and the pandas one does not have to
    # - its Series takes the buffer of the array.
    pd = pytest.importorskip("pandas")

    values = rng.random(1000)
    series = pd.Series(values, copy=False)
    assert np.shares_memory(series.to_numpy(), values)


@pytest.mark.skipif(_numbagg is None, reason="numbagg is not installed")
def test_numbagg_column_exists_in_numbagg():
    # the benchmark does not hold numbagg at one thread and does not measure
    # it twice: the threads of the machine are numbagg's own business, and a
    # second column would only show the same numbers twice - on a
    # one-dimensional input there is nothing for the parallel target of
    # numbagg to split
    numbagg = pytest.importorskip("numbagg")

    for name, func in _numbagg.funcs.items():
        assert isinstance(func, numbagg.decorators.groupndreduce), name
    # and the second column is gone
    assert not hasattr(_numbagg, "aggregate_mt")
    assert "numbagg-mt" not in COLUMN_ORDER


# what a participant has to answer the way the package does: a group without
# a nan, one with a nan in front, one of nans alone, one with a nan behind,
# and a last group of nans alone, which a library may leave out of its answer
PARTICIPANT_LABELS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5])
PARTICIPANT_CLEAN = np.array([3.0, 0.0, 3.0, 6.0, 2.0, 5.0, 7.0, 7.0, 4.0, 1.0, 0.0, 2.0, 9.0, 9.0, 1.0, 5.0, 8.0, 6.0])
PARTICIPANT_MIXED = PARTICIPANT_CLEAN.copy()
PARTICIPANT_MIXED[[3, 6, 7, 10, 16, 17]] = np.nan


# the functions a participant has no counterpart of - the rest it answers
_UFUNC_FUNCS = {"sum", "prod", "min", "max", "len", "all", "any", "anynan", "allnan"}
_NUMBAGG_FUNCS = {"len", "all", "any", "anynan", "allnan", "nansum", "nanprod", "nansumofsquares", "nanmin", "nanmax"}
_NUMBAGG_FUNCS |= {"nanlen", "nanall", "nanany", "nanmean", "nanvar", "nanstd", "nanfirst", "nanlast"}
_NUMBAGG_FUNCS |= {"nanargmin", "nanargmax"}
_ALL_FUNCS = {getattr(func, "__name__", func) for func in func_list}
MISSING_FUNCS = {
    "_pandas": {"trapezoid", "nantrapezoid"},
    "_polars": set(),
    "_numbagg": _ALL_FUNCS - _NUMBAGG_FUNCS,
    "_ufunc": _ALL_FUNCS - _UFUNC_FUNCS,
}


@pytest.mark.parametrize("values", [PARTICIPANT_CLEAN, PARTICIPANT_MIXED], ids=["clean", "mixed"])
@pytest.mark.parametrize("func", func_list, ids=lambda func: getattr(func, "__name__", func))
@pytest.mark.parametrize("participant", sorted(MISSING_FUNCS))
def test_participant_answers_what_package_answers(participant, func, values):
    """A number measured on another answer says nothing: a plain function
    answers a group that holds a nan with the nan, a nan function leaves the
    nans out, a group of nans alone is a group without values - or the
    participant says that it has no such function, where it has none.  The
    answer is the one of the first column of the benchmark, the one every
    answer is compared with: the numpy backend."""
    module = pytest.importorskip(f"numpy_groupies.benchmarks.{participant}")
    func_name = getattr(func, "__name__", func)
    if func_name in MISSING_FUNCS[participant]:
        with pytest.raises(NotImplementedError):
            module.aggregate(PARTICIPANT_LABELS, values, func=func)
        return
    desired = aggregate_np(PARTICIPANT_LABELS, values, func=func)
    _assert_same_result(module.aggregate(PARTICIPANT_LABELS, values, func=func), desired, func_name)


@pytest.mark.parametrize("participant", sorted(MISSING_FUNCS))
def test_participant_refuses_temporal_values(participant):
    """The participants are measured on numbers: a temporal value is a
    function they do not have, and its cell shows "----"."""
    module = pytest.importorskip(f"numpy_groupies.benchmarks.{participant}")
    values = np.arange(4).astype("datetime64[ns]")
    with pytest.raises(NotImplementedError):
        module.aggregate(np.array([0, 0, 1, 1]), values, func="min")


@pytest.mark.parametrize("participant", ["_pandas", "_polars"])
def test_participant_answers_empty_array_for_group_without_value(participant):
    module = pytest.importorskip(f"numpy_groupies.benchmarks.{participant}")
    actual = module.aggregate(np.array([0, 2]), np.array([1.0, 2.0]), func="array")
    _assert_same_result(actual, aggregate_np(np.array([0, 2]), np.array([1.0, 2.0]), func="array"), "array")


def _sum_of_distinct(values):
    """A callable the numba engine of pandas does not compile: a dict of python."""
    return float(sum(dict.fromkeys(values.tolist())))


def test_pandas_callable_numba_refuses_runs_in_interpreter():
    """A callable the numba engine refused once is not handed to it again: a
    timed call would pay for the refusal every time."""
    _pandas = pytest.importorskip("numpy_groupies.benchmarks._pandas")
    labels, values = np.array([0, 0, 1]), np.array([1.0, 1.0, 2.0])
    for _ in range(2):
        np.testing.assert_array_equal(_pandas.aggregate(labels, values, func=_sum_of_distinct), [1.0, 2.0])
    assert _sum_of_distinct in _pandas._NOT_COMPILED


@pytest.mark.skipif(_numbagg is None, reason="numbagg is not installed")
def test_numbagg_column_has_no_plain_reductions():
    """numbagg has nan functions alone: a plain function that would answer a
    nan with the nan is none of it, whatever the values hold."""
    labels, values = np.array([0, 0, 1]), np.array([1.0, 3.0, 2.0])
    for func in ("sum", "min", "mean", "std", "first", "argmax"):
        with pytest.raises(NotImplementedError):
            _numbagg.aggregate(labels, values, func=func)
    np.testing.assert_array_equal(_numbagg.aggregate(labels, values, func="nansum"), [4.0, 2.0])
    # the plain functions numbagg answers by its own means
    np.testing.assert_array_equal(_numbagg.aggregate(labels, values, func="len"), [2, 1])
    np.testing.assert_array_equal(_numbagg.aggregate(labels, values, func="all"), [True, True])


def test_benchmark_data_holds_group_of_nans_and_group_without():
    a, nana, group_idx = benchmark_data(size=50_000, groups=100)
    assert np.isnan(nana[group_idx == 0]).all()
    assert not np.isnan(nana[group_idx == 1]).any()
    assert not np.isnan(a).any()
    # few groups are large ones: a group of nans alone would be a share of
    # the values the nan functions are not measured on
    _, nana, group_idx = benchmark_data(size=5000, groups=10)
    assert not np.isnan(nana[group_idx == 0]).all()


def test_versions_line_names_machine_and_threads_of_participants():
    """The numbers of a table say little without the machine and the threads
    the participants worked with: the team of the numba backend, the pool of
    polars."""
    pytest.importorskip("polars")
    line = _versions_line([("numpy", None), ("numba", None), ("polars", None)])
    assert read_cpu_model() in line
    assert f"{package_mt.physical_core_count()} cores" in line
    assert compose_threads_note(["numpy", "numba", "polars"]) in line
    assert compose_threads_note(["numpy"]) == ""
    assert compose_threads_note(["numba"]).startswith("numba ")


def test_groups_are_scattered_by_their_labels():
    actual = scatter_groups(np.array([3, 0]), np.array([1.5, 2.5]), "min")
    np.testing.assert_array_equal(actual, [2.5, np.nan, np.nan, 1.5])
    # a position that is not there, a count of nothing
    np.testing.assert_array_equal(scatter_groups(np.array([2]), np.array([7]), "argmax"), [-1, -1, 7])
    np.testing.assert_array_equal(scatter_groups(np.array([2]), np.array([7]), "len"), [0, 0, 7])
    # a row per group, and a group the library left out of its answer
    actual = scatter_groups(np.array([1]), np.array([[1.0, 2.0]]), "topk", size=3)
    np.testing.assert_array_equal(actual, [[np.nan, np.nan], [1.0, 2.0], [np.nan, np.nan]])


@pytest.mark.skipif(_numbagg is None, reason="numbagg is not installed")
def test_numbagg_column_reports_missing_counterpart():
    # an operation without a numbagg counterpart is reported as "----", not as
    # an error
    with pytest.raises(NotImplementedError):
        _numbagg.aggregate(np.array([0, 1]), np.array([1.0, 2.0]), func="median")


@pytest.mark.parametrize("func", ["sum", "prod"])
@pytest.mark.parametrize(
    "values",
    [
        np.array([2**63, 1, 3], dtype=np.uint64),
        np.array([100, 100, 3], dtype=np.uint8),
        np.array([-100, 100, 3], dtype=np.int8),
    ],
    ids=["uint64", "uint8", "int8"],
)
def test_ufunc_column_accumulates_integers_exactly(func, values):
    """The ufunc column sums and multiplies integers in the wide integer of
    their sign, as the package does: no float64 for uint64."""
    actual = _ufunc.aggregate(np.array([0, 0, 1]), values, func=func)
    desired = aggregate_np(np.array([0, 0, 1]), values, func=func)
    np.testing.assert_array_equal(actual, desired)
    assert actual.dtype.kind == desired.dtype.kind


# ---------------------------------------------------------------------------
# the calibration tool of the multithreaded kernels


def test_pair_is_measured_in_same_round():
    """The two calls of a pair are measured one after the other.

    A hitch of the machine then hits both of them and not only one of them,
    and the fastest of the rounds is the one that counts.
    """
    calls = []

    def first():
        calls.append("first")

    def second():
        calls.append("second")

    (fast_first, median_first), (fast_second, median_second) = mt.measure_pair(first, second, 4)
    assert calls == ["first", "second"] * 4
    assert fast_first <= median_first
    assert fast_second <= median_second


def test_measurement_reports_spread():
    """The fastest call and the median of the calls.

    The spread between them is the load of the machine - a machine that is
    busy measures a median that is far above the fastest call, and the
    numbers of such a run are worth nothing.
    """
    calls = []

    def call():
        # every second call is a slow one
        calls.append(len(calls))
        time.sleep(0.05 if len(calls) % 2 == 0 else 0.001)

    fastest, median = mt.measure(call, 6)
    # the fastest of the calls and the median of them - the median is the
    # slow one, the fastest is the quick one
    assert fastest > 0
    assert median > fastest
    assert median > 10 * fastest


def test_crossover_is_where_parallel_path_wins():
    """The size from which the parallel path is faster, and the one before.

    The ratio is the median of the measurements of a size, and the crossover
    is interpolated between the two sizes that straddle it.
    """
    rows = [
        {"n_values": 1000, "seq_us": 100.0, "mt_us": 100.0},
        {"n_values": 2000, "seq_us": 200.0, "mt_us": 160.0},
        {"n_values": 4000, "seq_us": 400.0, "mt_us": 200.0},
        {"n_values": 8000, "seq_us": 800.0, "mt_us": 300.0},
    ]
    cross, below = mt.crossover(rows, "seq_us", "mt_us", 0.8)
    # the ratio is 1.0 at 1000 values and 0.8 at 2000 - the margin is met
    # exactly at 2000
    assert cross == pytest.approx(2000.0)
    assert below == 1000.0


def test_crossover_grid_does_not_reach_is_no_number():
    rows = [{"n_values": 1000, "seq_us": 100.0, "mt_us": 100.0}]
    cross, below = mt.crossover(rows, "seq_us", "mt_us", 0.8)
    assert cross == float("inf")
    assert below == 1000.0
    assert "beyond the grid" in mt._values(cross)


def test_decision_of_package_matches_model():
    """What the package decides for a measurement, and what its model says.

    The tool does not change the constants of the package - it says what
    they do, so that a decision can be compared with the measurement.
    """
    machine = package_mt.machine_limits()
    row = {"path": "chunked", "n_values": 1_000_000, "n_groups": 1000, "n_threads": 2, "state_bytes": 16}
    decision, modelled = mt._package_decision(row)
    if machine.physical_cores < 2:
        assert decision is None
    else:
        desired = package_mt.estimate_thread_ratio(1000, 2, 1_000_000, 16, machine.cache_size, machine.physical_cores)
        assert modelled == pytest.approx(desired)
        assert decision == (desired <= package_mt.MT_MAX_RATIO)

    row = {"path": "gather", "n_values": 1_000_000, "n_groups": 1, "n_threads": 6}
    decision, modelled = mt._package_decision(row)
    assert decision == bool(
        1_000_000 >= package_mt.GATHER_MT_MIN_VALUES
        and package_mt.estimate_mt_ratio(0, 6, 1_000_000, 0) <= package_mt.MT_MAX_RATIO
    )

    row = {"path": "group", "op": "median", "n_values": 500_000, "n_groups": 1000, "n_threads": 4}
    decision, modelled = mt._package_decision(row)
    ns_per_value = mt.PACKAGE_NS_PER_VALUE["median"]
    assert decision == package_mt.should_use_group_mt(1000, 4, 500_000, ns_per_value)
    assert modelled == pytest.approx(package_mt.estimate_group_mt_ratio(1000, 4, 500_000, ns_per_value))


def test_model_has_no_answer_beyond_cores():
    """The plan picks among the thread counts up to the physical cores: a
    measurement of more threads is reported, and compared with nothing."""
    machine = package_mt.MachineLimits(32 << 20, 4, 0)
    row = {"path": "chunked", "n_values": 1_000_000, "n_groups": 1000, "n_threads": 8, "state_bytes": 8}
    assert math.isnan(mt.modelled_ratio(row, machine))
    assert not math.isnan(mt.modelled_ratio({**row, "n_threads": 4}, machine))


def test_default_thread_counts_end_at_cores_and_pool():
    assert mt.default_thread_counts(12, 6) == [1, 2, 3, 4, 6, 12]
    assert mt.default_thread_counts(6, 3) == [1, 2, 3, 6]
    # the cores are all the hardware threads there are
    assert mt.default_thread_counts(4, 4) == [1, 2, 3, 4]
    # a ladder on a large machine, and never a count beyond the pool
    assert mt.default_thread_counts(128, 64) == [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128]
    assert mt.default_thread_counts(2, 8) == [1, 2]
    assert mt.default_thread_counts(1, 1) == [1]


def test_regime_names_values_and_states_against_cache():
    cache = 32 << 20
    # 16 MB of values, the states of two threads a few kilobytes
    assert mt.regime_of(1_000_000, 100, 2, 8, cache) == "the values in the cache, the states small"
    # 160 MB of values
    assert mt.regime_of(10_000_000, 100, 2, 8, cache) == "the values beyond the cache, the states small"
    # states of 3.2 MB beside 16 MB of values
    assert mt.regime_of(1_000_000, 100_000, 4, 8, cache) == "the values in the cache, the states in the cache"
    # states of 32 MB
    assert (
        mt.regime_of(10_000_000, 1_000_000, 4, 8, cache) == "the values beyond the cache, the states beyond the cache"
    )


def test_turns_are_measured_round_after_round():
    """The turns take turns: a hitch of the machine hits one round of all of
    them and not all the rounds of one."""
    order = []

    def turn_of(name, seconds):
        def turn():
            order.append(name)
            return seconds

        return turn

    times = mt.measure_turns({"a": turn_of("a", 0.02), "b": turn_of("b", 0.01)}, budget=0.1)
    # the first turn is called once to size the rounds - five of them here
    assert order == ["a"] + ["a", "b"] * 5
    assert times["a"] == pytest.approx((20_000.0, 20_000.0))
    assert times["b"] == pytest.approx((10_000.0, 10_000.0))


def test_plan_is_summarized_against_sequential_and_best():
    plan_rows = [
        {"seq_us": 100.0, "best_us": 50.0, "own_us": 50.0},
        {"seq_us": 100.0, "best_us": 100.0, "own_us": 120.0},
    ]
    summary = mt.summarize_plan(plan_rows, "own_us")
    assert summary["against_seq"] == pytest.approx(math.sqrt(0.5 * 1.2))
    assert summary["worst_against_seq"] == pytest.approx(1.2)
    assert summary["slower"] == 1
    assert summary["regret"] == pytest.approx(math.sqrt(1.0 * 1.2))
    assert summary["worst_regret"] == pytest.approx(1.2)


def test_regimes_hold_measurement_against_model():
    machine = package_mt.MachineLimits(32 << 20, 4, 0)
    rows = [
        {"n_values": 1_000_000, "n_groups": 100, "n_threads": 2, "state_bytes": 8, "seq_us": 100.0, "mt_us": ratio}
        for ratio in (50.0, 60.0, 70.0)
    ]
    ((regime, n_threads, cases, measured, modelled),) = mt.summarize_regimes(rows, machine)
    assert regime == "the values in the cache, the states small"
    assert (n_threads, cases) == (2, 3)
    assert measured == pytest.approx(0.6)
    assert modelled == pytest.approx(package_mt.estimate_thread_ratio(100, 2, 1_000_000, 8, 32 << 20, 4))


def test_state_bytes_of_chunked_operations_grow_with_state():
    """The model weighs the state of an operation in bytes: the sum holds a
    cell per group, the mean and the std more."""
    assert mt.state_bytes_of("sum") < mt.state_bytes_of("mean") < mt.state_bytes_of("std")


def test_model_of_group_path_has_term_for_groups():
    """The cost of a value and the cost of a group are two different things.

    With many groups and few values the second is the larger of the two, and
    a model that leaves it out is wrong where it matters.
    """
    model = mt.GroupModel(18.0, 50.0, 0.25, 0.4, 10.0)
    assert model.kernel_seq_us(1000, 10) == pytest.approx((1000 * 18.0 + 10 * 50.0) / 1e3)
    assert model.kernel_seq_us(1000, 10_000) == pytest.approx((1000 * 18.0 + 10_000 * 50.0) / 1e3)
    # the parallel path is faster than the sequential one, and the fixed cost
    # of the path is on top of it
    assert model.kernel_mt_us(100_000, 100, 6, 5.0) < model.kernel_seq_us(100_000, 100)
    # with a single thread the parallel path is the sequential one and the
    # fixed cost
    assert model.kernel_mt_us(100_000, 100, 1, 5.0) == pytest.approx(model.kernel_seq_us(100_000, 100) + 15.0)


def test_fit_of_group_path_finds_constants():
    """The fit finds the constants of a model that made the measurements."""

    truth = mt.GroupModel(18.0, 40.0, 0.3, 0.45, 12.0)
    rows = []
    for n_values in (10_000, 100_000, 1_000_000):
        for n_groups in (100, 10_000):
            for n_threads in (2, 6):
                seq_us = truth.kernel_seq_us(n_values, n_groups)
                mt_us = truth.kernel_mt_us(n_values, n_groups, n_threads, 5.0)
                rows.append(
                    {
                        "n_values": n_values,
                        "n_groups": n_groups,
                        "n_threads": n_threads,
                        "seq_us": seq_us,
                        "mt_us": mt_us,
                    }
                )
    overhead = {2: 5.0, 6: 5.0}
    model, loss = mt.fit_group(rows, overhead)
    assert loss < 1e-6
    assert model.ns_per_value == pytest.approx(18.0, rel=0.05)
    assert model.ns_per_group == pytest.approx(40.0, rel=0.05)
    assert model.share == pytest.approx(0.3, rel=0.05)
    assert model.per_thread == pytest.approx(0.45, rel=0.05)
    assert model.fixed_us == pytest.approx(12.0, rel=0.05)
    assert package_mt is not None


def test_spread_of_measurements_is_reported():
    """The quality of the measurements - each median against its own fastest
    call, the sequential and the parallel one; a slow parallel path is no spread."""
    rows = [
        {"seq_us": 100.0, "mt_us": 50.0, "seq_median_us": 110.0, "mt_median_us": 60.0},
        {"seq_us": 200.0, "mt_us": 100.0, "seq_median_us": 600.0, "mt_median_us": 300.0},
        {"seq_us": 10.0, "mt_us": 100.0, "seq_median_us": 10.0, "mt_median_us": 100.0},
    ]
    actual = mt._spread(rows)
    # the spreads 1.1, 1.2, 3.0, 3.0, 1.0, 1.0
    desired = (1.2, 3.0)
    assert actual == pytest.approx(desired)
