"""The polars participant of the benchmark: its group_by machinery.

A reference for the numbers of the implementations of this package, not a
backend of it: the wrapper turns one call of ``aggregate`` into the query of
polars that answers the same, and the answer back into an array.
"""

import functools
from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import polars as pl

from numpy_groupies.benchmarks._shared import (
    NO_POSITION,
    TOPK,
    collect_blocks,
    name_function,
    refuse_temporal,
    scatter_groups,
)
from numpy_groupies.validation import count_groups

# the engines of a lazy query, the ones polars knows since 1.29
Engine = Literal["in-memory", "streaming"]

# the values of a group, and the ones of them that are no nan
_VALUES = pl.col("a")
_KEPT = pl.col("a").drop_nans()


def _reduce_position(descending: bool) -> pl.Expr:
    """The position of the extreme in the input, not in the group: the
    position is a column of its own, ordered by the values with the ties in
    the order of the input, and its first is the first position of the
    extreme - as the package answers it.  The nans are no values to the
    extremes of polars; they go last here as well.

    ``arg_min`` and ``arg_max`` are quicker (2.8 ms against 4.3 ms), but name
    any of the positions of a tie since polars 2.2, and the data holds many
    zeros.  The rows that hold the extreme, filtered and the first of them
    taken, order nothing and still took twice the time (10.5 ms against
    5.6 ms, measured in turns).
    """
    return (
        pl.col("i").sort_by(_VALUES.fill_nan(None), descending=descending, nulls_last=True, maintain_order=True).first()
    )


def _reduce_kept_position(descending: bool) -> pl.Expr:
    """The position of the extreme of the values that are no nan - a group of
    nans alone has none, and answers the fill value."""
    return pl.when(_VALUES.is_not_nan().any()).then(_reduce_position(descending)).otherwise(NO_POSITION)


# the expressions of the plain functions: a nan is a value to them.  It goes
# through the arithmetic of polars as it goes through the one of numpy; where
# polars leaves it out or orders it - the median, the quantile, the moments
# - the group that holds one is answered with the nan afterwards (see
# ``_POISONED_BY_NAN``)
_EXPRESSIONS: dict[str, pl.Expr] = {
    "sum": _VALUES.sum(),
    "prod": _VALUES.product(),
    "sumofsquares": (_VALUES * _VALUES).sum(),
    # the mean of every pair of neighbours: the first value of a group has
    # none before it, and the null of that pair is no part of the sum
    "trapezoid": ((_VALUES + _VALUES.shift(1)) / 2).sum(),
    # the values of a group in their order, a row per value like the
    # cumulations; a nan is the largest value to polars and goes last
    "sort": _VALUES.sort(),
    # the values of a group as they stand
    "array": _VALUES,
    # the extremes that answer a nan where there is one
    "min": _VALUES.nan_min(),
    "max": _VALUES.nan_max(),
    "mean": _VALUES.mean(),
    "median": _VALUES.median(),
    # polars interpolates the quantile to the nearest value by default, while
    # numpy - and the package - interpolate it linearly
    "quantile": _VALUES.quantile(0.5, interpolation="linear"),
    # the moments of the deviations from the mean: polars computes the
    # biased ones (the moments of the population), the package - like pandas
    # - the corrected ones, so the correction is applied further down
    "skew": _VALUES.skew(),
    "kurt": _VALUES.kurtosis(),
    "first": _VALUES.first(),
    "last": _VALUES.last(),
    "cumsum": _VALUES.cum_sum(),
    "cumprod": _VALUES.cum_prod(),
    "cummax": _VALUES.cum_max(),
    "cummin": _VALUES.cum_min(),
    # a nan is no zero, so it is true
    "all": (_VALUES != 0).all(),
    "any": (_VALUES != 0).any(),
    # the length of a group is the number of its rows
    "len": _VALUES.len(),
    # polars counts the nans as a value of their own, like the package does
    "nunique": _VALUES.n_unique(),
    "anynan": _VALUES.is_nan().any(),
    "allnan": _VALUES.is_nan().all(),
    "argmax": _reduce_position(descending=True),
    "argmin": _reduce_position(descending=False),
    # the functions that know no nan variant and leave the nans out all the
    # same: the most frequent of the values - the smallest of them where
    # several share the count - and the largest of them, in their order
    "mode": _KEPT.mode().min(),
    "topk": _KEPT.top_k(TOPK).sort(descending=True),
}

# the expressions of the ``nan...`` functions: the values without their nans.
# A group of nans alone is an empty one to them, and polars answers it with a
# null - the nan of the floating answers, the fill value of the others
_NAN_EXPRESSIONS: dict[str, pl.Expr] = {
    "sum": _KEPT.sum(),
    "prod": _KEPT.product(),
    "sumofsquares": (_KEPT * _KEPT).sum(),
    "trapezoid": ((_KEPT + _KEPT.shift(1)) / 2).sum(),
    "min": _KEPT.min(),
    "max": _KEPT.max(),
    "mean": _KEPT.mean(),
    "median": _KEPT.median(),
    "quantile": _KEPT.quantile(0.5, interpolation="linear"),
    "skew": _KEPT.skew(),
    "kurt": _KEPT.kurtosis(),
    "first": _KEPT.first(),
    "last": _KEPT.last(),
    # no truth of a group of nans alone
    "all": (_KEPT != 0).all() & _VALUES.is_not_nan().any(),
    "any": (_KEPT != 0).any(),
    "len": _VALUES.is_not_nan().sum(),
    "nunique": _KEPT.n_unique(),
    "argmax": _reduce_kept_position(descending=True),
    "argmin": _reduce_kept_position(descending=False),
}


# the plain functions polars answers without the nan a group holds, while the
# package answers such a group with the nan: the median and the quantile order
# the nan as the largest value, the moments and the positions leave it out
_POISONED_BY_NAN = frozenset(["median", "quantile", "argmax", "argmin", "skew", "kurt"])

# the reductions whose aggregation is faster in the in-memory engine than in
# the streaming one: the product multiplies over the whole group and the
# median sorts it, and the streaming engine keeps neither in one piece
# (measured 6.5ms against 4.8ms for the product, 4.4ms against 4.0ms for the
# median, of 500k values in 1000 groups)
_IN_MEMORY = frozenset(["prod", "median", "quantile"])

# the lengths of the input whose positions are kept
_CACHED_POSITIONS = 8


# the positions of the values in the input, per length: the arg-reductions
# name them, and building them anew for every call costs 4MB of memory and
# 0.3ms of a cell of 4.6ms
@functools.lru_cache(maxsize=_CACHED_POSITIONS)
def _positions(size: int) -> npt.NDArray[np.intp]:
    """The position of every value in the input, cached per length."""
    return np.arange(size)


def _has_engine_argument() -> bool:
    """Whether the polars in use can pick the engine of a query.

    The argument came with polars 1.29; before that the query knew a
    ``streaming`` flag, and before polars 1.0 there was no streaming at all.
    """
    try:
        pl.LazyFrame({"a": [1.0]}).collect(engine="in-memory")
    except TypeError:
        return False
    return True


_HAS_ENGINES = _has_engine_argument()


def _engine(plain: str) -> Engine:
    """The engine that gathers the aggregation of a function fastest."""
    return "in-memory" if plain in _IN_MEMORY else "streaming"


def _collect(query: pl.LazyFrame, engine: Engine) -> pl.DataFrame:
    """The result of a lazy query, gathered by the engine that suits it.

    The lazy frame is the faster way into the group_by machinery: the eager
    one collects its query with the in-memory engine, which measured 3.7ms for
    a sum where the streaming engine needs 2.3ms.
    """
    if _HAS_ENGINES:
        return query.collect(engine=engine)
    # polars before 1.29 knows no engine, but a streaming flag - and before
    # polars 1.0 there was no streaming at all
    collect: Any = query.collect
    try:
        return cast("pl.DataFrame", collect(streaming=engine == "streaming"))
    except TypeError:
        return cast("pl.DataFrame", collect())


def _expression(plain: str, is_nan_version: bool, ddof: int) -> pl.Expr:
    """The expression of the group_by machinery for one function.

    The dispersion functions take the degrees of freedom, the others do not.
    """
    values = _KEPT if is_nan_version else _VALUES
    if plain == "var":
        return values.var(ddof=ddof)
    if plain == "std":
        return values.std(ddof=ddof)
    expressions = _NAN_EXPRESSIONS if is_nan_version else _EXPRESSIONS
    if plain not in expressions:
        raise NotImplementedError(f"the polars participant has no '{'nan' * is_nan_version}{plain}'")
    return expressions[plain]


def _correct_moment(plain: str, values: npt.NDArray[Any], counts: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The correction for the size of the group that pandas applies, and that
    polars does not: the biased moments of the population become the unbiased
    ones of the sample."""
    n = counts.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        if plain == "skew":
            return cast("npt.NDArray[Any]", values * np.sqrt(n * (n - 1)) / (n - 2))
        return cast(
            "npt.NDArray[Any]",
            (n + 1) * (n - 1) * (values + 3) / ((n - 2) * (n - 3)) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)),
        )


def aggregate(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[Any],
    func: str | Callable[..., Any] = "sum",
    ddof: int = 0,
) -> npt.NDArray[Any]:
    """The group_by of polars as a participant of the benchmark.

    Answers what ``numpy_groupies.aggregate`` answers for flat labels and flat
    values: a plain function answers a group that holds a nan with the nan,
    a ``nan...`` function leaves the nans out.  ``ddof`` defaults to 0 like in
    the rest of this package (the default of polars is 1).  A function the
    wrapper has no expression for raises NotImplementedError and is reported
    as "----".
    """
    refuse_temporal(a)
    name = name_function(func)
    is_nan_version = name is not None and name.startswith("nan")
    plain = "" if name is None else name.removeprefix("nan")
    if name == "nancumsum":
        # the nans count as zero in the nan-version, while the plain version
        # propagates them (issues #79 and #91)
        a = np.where(np.isnan(a), 0, a)
        plain, is_nan_version = "cumsum", False
    if name is None:
        # the callable gets the whole group, not its elements: implode() makes
        # a list of them, and the return type has to be told, since polars
        # cannot infer it from the callable
        expression = _VALUES.implode().map_elements(func, return_dtype=pl.Float64)
    else:
        expression = _expression(plain, is_nan_version, ddof)
    # the columns of the query: the labels and the values, and the position of
    # every value in the input - only the arg-reductions name it, so only they
    # get the column.  A sum does not read positions, and the 4MB of them
    # (measured 0.3ms of a 4.6ms cell, 2.2ms in the first calls of a process,
    # where their pages still have to arrive) are theirs to pay for
    columns: dict[str, pl.Series] = {
        "g": pl.Series("g", group_idx),
        "a": pl.Series("a", a),
    }
    if plain.startswith("arg"):
        columns["i"] = pl.Series("i", _positions(len(group_idx)))
    query = pl.LazyFrame(columns)
    if plain.startswith("cum") or plain == "sort":
        # the cumulative functions and the sort emit one value per input
        # item, so they are a window over the labels and not an aggregation of
        # them - the window keeps the rows of a group where they are
        if plain in ("cummax", "cummin"):
            # the running extremes of polars leave a nan behind them, while it
            # stays for the rest of its group in the package
            expression = pl.when(_VALUES.is_nan().cum_sum() > 0).then(float("nan")).otherwise(expression)
        window = query.with_columns(expression.over("g").alias("v"))
        # the in-memory engine, which keeps the order of the rows
        return _collect(window, "in-memory")["v"].to_numpy()
    # the groups a nan poisons are asked for in the same aggregation, which
    # is cheaper than a pass over the whole input in numpy (0.4ms of a cell
    # of 4.6ms)
    poisoned = plain in _POISONED_BY_NAN and not is_nan_version
    # the moments are corrected for the number of the values they are made
    # of, so it comes with them, out of the same aggregation
    corrected = plain in ("skew", "kurt")
    # the groups come in no order of their own: the result is scattered into
    # the output by the labels, so the order of the groups does not matter -
    # and not keeping it is faster (2.2ms against 3.1ms for a sum)
    grouped = query.group_by("g", maintain_order=False)
    columns_of_agg: list[pl.Expr] = [expression.alias("v")]
    if poisoned:
        columns_of_agg.append(_VALUES.is_nan().any().alias("n"))
    if corrected:
        columns_of_agg.append((_VALUES.is_not_nan().sum() if is_nan_version else pl.len()).alias("c"))
    result = _collect(grouped.agg(columns_of_agg), _engine(plain))

    labels = result["g"].to_numpy()
    if plain == "array":
        # a list per group: an array of arrays, as the package hands them out
        blocks = (values.to_numpy() for values in result["v"])
        return collect_blocks(labels, blocks, count_groups(group_idx), a.dtype)
    if plain == "topk":
        # a row per group, the largest value first; a group of fewer values
        # has nulls behind them, the nan of the matrix
        columns_of_k = [pl.col("v").list.get(k, null_on_oob=True).alias(str(k)) for k in range(TOPK)]
        return scatter_groups(labels, result.select(columns_of_k).to_numpy(), name)
    values = result["v"].to_numpy()
    if corrected:
        values = _correct_moment(plain, values, result["c"].to_numpy())
    ret = scatter_groups(labels, values, name)
    if poisoned:
        # the group that holds a nan has no position of an extreme, and the
        # nan for every other answer
        ret[labels[result["n"].to_numpy()]] = NO_POSITION if plain.startswith("arg") else np.nan
    return ret
