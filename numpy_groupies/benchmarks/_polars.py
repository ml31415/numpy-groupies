"""The group_by of polars as a participant of the benchmark."""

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
    """The first input position of the extreme of a group, the nans last.
    ``arg_min``/``arg_max`` are faster but name any position of a tie."""
    return (
        pl.col("i").sort_by(_VALUES.fill_nan(None), descending=descending, nulls_last=True, maintain_order=True).first()
    )


def _reduce_kept_position(descending: bool) -> pl.Expr:
    """``_reduce_position`` among the values that are no nan; a group of nans
    alone answers the fill."""
    return pl.when(_VALUES.is_not_nan().any()).then(_reduce_position(descending)).otherwise(NO_POSITION)


# the plain functions: a nan is a value; where polars drops or orders it, the
# group is answered with the nan afterwards (``_POISONED_BY_NAN``)
_EXPRESSIONS: dict[str, pl.Expr] = {
    "sum": _VALUES.sum(),
    "prod": _VALUES.product(),
    "sumofsquares": (_VALUES * _VALUES).sum(),
    # the null of the first pair is no part of the sum
    "trapezoid": ((_VALUES + _VALUES.shift(1)) / 2).sum(),
    # a nan is the largest value to polars and goes last
    "sort": _VALUES.sort(),
    "array": _VALUES,
    "min": _VALUES.nan_min(),
    "max": _VALUES.nan_max(),
    "mean": _VALUES.mean(),
    "median": _VALUES.median(),
    # polars interpolates to the nearest value by default
    "quantile": _VALUES.quantile(0.5, interpolation="linear"),
    # biased moments, corrected by ``_correct_moment``
    "skew": _VALUES.skew(),
    "kurt": _VALUES.kurtosis(),
    "first": _VALUES.first(),
    "last": _VALUES.last(),
    "cumsum": _VALUES.cum_sum(),
    "cumprod": _VALUES.cum_prod(),
    "cummax": _VALUES.cum_max(),
    "cummin": _VALUES.cum_min(),
    # a nan is true
    "all": (_VALUES != 0).all(),
    "any": (_VALUES != 0).any(),
    "len": _VALUES.len(),
    "nunique": _VALUES.n_unique(),
    "anynan": _VALUES.is_nan().any(),
    "allnan": _VALUES.is_nan().all(),
    "argmax": _reduce_position(descending=True),
    "argmin": _reduce_position(descending=False),
    # no nan variant, the nans left out; the smallest mode among a tie
    "mode": _KEPT.mode().min(),
    "topk": _KEPT.top_k(TOPK).sort(descending=True),
}

# the ``nan...`` functions: the values without their nans; a group of nans
# alone answers a null, the fill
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


# the plain functions polars answers without the nan of a group
_POISONED_BY_NAN = frozenset(["median", "quantile", "argmax", "argmin", "skew", "kurt"])

# faster in the in-memory engine than in the streaming one
_IN_MEMORY = frozenset(["prod", "median", "quantile"])

# the lengths of the input whose positions are kept
_CACHED_POSITIONS = 8


@functools.lru_cache(maxsize=_CACHED_POSITIONS)
def _positions(size: int) -> npt.NDArray[np.intp]:
    """The positions of the input for the arg-reductions, cached per length."""
    return np.arange(size)


def _has_engine_argument() -> bool:
    """Whether ``collect`` takes ``engine=`` (polars 1.29 and later)."""
    try:
        pl.LazyFrame({"a": [1.0]}).collect(engine="in-memory")
    except TypeError:
        return False
    return True


_HAS_ENGINES = _has_engine_argument()


def _engine(plain: str) -> Engine:
    """The faster engine for the aggregation of a function."""
    return "in-memory" if plain in _IN_MEMORY else "streaming"


def _collect(query: pl.LazyFrame, engine: Engine) -> pl.DataFrame:
    """The result of a lazy query, collected by ``engine`` where polars
    knows engines (the eager frame always takes the slower in-memory one)."""
    if _HAS_ENGINES:
        return query.collect(engine=engine)
    # before 1.29 a streaming flag, before 1.0 neither
    collect: Any = query.collect
    try:
        return cast("pl.DataFrame", collect(streaming=engine == "streaming"))
    except TypeError:
        return cast("pl.DataFrame", collect())


def _expression(plain: str, is_nan_version: bool, ddof: int) -> pl.Expr:
    """The expression of one function; ``var`` and ``std`` take ``ddof``."""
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
    """The biased ``skew`` or ``kurt`` of polars corrected for the sample size,
    as pandas and this package answer them."""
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
    """The group_by of polars as a participant; ``ddof`` defaults to 0 (polars:
    1), a function without an expression raises NotImplementedError."""
    refuse_temporal(a)
    name = name_function(func)
    is_nan_version = name is not None and name.startswith("nan")
    plain = "" if name is None else name.removeprefix("nan")
    if name == "nancumsum":
        # the nans count as zero
        a = np.where(np.isnan(a), 0, a)
        plain, is_nan_version = "cumsum", False
    if name is None:
        # the whole group as one list; polars cannot infer the return type
        expression = _VALUES.implode().map_elements(func, return_dtype=pl.Float64)
    else:
        expression = _expression(plain, is_nan_version, ddof)
    # the positions only for the arg-reductions, which read them
    columns: dict[str, pl.Series] = {
        "g": pl.Series("g", group_idx),
        "a": pl.Series("a", a),
    }
    if plain.startswith("arg"):
        columns["i"] = pl.Series("i", _positions(len(group_idx)))
    query = pl.LazyFrame(columns)
    if plain.startswith("cum") or plain == "sort":
        # a value per input row: a window over the labels
        if plain in ("cummax", "cummin"):
            # a nan carries to the end of its group, as in the package
            expression = pl.when(_VALUES.is_nan().cum_sum() > 0).then(float("nan")).otherwise(expression)
        window = query.with_columns(expression.over("g").alias("v"))
        # the in-memory engine keeps the order of the rows
        return _collect(window, "in-memory")["v"].to_numpy()
    # the groups a nan poisons, and the counts of the moments, come out of
    # the same aggregation
    poisoned = plain in _POISONED_BY_NAN and not is_nan_version
    corrected = plain in ("skew", "kurt")
    # the groups unordered: the answers are scattered by their labels
    grouped = query.group_by("g", maintain_order=False)
    columns_of_agg: list[pl.Expr] = [expression.alias("v")]
    if poisoned:
        columns_of_agg.append(_VALUES.is_nan().any().alias("n"))
    if corrected:
        columns_of_agg.append((_VALUES.is_not_nan().sum() if is_nan_version else pl.len()).alias("c"))
    result = _collect(grouped.agg(columns_of_agg), _engine(plain))

    labels = result["g"].to_numpy()
    if plain == "array":
        blocks = (values.to_numpy() for values in result["v"])
        return collect_blocks(labels, blocks, count_groups(group_idx), a.dtype)
    if plain == "topk":
        # nulls behind a group of fewer values, the nan of the matrix
        columns_of_k = [pl.col("v").list.get(k, null_on_oob=True).alias(str(k)) for k in range(TOPK)]
        return scatter_groups(labels, result.select(columns_of_k).to_numpy(), name)
    values = result["v"].to_numpy()
    if corrected:
        values = _correct_moment(plain, values, result["c"].to_numpy())
    ret = scatter_groups(labels, values, name)
    if poisoned:
        ret[labels[result["n"].to_numpy()]] = NO_POSITION if plain.startswith("arg") else np.nan
    return ret
