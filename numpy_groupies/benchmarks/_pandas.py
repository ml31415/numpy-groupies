"""The groupby of pandas as a participant of the benchmark."""

import functools
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from numba.extending import register_jitable

from numpy_groupies.benchmarks._shared import (
    NO_POSITION,
    TOPK,
    collect_blocks,
    name_function,
    refuse_temporal,
    scatter_groups,
)
from numpy_groupies.validation import count_groups

if int(pd.__version__.split(".")[0]) < 3:
    # the median, the moments, first and last take ``skipna`` since pandas 3
    raise ImportError("the pandas participant of the benchmark needs pandas 3")

# the reductions of pandas that take ``skipna``: True for the ``nan...``
# functions, False for the plain ones
_SKIPNA_REDUCTIONS = frozenset(
    ["sum", "prod", "min", "max", "mean", "median", "skew", "kurt", "first", "last", "any", "all"]
)
_CUMULATIONS = frozenset(["cumsum", "cumprod", "cummax", "cummin"])


def _group(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> Any:
    """The values grouped by their labels: a Series over the buffer of the
    array (no DataFrame, no copy), the groups unsorted."""
    return pd.Series(a, copy=False).groupby(group_idx, sort=False)


def _reduce_positions(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], method: str, is_nan_version: bool
) -> npt.NDArray[Any]:
    """The input position of the extreme of every group.  ``idxmax`` raises
    where this package answers the fill, so the nans are dropped first and
    the groups without an extreme (of nans alone; for the plain function any
    with a nan) answer ``NO_POSITION``."""
    series = pd.Series(a, copy=False)
    is_nan = series.isna().to_numpy()
    kept = series[~is_nan]
    result = getattr(kept.groupby(group_idx[~is_nan], sort=False), method)()
    ret = np.full(count_groups(group_idx), NO_POSITION, dtype=np.int64)
    ret[result.index.to_numpy()] = result.to_numpy()
    if not is_nan_version:
        ret[group_idx[is_nan]] = NO_POSITION
    return ret


# the callables the numba engine of pandas refused
_NOT_COMPILED: set[Callable[..., Any]] = set()


@functools.cache
def _compile_kernel(func: Callable[..., Any]) -> Callable[..., Any]:
    """The callable as a kernel of the numba engine of pandas, one per
    callable: pandas caches its compiles by the kernel."""
    jitable = register_jitable(func)

    def kernel(values: Any, index: Any) -> Any:
        return jitable(values)

    return kernel


def _aggregate_callable(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], func: Callable[..., Any]) -> Any:
    """A callable of the caller's own over the groups: compiled by the numba
    engine of pandas where it compiles, interpreted where not; a callable
    refused once is not offered again."""
    kernel = None if func in _NOT_COMPILED else _compile_kernel(func)
    if kernel is not None:
        try:
            return _group(group_idx, a).aggregate(kernel, engine="numba")
        except Exception:  # noqa: BLE001 - whatever the compiler says about a callable it does not take
            _NOT_COMPILED.add(func)
    return _group(group_idx, a).aggregate(func)


def _sort(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The values of every group in their order, in the rows of the group, a
    nan last: one sort by labels and values, placed by a stable sort of the
    labels (``transform(np.sort)`` calls python once per group)."""
    frame = pd.DataFrame({"g": group_idx, "a": a}, copy=False)
    ret = np.empty(len(a), dtype=a.dtype)
    ret[frame["g"].sort_values(kind="stable").index.to_numpy()] = frame.sort_values(["g", "a"])["a"].to_numpy()
    return ret


def _topk(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The ``TOPK`` largest values of every group, a row per group, the
    largest first and nan-padded; one sort of all values (``nlargest`` took
    six times as long)."""
    ordered = pd.Series(a, copy=False).dropna().sort_values(ascending=False, kind="stable")
    labels = group_idx[ordered.index.to_numpy()]
    ranks = ordered.groupby(labels, sort=False).cumcount().to_numpy()
    is_kept = ranks < TOPK
    ret = np.full((count_groups(group_idx), TOPK), np.nan)
    ret[labels[is_kept], ranks[is_kept]] = ordered.to_numpy()[is_kept]
    return ret


def _reduce(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], plain: str, is_nan_version: bool, ddof: int
) -> Any:
    """The Series of the answers of the groups, for a function of the package."""
    if plain in ("var", "std"):
        return getattr(_group(group_idx, a), plain)(ddof=ddof, skipna=is_nan_version)
    if plain == "all" and is_nan_version:
        # the smallest flag of a group is its ``all``; a group of nans alone
        # has none and is not true
        truth = (a != 0).astype(np.float64)
        truth[np.isnan(a)] = np.nan
        return _group(group_idx, truth).min() == 1.0
    if plain in _SKIPNA_REDUCTIONS:
        return getattr(_group(group_idx, a), plain)(skipna=is_nan_version)
    if plain == "len":
        grouped = _group(group_idx, a)
        return grouped.count() if is_nan_version else grouped.size()
    if plain == "nunique":
        # pandas counts the nans as a value of their own with dropna=False
        return _group(group_idx, a).nunique(dropna=is_nan_version)
    if plain in ("anynan", "allnan"):
        # the cython any/all on the flags of the nans
        grouped = _group(group_idx, np.isnan(a))
        return grouped.any() if plain == "anynan" else grouped.all()
    if plain == "quantile":
        # GroupBy.quantile() leaves the nans out and takes no skipna
        return _group(group_idx, a).quantile(0.5)
    if plain == "sumofsquares":
        return _group(group_idx, a * a).sum(skipna=is_nan_version)
    if plain == "mode":
        # the largest count, the smallest value among a tie
        counts = _group(group_idx, a).value_counts(sort=False).rename("n").reset_index(name="n")
        counts.columns = ["g", "a", "n"]
        modes = counts.sort_values(["n", "a"], ascending=[False, True]).drop_duplicates("g")
        return modes.set_index("g")["a"]
    raise NotImplementedError(f"the pandas participant has no '{plain}'")


def aggregate(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[Any],
    func: str | Callable[..., Any] = "sum",
    ddof: int = 0,
) -> npt.NDArray[Any]:
    """The groupby of pandas as a participant; ``ddof`` defaults to 0 (pandas:
    1), a function without a counterpart raises NotImplementedError."""
    refuse_temporal(a)
    name = name_function(func)
    if name is None:
        result = _aggregate_callable(group_idx, a, cast("Callable[..., Any]", func))
        return scatter_groups(result.index.to_numpy(), result.to_numpy(), None)
    is_nan_version = name.startswith("nan")
    plain = name.removeprefix("nan")
    if plain in _CUMULATIONS:
        if is_nan_version:
            if plain != "cumsum":
                raise NotImplementedError(f"the pandas participant has no '{name}'")
            # the nans count as zero; pandas keeps them in place
            return np.asarray(_group(group_idx, np.where(np.isnan(a), 0, a)).cumsum().to_numpy())
        # a nan carries to the end of its group
        return np.asarray(getattr(_group(group_idx, a), plain)(skipna=False).to_numpy())
    if plain == "sort":
        return _sort(group_idx, a)
    if plain == "array":
        # the rows of the groups; walking the groups makes a Series of each
        indices = _group(group_idx, a).indices
        return collect_blocks(indices.keys(), (a[rows] for rows in indices.values()), count_groups(group_idx), a.dtype)
    if plain == "topk":
        return _topk(group_idx, a)
    if plain in ("argmax", "argmin"):
        return _reduce_positions(group_idx, a, "idxmax" if plain == "argmax" else "idxmin", is_nan_version)
    result = _reduce(group_idx, a, plain, is_nan_version, ddof)
    # the counts of the values leave a group of nans alone out
    size = count_groups(group_idx) if plain == "mode" else None
    ret = scatter_groups(result.index.to_numpy(), result.to_numpy(), name, size)
    if plain == "quantile" and not is_nan_version:
        # the quantile of pandas takes no ``skipna``: the groups with a nan
        ret[np.bincount(group_idx, weights=np.isnan(a), minlength=len(ret)) > 0] = np.nan
    return ret
