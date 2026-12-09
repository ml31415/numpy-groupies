"""The pandas participant of the benchmark: its groupby machinery.

A reference for the numbers of the implementations of this package, not a
backend of it: the wrapper turns one call of ``aggregate`` into the call of
pandas that answers the same, and the answer back into an array.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from numpy_groupies.benchmarks._shared import (
    NO_POSITION,
    TOPK,
    collect_blocks,
    name_function,
    refuse_temporal,
    scatter_groups,
)

if int(pd.__version__.split(".")[0]) < 3:
    # the median, the moments, first and last of a groupby take ``skipna``
    # since pandas 3 - before, the participant could not ask them for the
    # answer of the package
    raise ImportError("the pandas participant of the benchmark needs pandas 3")

# the reductions of pandas that take ``skipna``: with it they leave the nans
# out, as the ``nan...`` functions of this package do, and without it a nan
# is a value - the group that holds one answers with it
_SKIPNA_REDUCTIONS = frozenset(
    ["sum", "prod", "min", "max", "mean", "median", "skew", "kurt", "first", "last", "any", "all"]
)
_CUMULATIONS = frozenset(["cumsum", "cumprod", "cummax", "cummin"])


def _group(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> Any:
    """The values grouped by their labels.

    A Series over the raw array skips the construction of a DataFrame (~2ms),
    and ``copy=False`` lets it take the buffer of the array instead of a copy
    of it (0.009ms against 0.215ms for 500 000 float64 values).  ``sort=False``:
    the answers are scattered by their labels, so the order of the groups does
    not matter.
    """
    return pd.Series(a, copy=False).groupby(group_idx, sort=False)


def _reduce_positions(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], method: str, is_nan_version: bool
) -> npt.NDArray[Any]:
    """The position of the extreme of every group in the input.

    The index of the Series is the position, so ``idxmax`` names it - and
    raises for a group that holds a nan (``skipna=False``) as for a group of
    nans alone (``skipna=True``), where this package answers the fill value.
    So the rows of the nans are left out before, and the groups without an
    extreme are filled: every group of nans alone for the nan function, every
    group that holds one for the plain function.
    """
    series = pd.Series(a, copy=False)
    is_nan = series.isna().to_numpy()
    kept = series[~is_nan]
    result = getattr(kept.groupby(group_idx[~is_nan], sort=False), method)()
    ret = np.full(int(group_idx.max()) + 1, NO_POSITION, dtype=np.int64)
    ret[result.index.to_numpy()] = result.to_numpy()
    if not is_nan_version:
        ret[group_idx[is_nan]] = NO_POSITION
    return ret


# the callables the numba engine of pandas refused
_NOT_COMPILED: set[Callable[..., Any]] = set()


@functools.cache
def _compile_kernel(func: Callable[..., Any]) -> Callable[..., Any] | None:
    """The callable as the kernel the numba engine of pandas compiles - the
    values and the index of a group are its arguments - or None without numba.

    One kernel per callable: pandas keeps what it compiled by the kernel it
    was handed.
    """
    try:
        from numba.extending import register_jitable  # noqa: PLC0415 - numba is optional to this participant
    except ImportError:
        return None
    jitable = register_jitable(func)

    def kernel(values: Any, index: Any) -> Any:
        return jitable(values)

    return kernel


def _aggregate_callable(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], func: Callable[..., Any]) -> Any:
    """A callable of the caller's own over the groups: compiled by the numba
    engine of pandas where it compiles (28ms against 103ms for the callable of
    the benchmark), run by the interpreter where it does not.  A callable the
    compiler refused once is not handed to it again: a timed call would pay
    for the refusal every time."""
    kernel = None if func in _NOT_COMPILED else _compile_kernel(func)
    if kernel is not None:
        try:
            return _group(group_idx, a).aggregate(kernel, engine="numba")
        except Exception:  # noqa: BLE001 - whatever the compiler says about a callable it does not take
            _NOT_COMPILED.add(func)
    return _group(group_idx, a).aggregate(func)


def _sort(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The values of every group in their order, in the rows of the group.

    The frame ordered by the labels and the values holds the answers group
    by group; ordered by the labels alone - stably - it names the rows they
    belong into.  A nan goes last in the order of pandas.

    ``transform(np.sort)`` is quicker for few groups (127ms against 180ms for
    a thousand) and calls python once a group: 8.7s against 0.25s for a
    hundred thousand.  The ordering does not care how many groups there are.
    """
    frame = pd.DataFrame({"g": group_idx, "a": a}, copy=False)
    ret = np.empty(len(a), dtype=a.dtype)
    ret[frame["g"].sort_values(kind="stable").index.to_numpy()] = frame.sort_values(["g", "a"])["a"].to_numpy()
    return ret


def _topk(group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """The largest values of every group, a row per group and the largest
    first; a group of fewer values is filled up with the nan.

    The values without their nans are ordered once, and the first of every
    group are its largest - ``GroupBy.nlargest`` orders group by group and
    took six times as long (528ms against 87ms).
    """
    ordered = pd.Series(a, copy=False).dropna().sort_values(ascending=False, kind="stable")
    labels = group_idx[ordered.index.to_numpy()]
    ranks = ordered.groupby(labels, sort=False).cumcount().to_numpy()
    is_kept = ranks < TOPK
    ret = np.full((int(group_idx.max()) + 1, TOPK), np.nan)
    ret[labels[is_kept], ranks[is_kept]] = ordered.to_numpy()[is_kept]
    return ret


def _reduce(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any], plain: str, is_nan_version: bool, ddof: int
) -> Any:
    """The Series of the answers of the groups, for a function of the package."""
    if plain in ("var", "std"):
        return getattr(_group(group_idx, a), plain)(ddof=ddof, skipna=is_nan_version)
    if plain == "all" and is_nan_version:
        # the truth of the values that are no nan, and no truth of a group of
        # nans alone: the smallest truth of a group is its ``all``, and the
        # nan of a group without one is no truth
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
        # the cython any/all kernels on the flags of the nans - a python
        # callable pushed through groupby.aggregate is ~10x slower
        grouped = _group(group_idx, np.isnan(a))
        return grouped.any() if plain == "anynan" else grouped.all()
    if plain == "quantile":
        # GroupBy.quantile() leaves the nans out and takes no skipna
        return _group(group_idx, a).quantile(0.5)
    if plain == "sumofsquares":
        return _group(group_idx, a * a).sum(skipna=is_nan_version)
    if plain == "mode":
        # the counts of the values of every group, without the nans: the
        # largest count names the mode, the smallest value where several
        # share it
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
    """The groupby of pandas as a participant of the benchmark.

    Answers what ``numpy_groupies.aggregate`` answers for flat labels and flat
    values: a plain function answers a group that holds a nan with the nan,
    a ``nan...`` function leaves the nans out.  ``ddof`` defaults to 0 like in
    the rest of this package (the default of pandas is 1).  A function pandas
    has no counterpart of raises NotImplementedError and is reported as "----".
    """
    refuse_temporal(a)
    name = name_function(func)
    if name is None:
        # a callable of the caller's own: the groupby machinery runs it
        result = _aggregate_callable(group_idx, a, cast("Callable[..., Any]", func))
        return scatter_groups(result.index.to_numpy(), result.to_numpy(), None)
    is_nan_version = name.startswith("nan")
    plain = name.removeprefix("nan")
    if plain in _CUMULATIONS:
        if is_nan_version:
            if plain != "cumsum":
                raise NotImplementedError(f"the pandas participant has no '{name}'")
            # the nans count as zero: the skipping cumsum of pandas keeps
            # them in place instead (issues #79 and #91)
            return np.asarray(_group(group_idx, np.where(np.isnan(a), 0, a)).cumsum().to_numpy())
        # a nan stays in its group from where it stands (issue #91)
        return np.asarray(getattr(_group(group_idx, a), plain)(skipna=False).to_numpy())
    if plain == "sort":
        return _sort(group_idx, a)
    if plain == "array":
        # the values of every group as they stand: the rows of the groups
        # are what the groupby knows, and the values are taken by them - the
        # walk over the groups themselves makes a Series of each (131ms
        # against 42ms for ten thousand groups)
        indices = _group(group_idx, a).indices
        return collect_blocks(indices.keys(), (a[rows] for rows in indices.values()), int(group_idx.max()) + 1, a.dtype)
    if plain == "topk":
        return _topk(group_idx, a)
    if plain in ("argmax", "argmin"):
        return _reduce_positions(group_idx, a, "idxmax" if plain == "argmax" else "idxmin", is_nan_version)
    result = _reduce(group_idx, a, plain, is_nan_version, ddof)
    # the counts of the values leave a group of nans alone out
    size = int(group_idx.max()) + 1 if plain == "mode" else None
    ret = scatter_groups(result.index.to_numpy(), result.to_numpy(), name, size)
    if plain == "quantile" and not is_nan_version:
        # the quantile of pandas knows no ``skipna``: the groups that hold a
        # nan are answered with it afterwards
        ret[np.bincount(group_idx, weights=np.isnan(a), minlength=len(ret)) > 0] = np.nan
    return ret
