"""The pandas participant of the benchmark: its groupby machinery.

A reference for the numbers of the implementations of this package, not a
backend of it: the wrapper turns one call of ``aggregate`` into the call of
pandas that answers the same, and the answer back into an array.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from numpy_groupies.benchmarks._shared import name_function, scatter_groups

# the reductions of pandas that take ``skipna``: with it they leave the nans
# out, as the ``nan...`` functions of this package do, and without it a nan
# is a value - the group that holds one answers with it
_SKIPNA_REDUCTIONS = frozenset(
    ["sum", "prod", "min", "max", "mean", "median", "var", "std", "skew", "kurt", "first", "last", "any"]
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
    ret = np.full(int(group_idx.max()) + 1, -1, dtype=np.int64)
    ret[result.index.to_numpy()] = result.to_numpy()
    if not is_nan_version:
        ret[group_idx[is_nan]] = -1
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
    if plain in _SKIPNA_REDUCTIONS or plain == "all":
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
    name = name_function(func)
    if name is None:
        # a callable of the caller's own: the groupby machinery runs it
        result = _group(group_idx, a).aggregate(func)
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
    if plain in ("argmax", "argmin"):
        return _reduce_positions(group_idx, a, "idxmax" if plain == "argmax" else "idxmin", is_nan_version)
    result = _reduce(group_idx, a, plain, is_nan_version, ddof)
    ret = scatter_groups(result.index.to_numpy(), result.to_numpy(), name)
    if plain == "quantile" and not is_nan_version:
        # the quantile of pandas knows no ``skipna``: the groups that hold a
        # nan are answered with it afterwards
        ret[np.bincount(group_idx, weights=np.isnan(a), minlength=len(ret)) > 0] = np.nan
    return ret
