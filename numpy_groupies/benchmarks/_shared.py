"""What the participants of the benchmark share: the name of the function,
and the way from the groups of their library to the array of this package.

A participant answers what this package answers - a plain function answers a
group that holds a nan with the nan, a ``nan...`` function leaves the nans
out.  Of this package it calls only these helpers and ``count_groups``; the
rest of the measured time is its library's.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import func_argument_default
from numpy_groupies.npg_numpy.dispatching import aliasing
from numpy_groupies.registry import resolve_name

# the values the topk of the benchmark asks for: the default of the package
TOPK = int(func_argument_default("topk", "k"))
# the position of an extreme a group does not have
NO_POSITION = int(default_fill_value("argmax", np.int64))  # type: ignore[arg-type]


def name_function(func: str | Callable[..., Any]) -> str | None:
    """The name of a function of the package, by its name, an alias or the
    numpy function it stands for - None for a callable of the caller's own."""
    return resolve_name(func, aliasing)


def refuse_temporal(a: npt.NDArray[Any]) -> None:
    """Raise NotImplementedError for temporal values: the participants are
    measured on numbers."""
    if a.dtype.kind in "mM":
        raise NotImplementedError("the participants of the benchmark are measured on numbers")


def collect_blocks(labels: Any, blocks: Any, n_groups: int, dtype: np.dtype) -> npt.NDArray[np.object_]:
    """The values of every group as an array of arrays, as the package hands
    them out - a group without a value holds an empty one."""
    ret = np.empty(n_groups, dtype=object)
    empty = np.empty(0, dtype)
    for i in range(n_groups):
        ret[i] = empty
    for label, block in zip(labels, blocks):
        ret[label] = block
    return ret


def scatter_groups(
    labels: npt.NDArray[Any], values: npt.NDArray[Any], name: str | None, size: int | None = None
) -> npt.NDArray[Any]:
    """The answers of the groups placed by their labels into an array of the
    default fill: one past the largest label long, or ``size`` where a
    library leaves a group out."""
    fill_value = np.nan if name is None else default_fill_value(name, values.dtype)  # type: ignore[arg-type]
    # a value per group, or a row of them
    n_groups = int(labels.max()) + 1 if size is None else size
    ret = np.full((n_groups, *values.shape[1:]), fill_value, dtype=values.dtype)
    ret[labels] = values
    return ret
