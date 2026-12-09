"""What the group-by participants of the benchmark share: the name of the
function they are asked for, and the way from the groups of their library to
the array the benchmark compares.

A participant calls its library and nothing of this package in between: what
its library checks, labels, hashes or sorts on the way is its own business
and part of the time that is measured.  What it has to hand back is the
answer of this package - a plain function answers a group that holds a nan
with the nan, a ``nan...`` function leaves the nans out - since a number
measured on another answer says nothing.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.driver import aliasing
from numpy_groupies.fills import default_fill_value
from numpy_groupies.functions import func_argument_default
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
    """The participants are measured on numbers: the temporal table holds the
    two backends of this package alone, and a participant reports a temporal
    input as a function it does not have."""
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
    """The answers of the groups in the order of the labels: the array this
    package answers with.

    The libraries answer a row per group they found, in an order of their
    own.  The largest label says how many groups there are - a pass over the
    groups, not over the values.  Where a library leaves a group out of its
    answer, the caller names the ``size`` itself.
    """
    fill_value = np.nan if name is None else default_fill_value(name, values.dtype)  # type: ignore[arg-type]
    # a value per group, or a row of them
    n_groups = int(labels.max()) + 1 if size is None else size
    ret = np.full((n_groups, *values.shape[1:]), fill_value, dtype=values.dtype)
    ret[labels] = values
    return ret
