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
from numpy_groupies.registry import resolve_name


def name_function(func: str | Callable[..., Any]) -> str | None:
    """The name of a function of the package, by its name, an alias or the
    numpy function it stands for - None for a callable of the caller's own."""
    return resolve_name(func, aliasing)


def has_nan(a: npt.NDArray[Any]) -> bool:
    """Whether the values hold a nan - one pass, and no array of flags: the
    minimum of numpy answers a nan where there is one."""
    return a.dtype.kind in "fc" and bool(np.isnan(np.min(a)))


def scatter_groups(labels: npt.NDArray[Any], values: npt.NDArray[Any], name: str | None) -> npt.NDArray[Any]:
    """The answers of the groups in the order of the labels: the array this
    package answers with.

    The libraries answer a row per group they found, in an order of their
    own.  The largest label says how many groups there are - a pass over the
    groups, not over the values.
    """
    fill_value = np.nan if name is None else default_fill_value(name, values.dtype)  # type: ignore[arg-type]
    ret = np.full(int(labels.max()) + 1, fill_value, dtype=values.dtype)
    ret[labels] = values
    return ret
