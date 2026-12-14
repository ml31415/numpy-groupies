"""The registry of the pure python implementation: every operation under the
name it answers to, and the dispatch behind a name or a callable of the caller."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from numpy_groupies.npg_purepy.ops import OPS
from numpy_groupies.registry import (
    Registry,
    Resolved,
    add_nan_forms,
    custom_callable,
)
from numpy_groupies.registry import (
    aliasing_py as aliasing,
)

_op_dict: dict[str, Callable[..., Any]] = add_nan_forms(OPS)


def _custom_operation(func: Any) -> Resolved:
    """The operation of a func that missed the table: a callable, run as it is."""
    callable_ = custom_callable(func)
    return Resolved(callable_, callable_)


dispatch = Registry(_op_dict, aliasing, _custom_operation)
