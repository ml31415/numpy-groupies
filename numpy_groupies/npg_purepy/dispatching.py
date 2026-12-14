"""The registry of the pure python implementation: every operation under the
name it answers to, and the dispatch behind a name or a callable of the caller."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from numpy_groupies.npg_purepy.ops import OPS
from numpy_groupies.registry import (
    Registry,
    Resolved,
    custom_callable,
    funcs_no_separate_nan,
)
from numpy_groupies.registry import (
    aliasing_py as aliasing,
)

_op_dict: dict[str, Callable[..., Any]] = dict(OPS)
# the nan form of a function is the operation itself, called under the name
# that makes the driver leave the nans out - but for the ones that register a
# nan form of their own
for _name, _op in list(_op_dict.items()):
    if _name not in funcs_no_separate_nan and not _name.startswith("nan"):
        _op_dict.setdefault("nan" + _name, _op)


def _custom_operation(func: Any) -> Resolved:
    """The operation of a func that missed the table: a callable, run as it is."""
    callable_ = custom_callable(func)
    return Resolved(callable_, callable_)


dispatch = Registry(_op_dict, aliasing, _custom_operation)
