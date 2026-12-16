"""The pure python implementation of aggregate: the operations of the package
computed with python numbers, behind one dispatch.

The entry point of the implementation is here - the operations themselves live
in ``ops``, the table that dispatches a name to them in ``dispatching``, and
the composition of the groups in ``compose``.  ``dispatch`` is the table of
that dispatch, as in every backend: every name of a function and its aliases,
with the operation of this backend behind it.
"""

from __future__ import annotations

from typing import Any

from numpy_groupies.functions import bind_functions
from numpy_groupies.npg_purepy.api import aggregate, unpack
from numpy_groupies.npg_purepy.dispatching import dispatch as dispatch
from numpy_groupies.registry import function_names
from numpy_groupies.validation import MODULE_NO_ATTRIBUTE

__all__ = ["aggregate", "unpack"]


# ---------------------------------------------------------------------------
# the functions of the backend, by their name
#
# one entry point per function of the package, calling the entry point of the
# backend with the name of its function

_functions = bind_functions(aggregate, function_names())


def __getattr__(name: str) -> Any:
    """The function of the backend, by its name."""
    try:
        return _functions[name]
    except KeyError:
        raise AttributeError(MODULE_NO_ATTRIBUTE.format(module=__name__, name=name)) from None


def __dir__() -> list[str]:
    """The names of the functions of the backend, among the module's own."""
    return sorted(set(globals()) | set(_functions))
