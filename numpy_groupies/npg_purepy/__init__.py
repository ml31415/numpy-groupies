"""The pure python implementation of aggregate: ``aggregate`` in ``api``, the operations in ``ops``, the
dispatch in ``dispatching``, the groups in ``compose``.
"""

from __future__ import annotations

from typing import Any

from numpy_groupies.functions import bind_functions
from numpy_groupies.npg_purepy.api import aggregate, unpack
from numpy_groupies.npg_purepy.dispatching import dispatch as dispatch
from numpy_groupies.registry import function_names
from numpy_groupies.validation import MODULE_NO_ATTRIBUTE

__all__ = ["aggregate", "unpack"]


# the functions of the implementation by name, e.g. ``npg_purepy.sum``

_functions = bind_functions(aggregate, function_names())


def __getattr__(name: str) -> Any:
    """The function of the implementation, by its name."""
    try:
        return _functions[name]
    except KeyError:
        raise AttributeError(MODULE_NO_ATTRIBUTE.format(module=__name__, name=name)) from None


def __dir__() -> list[str]:
    """The names of the functions of the implementation, among the module's own."""
    return sorted(set(globals()) | set(_functions))
