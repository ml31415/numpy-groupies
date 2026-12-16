"""The numpy implementation of aggregate: the vectorized operations, one per
function, behind one dispatch shared with the other numpy based backend.

``dispatch`` is the table of that dispatch, as in every backend: every name of
a function and its aliases, with the operation of this backend behind it.
"""

from typing import Any

from numpy_groupies.functions import bind_functions
from numpy_groupies.npg_numpy.api import aggregate
from numpy_groupies.npg_numpy.dispatching import dispatch as dispatch
from numpy_groupies.npg_numpy.gather import unpack
from numpy_groupies.npg_numpy.labeling import factorize, to_labels
from numpy_groupies.npg_numpy.ops.collect import blocks_to_object_array
from numpy_groupies.npg_numpy.steps import step_count, step_indices
from numpy_groupies.registry import function_names
from numpy_groupies.validation import MODULE_NO_ATTRIBUTE

__all__ = [
    "aggregate",
    "blocks_to_object_array",
    "factorize",
    "step_count",
    "step_indices",
    "to_labels",
    "unpack",
]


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
