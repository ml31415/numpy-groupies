"""The numpy implementation of aggregate. ``dispatch`` maps every function name and alias to its operation."""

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


# the functions of the implementation by name, e.g. ``npg_numpy.sum``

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
