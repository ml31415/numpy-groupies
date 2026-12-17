"""Object columns: taken as columns of strings only, in every backend and in the reference - cast into
numpy's strings before anything else, and refused with a ``TypeError`` where they hold anything else.
"""

from decimal import Decimal

import numpy as np
import pytest

from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when, is_numba, is_purepy

GROUP_IDX = np.array([0, 0, 1, 3, 1])
# group 2 holds no value
WORDS = np.array(["pear", "apple", "fig", "date", "fig"], dtype=object)
STRING_FUNCS = sorted(name for name, spec in FUNCTIONS.items() if spec.strings)

_ANSWERED_CALLS = [
    *[{"func": func} for func in STRING_FUNCS],
    {"func": "nanmax"},
    # a fill longer than the strings widens the answer, as for a column of strings
    {"func": "first", "fill_value": "no value at all"},
]

# an object column holding something else than strings, and the first value of it
_REFUSED_COLUMNS = {
    "numbers": [3, 1, 2, 5, 4],
    "mixed": ["pear", 3, "fig", "date", "fig"],
    "None": ["pear", "apple", None, "date", "fig"],
    "nan": ["pear", np.nan, "fig", "date", "fig"],
    "Decimal": [Decimal("1.5"), "apple", "fig", "date", "fig"],
    "bytes": ["pear", b"apple", "fig", "date", "fig"],
    "bool": ["pear", "apple", "fig", True, "fig"],
}
_REFUSED_VALUES = [
    *[np.array(values, dtype=object) for values in _REFUSED_COLUMNS.values()],
    # a sequence numpy reads as objects
    ["pear", "apple", None, "date", "fig"],
]
_REFUSED_IDS = [*_REFUSED_COLUMNS, "list with None"]


def _listed(answer):
    """The answer as a list, the sequence of a group (``array``, ``topk``) as a list too."""
    return [list(item) if np.ndim(item) else item for item in answer]


def _call_id(kwargs):
    return ",".join(f"{key}={value!r}" for key, value in kwargs.items())


@pytest.mark.parametrize("kwargs", _ANSWERED_CALLS, ids=_call_id)
def test_object_column_of_strings_answers_what_the_reference_answers(impl, kwargs):
    """A column of strings, in the dtype of the reference's answer: strings, no objects."""
    actual = impl.aggregate(GROUP_IDX, WORDS, **kwargs)
    desired = aggregate_ref(GROUP_IDX, WORDS, **kwargs)
    assert _listed(actual) == _listed(desired)
    assert is_purepy(impl) or actual.dtype == desired.dtype


@deselect_when(
    lambda impl, door, values: (
        (door == "kernel" and not is_numba(impl)) or (is_purepy(impl) and isinstance(values, list))
    ),
    reason="the kernels are numba's; a list holds the python values of the pure python backend",
)
@pytest.mark.parametrize("values", _REFUSED_VALUES, ids=_REFUSED_IDS)
@pytest.mark.parametrize("door", ["aggregate", "kernel"])
def test_object_column_of_no_strings_is_refused_like_the_reference_refuses_it(impl, door, values):
    """Refused by the first value that is no string, before anything is computed - by ``aggregate`` and
    by the python call of a numba kernel."""

    def call():
        if door == "kernel":
            return impl.first(GROUP_IDX, values, 4)
        return impl.aggregate(GROUP_IDX, values, func="first")

    assert_refuses_alike(call, lambda: aggregate_ref(GROUP_IDX, values, func="first"))
