"""Object columns: taken as columns of strings only, in every backend and in the reference - an object column
holding anything else is refused with a ``TypeError`` before anything is computed.  (An object column of
strings is a form of the columns of ``test_strings``.)
"""

from decimal import Decimal

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when, is_numba, is_purepy

GROUP_IDX = np.array([0, 0, 1, 3, 1])

# an object column holding something else than strings; the refusal names the first value of it
_REFUSED_COLUMNS = {
    "numbers": [3, 1, 2, 5, 4],
    # the first of two values of other types, not in the first row
    "mixed": ["pear", 3, None, "date", "fig"],
    "None": ["pear", "apple", None, "date", "fig"],
    # the missing value of a pandas column of strings
    "nan": ["pear", np.nan, "fig", "date", "fig"],
    "Decimal": [Decimal("1.5"), "apple", "fig", "date", "fig"],
    "bytes": ["pear", b"apple", "fig", "date", "fig"],
}
_REFUSED_VALUES = [
    *[np.array(values, dtype=object) for values in _REFUSED_COLUMNS.values()],
    # a sequence numpy reads as objects
    ["pear", "apple", None, "date", "fig"],
]
_REFUSED_IDS = [*_REFUSED_COLUMNS, "list with None"]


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
