"""Object columns: taken as columns of strings only, in every backend and in the reference - an object column
holding anything else is refused with a ``TypeError`` before anything is computed.  (An object column of
strings is a form of the columns of ``test_strings``.)
"""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when, is_numba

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
# a sequence numpy reads as objects: of a missing string, of numbers numpy has no dtype for (pure python
# refuses them as well); the first value that is no string named, a number of a dtype too
_REFUSED_LISTS = {
    "list with None": ["pear", "apple", None, "date", "fig"],
    "list with Decimal": [Decimal("1.5"), 1, 2, 3, 4],
    "list with Fraction": [Fraction(1, 3), 1, 2, 3, 4],
    "list with Decimal after a float": [1.5, Decimal("1.5"), 2, 3, 4],
}
_REFUSED_VALUES = [
    *[np.array(values, dtype=object) for values in _REFUSED_COLUMNS.values()],
    *_REFUSED_LISTS.values(),
]
_REFUSED_IDS = [*_REFUSED_COLUMNS, *_REFUSED_LISTS]


def _first_value(x):
    return x[0]


@deselect_when(
    lambda impl, door, values: (
        (door == "kernel" and not is_numba(impl)) or (door == "callable" and not isinstance(values, list))
    ),
    reason="the kernels are numba's; an object array is refused by its dtype whatever the function",
)
@pytest.mark.parametrize("values", _REFUSED_VALUES, ids=_REFUSED_IDS)
@pytest.mark.parametrize("door", ["aggregate", "callable", "kernel"])
def test_object_column_of_no_strings_is_refused_like_the_reference_refuses_it(impl, door, values):
    """Refused by the first value that is no string, before anything is computed - by ``aggregate``, for a
    callable of the caller as well, and by the python call of a numba kernel."""
    func = _first_value if door == "callable" else "first"

    def call():
        if door == "kernel":
            return impl.first(GROUP_IDX, values, 4)
        return impl.aggregate(GROUP_IDX, values, func=func)

    assert_refuses_alike(call, lambda: aggregate_ref(GROUP_IDX, values, func=func))
