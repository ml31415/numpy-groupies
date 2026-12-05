"""The tools of the groups: the ways to lay them out and to carry their values.

``multi_arange`` is a public name of the package - it is exported by
``numpy_groupies`` and documented with an example.  The example is the
specification here: it is run as the test it is.  The numbering of the groups
lives in ``test_labeling.py``.
"""

import numpy as np
import pytest

import numpy_groupies as npg


def test_multi_arange_counts_values_of_every_group():
    """The values of every group, numbered from zero."""
    n = np.array([0, 0, 3, 0, 0, 2, 0, 2, 1])
    np.testing.assert_array_equal(npg.multi_arange(n), [0, 1, 2, 0, 1, 0, 1, 0])


def test_multi_arange_of_empty_array():
    """No group, no value."""
    np.testing.assert_array_equal(npg.multi_arange(np.array([], dtype=int)), [])


def test_multi_arange_refuses_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d array"):
        npg.multi_arange(np.zeros((2, 2), dtype=int))
