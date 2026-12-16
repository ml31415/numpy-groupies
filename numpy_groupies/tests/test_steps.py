"""The run edges of ``group_idx``, reported by every backend.

``step_count`` and ``step_indices`` are the public face of the group
boundaries - the numpy and the numba backend answer them the same way.
"""

import numpy as np
import pytest

import numpy_groupies as npg


def test_step_indices_length(impl, rng):
    """``step_count`` and ``step_indices`` length agree with a numpy reference."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 4, 2, 2], dtype=int)
    for _ in range(20):
        rng.shuffle(group_idx)
        desired_step_cnt = np.count_nonzero(np.diff(group_idx))
        assert impl.step_count(group_idx) == desired_step_cnt + 1
        assert len(impl.step_indices(group_idx)) == desired_step_cnt + 2


def test_step_indices_fields(impl):
    """``step_indices`` returns the run edges of ``group_idx``."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 5, 2, 2], dtype=int)
    steps = impl.step_indices(group_idx)
    np.testing.assert_array_equal(steps, np.array([0, 3, 5, 7, 8, 9, 11]))


# ``multi_arange`` is a public name of the package, documented with an example
# - the example is the specification here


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
