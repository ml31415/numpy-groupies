"""The run edges of ``group_idx``, reported by every backend.

``step_count`` and ``step_indices`` are the public face of the group
boundaries - the numpy and the numba backend answer them the same way.
"""

import sys

import numba as nb
import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import npg_numba
from numpy_groupies.tests.helpers import deselect_when, is_numba


def test_step_indices_length(impl, rng):
    """``step_count`` and ``step_indices`` length agree with a numpy reference."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 4, 2, 2], dtype=int)
    for _ in range(20):
        rng.shuffle(group_idx)
        desired_step_cnt = np.count_nonzero(np.diff(group_idx))
        assert impl.step_count(group_idx) == desired_step_cnt + 1
        assert len(impl.step_indices(group_idx)) == desired_step_cnt + 2


@nb.njit
def _count_and_find_steps_compiled(group_idx):
    return npg_numba.step_count(group_idx), npg_numba.step_indices(group_idx)


def _count_and_find_steps(impl, group_idx):
    return impl.step_count(group_idx), impl.step_indices(group_idx)


def _count_and_find_steps_jitted(impl, group_idx):
    return _count_and_find_steps_compiled(group_idx)


@pytest.mark.parametrize(
    ("caller", "dtype"),
    [
        (_count_and_find_steps, "=i8"),
        # labels of a non-native byte order are read in the native one, as aggregate() reads them
        (_count_and_find_steps, ">i8" if sys.byteorder == "little" else "<i8"),
        (_count_and_find_steps_jitted, "=i8"),
    ],
    ids=["python", "python, non-native byte order", "jitted"],
)
@deselect_when(
    lambda impl, caller: caller is _count_and_find_steps_jitted and not is_numba(impl),
    reason="only the numba backend compiles the runs",
)
def test_step_indices_fields(impl, caller, dtype):
    """``step_count`` and ``step_indices`` return the number and the edges of the runs of ``group_idx``."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 5, 2, 2], dtype=dtype)
    count, steps = caller(impl, group_idx)
    assert count == 6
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
