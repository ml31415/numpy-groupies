"""The run edges of ``group_idx``, reported by the numpy and the numba backend.

``step_count`` and ``step_indices`` are the public face of the group
boundaries - the numpy and the numba backend answer them the same way.
"""

import re

import numba as nb
import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import npg_numba
from numpy_groupies.tests.helpers import deselect_when, is_numba, not_purepy
from numpy_groupies.validation import STEPS_NOT_1D

pytestmark = not_purepy("pure python has no step_count and no step_indices")


def test_step_indices_length(impl, rng):
    """``step_count`` and ``step_indices`` length agree with a numpy reference."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 4, 2, 2], dtype=int)
    for _ in range(20):
        rng.shuffle(group_idx)
        desired_step_cnt = np.count_nonzero(np.diff(group_idx))
        assert impl.step_count(group_idx) == desired_step_cnt + 1
        assert len(impl.step_indices(group_idx)) == desired_step_cnt + 2


@nb.njit
def _count_and_find_steps(group_idx):
    return npg_numba.step_count(group_idx), npg_numba.step_indices(group_idx)


@pytest.mark.parametrize(
    ("is_jitted", "byteorder"),
    # labels of another byte order are read as the native ones, as aggregate() reads them
    [(False, "="), (False, ">"), (True, "=")],
    ids=["python", "python, big-endian", "jitted"],
)
@deselect_when(
    lambda impl, is_jitted: is_jitted and not is_numba(impl), reason="only the numba backend compiles the runs"
)
def test_step_indices_fields(impl, is_jitted, byteorder):
    """``step_count`` and ``step_indices`` return the number and the edges of the runs of ``group_idx``."""
    group_idx = np.array([1, 1, 1, 2, 2, 3, 3, 4, 5, 2, 2], dtype=f"{byteorder}i8")
    if is_jitted:
        count, steps = _count_and_find_steps(group_idx)
    else:
        count, steps = impl.step_count(group_idx), impl.step_indices(group_idx)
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
    with pytest.raises(ValueError, match=re.escape(STEPS_NOT_1D)):
        npg.multi_arange(np.zeros((2, 2), dtype=int))
