"""The data of the tests of the parallel paths, built once per module, and the
thread count every test gives back.
"""

import numba as nb
import numpy as np
import pytest

from numpy_groupies.tests.helpers import write_protect
from numpy_groupies.tests.mt.helpers import N_GROUPS, N_VALUES


@pytest.fixture(scope="module")
def data(rng_mod):
    group_idx = rng_mod.integers(0, N_GROUPS, N_VALUES)
    values = rng_mod.random(N_VALUES)
    write_protect(group_idx, values)
    return group_idx, values


def _group_data(
    rng, n_values: int = N_VALUES, n_groups: int = N_GROUPS, nans: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    group_idx = rng.integers(0, n_groups, n_values)
    values = rng.integers(-1000, 1000, n_values).astype(np.float64)
    if nans:
        values[::10] = np.nan
    write_protect(group_idx, values)
    return group_idx, values


@pytest.fixture(scope="module")
def group_data(rng_mod) -> tuple[np.ndarray, np.ndarray]:
    """A shape the cost model of the group path sends to the parallel path.

    The values carry nan values, which the nan variants filter out and the
    plain ones answer with a poisoned cell.
    """
    return _group_data(rng_mod)


@pytest.fixture(scope="module")
def group_clean(rng_mod) -> tuple[np.ndarray, np.ndarray]:
    """The same, without the nan values - for the comparisons that a nan in
    either of the two results would break."""
    return _group_data(rng_mod, nans=False)


@pytest.fixture(scope="module")
def group_skewed(rng_mod) -> tuple[np.ndarray, np.ndarray]:
    """The same number of values, in groups of wildly different size.

    A zipf distribution over the groups, so a handful of them hold most of the
    values.  The ranges are cut after the number of the *values* and not after
    the number of the groups, and this is the shape that shows whether they
    really are: ranges of an equal number of groups would give one thread all
    the big groups, and the call would be as parallel as its longest range.
    """
    weights = 1.0 / np.arange(1, N_GROUPS + 1)
    weights /= weights.sum()
    group_idx = rng_mod.choice(N_GROUPS, size=N_VALUES, p=weights).astype(np.intp)
    values = rng_mod.integers(-1000, 1000, N_VALUES).astype(np.float64)
    values[::10] = np.nan
    write_protect(group_idx, values)
    return group_idx, values


@pytest.fixture(autouse=True)
def restore_the_thread_count():
    """Every test that steers the number of the threads gives it back.

    The number of the threads is the one of the pool of numba - the caller
    steers it with ``numba.set_num_threads`` and the kernels use what they
    find there.
    """
    before = nb.get_num_threads()
    yield
    nb.set_num_threads(before)
