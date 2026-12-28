"""Every function of the package against the group loop, over the sets of values of
``block`` and two sizes (the sequential and the parallel path of numba)."""

import pytest

from numpy_groupies.functions import ADDING_FUNCTIONS
from numpy_groupies.npg_numba import mt
from numpy_groupies.tests.helpers import (
    SWEEP_SIZES,
    assert_matches_the_group_loop,
    func_list,
)
from numpy_groupies.tests.mt.helpers import is_planned_parallel
from numpy_groupies.tests.test_complex import complex_funcs

# the values of the block and the functions asked of them: the complex values
# only of the functions defined for them, the narrower floats of those that add
# them up, in float64 (complex128) and rounded once.  (The running sums and the
# products are computed in the dtype of the values, one rounding per value, as
# in numpy: pure python, which computes in python floats, and the chunks of the
# parallel products round otherwise.)
_SWEEPS = (
    ("a", func_list),
    ("a_nans", func_list),
    ("a_complex", complex_funcs),
    ("a_ints", func_list),
    ("a_ints8", func_list),
    ("a_uints", func_list),
    ("a_floats32", sorted(ADDING_FUNCTIONS)),
    ("a_floats16", sorted(ADDING_FUNCTIONS)),
    ("a_complex64", sorted(ADDING_FUNCTIONS & set(complex_funcs))),
)

_CASES = [pytest.param(values, func, id=f"{values}-{func}") for values, funcs in _SWEEPS for func in funcs]


@pytest.mark.filterwarnings("ignore:numpy.ufunc size changed")
@pytest.mark.filterwarnings("ignore:overflow encountered")
@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize(("values", "func"), _CASES)
def test_matches_group_loop(impl, func, scaled_block, n_values, values):
    """Every function over the values of the block against the group loop.

    ``atol``: answers that are zero (a variance without spread, an underflowing product) keep a
    rounding residue of the size of the sum of the group.
    """
    assert_matches_the_group_loop(
        impl,
        scaled_block.group_idx,
        getattr(scaled_block, values),
        func,
        scaled_block.size,
        atol=n_values * 1e-15,
    )


def test_big_data_reaches_parallel_path(block):
    """The big data of the sweep takes the parallel path of the cheapest and the
    dearest operation of both paths, at the fewest threads each path takes."""

    n_values = SWEEP_SIZES["large"]
    groups = block.size
    # the chunked path: the smallest and the largest state
    for state_size in (1, 5):
        assert is_planned_parallel(groups, 2, n_values, state_size)
    # the path over the groups: the cheapest and the dearest order statistic
    for ns_per_value in (13.0, 68.0):
        assert mt.should_use_group_mt(groups, 4, n_values, ns_per_value)
