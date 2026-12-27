"""Every function of the package against the group loop, over the sets of values of
``block`` and two sizes (the sequential and the parallel path of numba)."""

import pytest

from numpy_groupies.npg_numba import mt
from numpy_groupies.tests.helpers import (
    SWEEP_SIZES,
    assert_matches_the_group_loop,
    func_list,
)
from numpy_groupies.tests.mt.helpers import is_planned_parallel
from numpy_groupies.tests.test_complex import complex_funcs

# the functions that add up values: in float64 (complex128), rounded once into the narrower dtype of the values.
# (The running sums and the products are computed in that dtype, one rounding per value, as in numpy: pure
# python, which computes in python floats, and the chunks of the parallel products round otherwise.)
_ADDING_FUNCS = tuple(
    prefix + name for prefix in ("", "nan") for name in ("sum", "mean", "sumofsquares", "var", "std", "trapezoid")
)

# the values of the block and the functions asked of them: the complex values
# only of the functions defined for them, the narrower floats of those that add
# them up
_SWEEPS = (
    ("a", func_list),
    ("a_nans", func_list),
    ("a_complex", complex_funcs),
    ("a_ints", func_list),
    ("a_ints8", func_list),
    ("a_uints", func_list),
    ("a_floats32", _ADDING_FUNCS),
    ("a_floats16", _ADDING_FUNCS),
    ("a_complex64", _ADDING_FUNCS),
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
