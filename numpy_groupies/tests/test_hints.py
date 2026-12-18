"""The hints of compiled code (``npg_numba.hints``): the condition passes
through unchanged, and the compiler receives the expected direction."""

import numba as nb
import pytest

from numpy_groupies.npg_numba.hints import expect_rare


@pytest.mark.parametrize("condition", [True, False])
def test_hint_passes_condition_and_reaches_compiler(condition):
    """A hinted test takes the branch of its condition, and the branch carries
    the weights of ``llvm.expect``."""

    @nb.njit
    def branch(condition):
        if expect_rare(condition):
            return 1
        return 2

    actual = branch(condition)
    desired = 1 if condition else 2
    assert actual == desired
    assert '!"branch_weights", !"expected"' in branch.inspect_llvm(branch.signatures[0])
