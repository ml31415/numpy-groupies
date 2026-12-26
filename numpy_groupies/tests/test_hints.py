"""The hints of compiled code (``npg_numba.hints``): the branch hint passes its
condition through unchanged and the compiler receives the expected direction,
also in the loops of the package that use it; the alignment hint reaches the
machine code."""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies.npg_numba.grouped import place
from numpy_groupies.npg_numba.hints import CODE_ALIGNMENT, align_function_and_loops, likely, unlikely
from numpy_groupies.npg_numba.ops.reductions import KERNELS


def _compile_branch(hint):
    """A function of one hinted test, and the weights ``llvm.expect`` left on its branch."""

    @nb.njit
    def branch(condition):
        if hint(condition):
            return 1
        return 2

    branch(True)
    return branch, _read_weights(branch.inspect_llvm(branch.signatures[0]))


def _read_weights(ir):
    """The weights ``llvm.expect`` left on a branch of the IR ``ir``, None where there are none."""
    weights = re.search(r'!"branch_weights", !"expected", i32 (\d+), i32 (\d+)', ir)
    return weights and (int(weights[1]), int(weights[2]))


@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.parametrize("hint", [likely, unlikely], ids=["likely", "unlikely"])
def test_hint_passes_condition_and_reaches_compiler(hint, condition):
    """A hinted test takes the branch of its condition, and the branch carries
    the weights of ``llvm.expect``."""
    branch, weights = _compile_branch(hint)
    actual = branch(condition)
    desired = 1 if condition else 2
    assert actual == desired
    assert weights is not None


def test_likely_and_unlikely_weigh_branch_in_opposite_directions():
    """The same test weighs its two sides one way round as likely, the other
    way round as unlikely."""
    actual = _compile_branch(likely)[1]
    desired = _compile_branch(unlikely)[1][::-1]
    assert actual == desired
    assert actual[0] != actual[1]


@nb.njit
def _aligned_total(group_idx, a, out):
    align_function_and_loops()
    for i in range(group_idx.shape[0]):
        out[group_idx[i]] += a[i]


@nb.njit
def _caller_of_aligned_total(group_idx, a, out):
    _aligned_total(group_idx, a, out)
    return out[0]


def _read_linking_module(dispatcher):
    """The module numba links into callers, of the first compiled signature -
    also for a dispatcher loaded from the cache, whose own code numba does not
    let inspect."""
    return dispatcher.overloads[dispatcher.signatures[0]].library._get_module_for_linking()


def _emit_asm(dispatcher):
    """The machine code of the first compiled signature (see ``_read_linking_module``)."""
    library = dispatcher.overloads[dispatcher.signatures[0]].library
    return str(library._codegen._tm.emit_assembly(_read_linking_module(dispatcher).clone()))


_GROUP_IDX = np.array([0, 1, 0])
_FLOAT = np.dtype(np.float64)
# a function that asks for the alignment, its caller, and the driver of the sum with its arguments: labels, values,
# two groups, the dtypes of the result and of the accumulator, the fill, no skip of negative labels
_ALIGNED_CALLS = [
    pytest.param(_aligned_total, (_GROUP_IDX, np.ones(3), np.zeros(2)), 2, id="function"),
    pytest.param(_caller_of_aligned_total, (_GROUP_IDX, np.ones(3), np.zeros(2)), 1, id="caller"),
    pytest.param(
        KERNELS["sum"].plain.driver, (_GROUP_IDX, np.ones(3), 2, _FLOAT, _FLOAT, 0.0, False), 2, id="kernel of build_kernel"
    ),
]


@pytest.mark.parametrize(("compiled", "args", "n_aligned"), _ALIGNED_CALLS)
def test_alignment_reaches_function_and_loops(compiled, args, n_aligned):
    """The function that asks for the alignment starts on a boundary of
    ``CODE_ALIGNMENT`` bytes and so does its loop; in a caller the loop does,
    whether the function is linked in or inlined (then its start is gone).
    The kernel of ``build_kernel`` asks for it, in the driver that calls it."""
    compiled(*args)
    directive = f"\t.p2align\t{CODE_ALIGNMENT.bit_length() - 1}\n"
    assert _emit_asm(compiled).count(directive) >= n_aligned


@pytest.mark.mt
def test_hint_reaches_count_loop_of_place_values_mt():
    """The refused labels of the count loop of ``place_values_mt`` are its only
    hinted tests: its code carries the weights of ``unlikely``."""
    place.place_values_mt(_GROUP_IDX, np.ones(3), 2, 2, False)
    actual = _read_weights(str(_read_linking_module(place.place_values_mt)))
    desired = _compile_branch(unlikely)[1]
    assert actual == desired
