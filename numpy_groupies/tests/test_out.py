"""The ``out=`` argument of the numba backend: the answer written into an array
of the caller, by ``aggregate`` and by ``uaggregate``.
"""

import numpy as np
import pytest

from numpy_groupies import uaggregate
from numpy_groupies.npg_numba import aggregate

_ENTRIES = {"aggregate": aggregate, "uaggregate": uaggregate}


def _compose_input(rng, kind):
    """Labels and values of ``kind``: real or complex values of six groups, or
    real values with labels of two dimensions."""
    if kind == "labels of two dimensions":
        return rng.integers(0, 3, (2, 40)), rng.random(40)
    group_idx = rng.integers(0, 6, 300)
    a = rng.random(300)
    return group_idx, a + 1j * rng.random(300) if kind == "complex" else a


@pytest.mark.parametrize(
    ("entry", "func", "kind", "out_dtype"),
    [
        ("aggregate", "sum", "real", np.float64),
        ("aggregate", "sum", "complex", np.complex128),
        # var measures a real squared magnitude, so a real out= takes it
        ("aggregate", "var", "complex", np.float64),
        ("uaggregate", "sum", "real", np.float64),
        ("uaggregate", "sum", "complex", np.complex128),
        # multidimensional labels fall back to fancy indexing assignment
        ("uaggregate", "sum", "labels of two dimensions", np.float64),
    ],
)
def test_answer_is_written_into_out(rng, entry, func, kind, out_dtype):
    call = _ENTRIES[entry]
    group_idx, a = _compose_input(rng, kind)
    desired = call(group_idx, a, func=func)
    out = np.empty(desired.shape, dtype=out_dtype)
    actual = call(group_idx, a, func=func, out=out)
    assert actual is out
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    ("entry", "func", "kind", "out", "error", "words"),
    [
        ("aggregate", "sum", "real", np.empty(5), TypeError, "out must have shape"),
        ("aggregate", "sum", "real", np.empty(6, dtype=np.float32), TypeError, "out must have shape"),
        # a real out= would throw the imaginary part away
        ("aggregate", "sum", "complex", np.empty(6), TypeError, "dtype complex128"),
        # custom callables do not support out
        ("aggregate", lambda x: np.sum(x), "real", np.empty(6), NotImplementedError, "out="),
        # the shape of ret[group_idx] is enforced
        ("uaggregate", "sum", "real", np.empty(299), ValueError, "expected shape"),
        ("uaggregate", "sum", "real", np.empty(300, dtype=np.int64), TypeError, "result dtype"),
        ("uaggregate", "sum", "complex", np.empty(300), TypeError, "does not match the result dtype"),
    ],
)
def test_out_of_other_shape_or_dtype_is_refused(rng, entry, func, kind, out, error, words):
    group_idx, a = _compose_input(rng, kind)
    with pytest.raises(error, match=words):
        _ENTRIES[entry](group_idx, a, func=func, out=out)


# the collecting function - the one function whose result is a sequence per
# group; its semantics are tested against every backend in test_funcs.py, what
# is left here is what only this backend offers


def test_collecting_out():
    # the result is an object array, so it can be gathered into
    group_idx = np.array([0, 1, 1])
    a = np.arange(3.0)
    out = np.empty(2, dtype=object)
    ret = aggregate(group_idx, a, func="array", out=out)
    assert ret is out
    np.testing.assert_array_equal(out[1], [1.0, 2.0])
    with pytest.raises(TypeError, match="out must have shape"):
        aggregate(group_idx, a, func="array", out=np.empty(3, dtype=object))
