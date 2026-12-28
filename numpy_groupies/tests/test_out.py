"""The ``out=`` argument of the numba backend: the answer written into an array
of the caller, by ``aggregate`` and by ``uaggregate``.
"""

import re

import numpy as np
import pytest

from numpy_groupies import uaggregate
from numpy_groupies.npg_numba import aggregate
from numpy_groupies.tests.helpers import TWO_DIMENSIONS
from numpy_groupies.validation import OUT_ONLY_NAMED, OUT_SHAPE_OR_DTYPE, UNPACK_OUT_DTYPE, UNPACK_OUT_SHAPE, VALUES_MASKED

_ENTRIES = {"aggregate": aggregate, "uaggregate": uaggregate}
# the kinds of input: real or complex values, real values with labels of two dimensions
_REAL, _COMPLEX = "real", "complex"


def _compose_input(rng, kind):
    """Labels and values of ``kind``: real or complex values of six groups, or
    real values with labels of two dimensions."""
    if kind == TWO_DIMENSIONS:
        return rng.integers(0, 3, (2, 40)), rng.random(40)
    group_idx = rng.integers(0, 6, 300)
    a = rng.random(300)
    return group_idx, a + 1j * rng.random(300) if kind == _COMPLEX else a


@pytest.mark.parametrize(
    ("entry", "func", "kind", "out_dtype"),
    [
        ("aggregate", "sum", _REAL, np.float64),
        ("aggregate", "sum", _COMPLEX, np.complex128),
        # var measures a real squared magnitude, so a real out= takes it
        ("aggregate", "var", _COMPLEX, np.float64),
        ("uaggregate", "sum", _REAL, np.float64),
        ("uaggregate", "sum", _COMPLEX, np.complex128),
        # multidimensional labels fall back to fancy indexing assignment
        ("uaggregate", "sum", TWO_DIMENSIONS, np.float64),
        # a function of a value per item writes its result as aggregate does
        ("uaggregate", "cumsum", _REAL, np.float64),
    ],
)
def test_result_is_written_into_out(rng, entry, func, kind, out_dtype):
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
        (
            "aggregate",
            "sum",
            _REAL,
            np.empty(5),
            TypeError,
            OUT_SHAPE_OR_DTYPE.format(shape=(6,), dtype="float64", out_shape=(5,), out_dtype="float64"),
        ),
        (
            "aggregate",
            "sum",
            _REAL,
            np.empty(6, dtype=np.float32),
            TypeError,
            OUT_SHAPE_OR_DTYPE.format(shape=(6,), dtype="float64", out_shape=(6,), out_dtype="float32"),
        ),
        # a real out= would throw the imaginary part away
        (
            "aggregate",
            "sum",
            _COMPLEX,
            np.empty(6),
            TypeError,
            OUT_SHAPE_OR_DTYPE.format(shape=(6,), dtype="complex128", out_shape=(6,), out_dtype="float64"),
        ),
        # what lies below a mask would be written
        ("aggregate", "sum", _REAL, np.ma.empty(6), NotImplementedError, VALUES_MASKED),
        ("uaggregate", "sum", _REAL, np.ma.empty(300), NotImplementedError, VALUES_MASKED),
        # custom callables do not support out
        ("aggregate", lambda x: np.sum(x), _REAL, np.empty(6), NotImplementedError, OUT_ONLY_NAMED),
        # the shape of ret[group_idx] is enforced
        ("uaggregate", "sum", _REAL, np.empty(299), ValueError, UNPACK_OUT_SHAPE.format(out_shape=(299,), shape=(300,))),
        (
            "uaggregate",
            "sum",
            _REAL,
            np.empty(300, dtype=np.int64),
            TypeError,
            UNPACK_OUT_DTYPE.format(out_dtype="int64", dtype="float64"),
        ),
        (
            "uaggregate",
            "sum",
            _COMPLEX,
            np.empty(300),
            TypeError,
            UNPACK_OUT_DTYPE.format(out_dtype="float64", dtype="complex128"),
        ),
        # a function of a value per item takes the out= of aggregate, as it answers the result of aggregate
        (
            "uaggregate",
            "cumsum",
            _REAL,
            np.empty(299),
            TypeError,
            OUT_SHAPE_OR_DTYPE.format(shape=(300,), dtype="float64", out_shape=(299,), out_dtype="float64"),
        ),
    ],
)
def test_out_of_other_shape_or_dtype_is_refused(rng, entry, func, kind, out, error, words):
    group_idx, a = _compose_input(rng, kind)
    with pytest.raises(error, match=re.escape(words)):
        _ENTRIES[entry](group_idx, a, func=func, out=out)


# the collecting function - the one function whose result is a sequence per
# group; its semantics are tested against every backend in test_collect.py, what
# is left here is what only this backend offers


def test_collecting_out():
    # the result is an object array, so it can be gathered into
    group_idx = np.array([0, 1, 1])
    a = np.arange(3.0)
    out = np.empty(2, dtype=object)
    ret = aggregate(group_idx, a, func="array", out=out)
    assert ret is out
    np.testing.assert_array_equal(out[1], [1.0, 2.0])
    with pytest.raises(
        TypeError,
        match=re.escape(OUT_SHAPE_OR_DTYPE.format(shape=(2,), dtype="object", out_shape=(3,), out_dtype="object")),
    ):
        aggregate(group_idx, a, func="array", out=np.empty(3, dtype=object))
