"""The fast path of ``aggregate`` of the numba backend: the shortcut around the
checks of the slow path, which must answer what the slow path answers.

A call with flat arrays, a plain size and no argument that needs the full
machinery goes straight to the kernel; everything else - a numpy integer as
the size is enough - takes the slow path, which is the yardstick here.
"""

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.dtypes import resolve_output_dtype
from numpy_groupies.npg_numba import aggregate
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when


@pytest.fixture(
    params=[np.float64, np.float32, np.float16, np.int64, np.bool_],
    ids=lambda t: np.dtype(t).name,
)
def adtype(request):
    return request.param


@pytest.fixture(
    params=[
        "sum",
        "prod",
        "len",
        "min",
        "max",
        "first",
        "last",
        "mean",
        "median",
        "std",
        "var",
        "sumofsquares",
        "any",
        "anynan",
        "allnan",
        "trapezoid",
    ]
)
def func(request):
    return request.param


def _make_inputs(func, adtype, rng):
    group_idx = rng.integers(0, 6, 300)
    if adtype is np.bool_:
        a = rng.integers(0, 2, 300).astype(adtype)
    elif np.issubdtype(adtype, np.integer):
        if func in ("mean", "median", "std", "var", "trapezoid"):
            a = rng.random(300).astype(np.float64)
            group_idx = group_idx.astype(np.int32)
            return group_idx, a
        a = rng.integers(0, 4, 300).astype(adtype)
    else:
        a = (rng.random(300) * 2 - 1).astype(adtype)
    return group_idx, a


@deselect_when(
    lambda func, adtype: adtype is np.bool_ and func in ("mean", "median", "std", "var", "trapezoid"),
    reason="the float functions take no bool input",
)
def test_matches_slow_path(rng, func, adtype):
    group_idx, a = _make_inputs(func, adtype, rng)
    # a numpy-integer size bypasses the fast path and runs the full machinery
    desired = aggregate(group_idx, a, func=func, size=np.int64(6))
    for size in (6, None):
        fast = aggregate(group_idx, a, func=func, size=size)
        assert fast.dtype == desired.dtype
        np.testing.assert_array_equal(fast, desired)


@deselect_when(
    lambda func: func in ("len", "prod", "sumofsquares", "trapezoid", "anynan", "allnan"),
    reason="no separate nan variant, or measured elsewhere",
)
def test_nan_variants(rng, func, adtype):
    group_idx = rng.integers(0, 6, 300)
    a = rng.random(300)
    a[group_idx == 2] = np.nan
    nfunc = "nan" + func
    desired = aggregate(group_idx, a, func=nfunc, size=np.int64(6))
    for size in (6, None):
        fast = aggregate(group_idx, a, func=nfunc, size=size)
        assert fast.dtype == desired.dtype
        np.testing.assert_array_equal(fast, desired)


def test_argreductions(rng):
    group_idx = rng.integers(0, 8, 400)
    a = rng.random(400)
    for func in ("argmax", "argmin", "nanargmax", "nanargmin"):
        desired = aggregate(group_idx, a, func=func, size=np.int64(8))
        np.testing.assert_array_equal(aggregate(group_idx, a, func=func), desired)
        np.testing.assert_array_equal(
            aggregate(group_idx, a, func=func, size=10), aggregate(group_idx, a, func=func, size=np.int64(10))
        )


def test_size_detection_matches_explicit(rng):
    group_idx = rng.integers(0, 9, 500)
    a = rng.random(500)
    desired = aggregate(group_idx, a, func="sum", size=int(group_idx.max()) + 1)
    np.testing.assert_array_equal(aggregate(group_idx, a, func="sum"), desired)


@pytest.mark.parametrize("func", ["argmin", "argmax", "nanargmin", "nanargmax"])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("size", [3, np.int64(3)])
def test_integer_argreductions_preserve_comparisons(func, dtype, size):
    base = int(np.iinfo(dtype).max) - 8
    a = np.array([base + 1, base + 2, base + 2, base + 4, base + 3], dtype=dtype)
    group_idx = np.array([0, 0, 0, 1, 1])
    desired = [0, 4, -1] if "min" in func else [1, 3, -1]
    np.testing.assert_array_equal(aggregate(group_idx, a, func=func, size=size), desired)


@pytest.mark.parametrize("func", ["argmin", "argmax", "nanargmin", "nanargmax"])
def test_integer_argreductions_along_axis(rng, func):
    a = np.array([[2**53 + 1, 2**53, 2**53 + 2], [-(2**53), -(2**53) - 1, -(2**53) - 2]])
    desired = [[1, 2, -1], [1, 2, -1]] if "min" in func else [[0, 2, -1], [0, 2, -1]]
    actual = aggregate(np.array([0, 0, 1]), a, func=func, axis=1, size=3)
    np.testing.assert_array_equal(actual, desired)


# the input the fast path of the wrapper refuses to take and hands to the slow
# one, which names it: the shape and the dtype are what a call may be refused
# for without looking at a single value, and the size is what the labels of the
# call have to fit in.  A multidimensional group_idx is not one of them - that
# is the indexed input the wrapper documents, and the deviation of the kernels
# from it.  The values of group_idx the wrapper never looks at, and the two
# lengths it only compares for routing: the tests of the kernels ask those of
# both entry points of the one driver, so this one does not ask twice
@pytest.mark.parametrize(
    "args,kwargs",
    [
        # 1D group_idx and 2D a with mismatched trailing dim
        ((np.array([0, 1, 2]), np.array([[10.0, 20.0, 30.0]])), {"func": "sum"}),
        # non-integer group_idx dtype
        ((np.array([0.5, 1.2]), np.array([10.0, 20.0])), {"func": "sum"}),
        # datetime64 values
        ((np.array([0, 1]), np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[D]")), {"func": "sum"}),
        # object values
        ((np.array([0, 1]), np.array(["a", "b"])), {"func": "sum"}),
        # labels that do not fit the size the caller asked for, python int and
        # numpy int64 alike
        ((np.arange(5), np.arange(5.0)), {"func": "sum", "size": 3}),
        ((np.arange(5), np.arange(5.0)), {"func": "sum", "size": np.int64(3)}),
    ],
)
def test_errors_match_slow_path(args, kwargs):
    """Both paths of the wrapper answer a refused input in the same words.

    The fast path is a shortcut around the checks of the slow one, not around
    their outcome: an input it cannot take it hands on, and the answer that comes
    back is the one the slow path would have written - not one less, and never
    two.
    """
    group_idx, a = args
    func = kwargs.get("func", "sum")
    kwargs = {**kwargs, "func": func}

    assert_refuses_alike(
        lambda: aggregate(group_idx, a, **kwargs),
        lambda: npg_numba.aggregate(group_idx, a, **kwargs),
    )


def test_integer_sum_dtype_guess(rng):
    # the 'sum' overflow guess is length dependent, so check several lengths
    for adtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint32, np.bool_):
        for n in (10, 1000):
            group_idx = rng.integers(0, 4, n)
            a = (rng.random(n) > 0.5).astype(adtype)
            desired_dtype = resolve_output_dtype(None, "sum", a.dtype, n)
            desired = aggregate(group_idx, a, func="sum", size=np.int64(4))
            fast = aggregate(group_idx, a, func="sum", size=4)
            assert fast.dtype == desired.dtype == desired_dtype
            np.testing.assert_array_equal(fast, desired)


def test_slow_path_reachable(rng):
    """Inputs the fast path does not take must keep their behaviour."""
    group_idx = rng.integers(0, 4, 100)
    a = rng.random(100)
    # scalar input
    np.testing.assert_array_equal(
        aggregate(group_idx, 2.0, func="sum"), [2.0 * np.sum(group_idx == i) for i in range(4)]
    )
    # custom fill value forces the finalize machinery
    desired = aggregate(group_idx, a, func="sum", fill_value=-1.0, size=np.int64(5))
    np.testing.assert_array_equal(aggregate(group_idx, a, func="sum", fill_value=-1.0, size=5), desired)
    # 2d group_idx / axis handling
    group_idx_2d = rng.integers(0, 3, (2, 40))
    a2 = rng.random(40)
    desired2 = aggregate(group_idx_2d, a2, func="sum", size=[3, 3])
    np.testing.assert_array_equal(aggregate(group_idx_2d, a2, func="sum", size=None), desired2)
    # axis aggregation
    a3 = rng.random((100, 3))
    desired3 = aggregate(group_idx, a3, func="sum", axis=0, size=np.int64(4))
    np.testing.assert_array_equal(aggregate(group_idx, a3, func="sum", axis=0, size=4), desired3)


def test_float16_follows_float32_plan():
    # numba has no float16: the input is widened to float32, the kernel runs
    # in the float32 plan and an inexact result is rounded back once.  The
    # numpy twin instead rounds after every step in float16, so on values
    # whose partial sums a float16 cannot represent the two legitimately
    # differ - this pins the float32 plan as the numba behaviour.
    group_idx = np.array([0, 0, 0, 0, 1, 1])
    a = np.array([1.1, 2.2, 3.3, 4.4, 5.5, 6.6], dtype=np.float16)

    desired = aggregate(group_idx, a.astype(np.float32), func="cumsum").astype(np.float16)
    np.testing.assert_array_equal(aggregate(group_idx, a, func="cumsum"), desired)
