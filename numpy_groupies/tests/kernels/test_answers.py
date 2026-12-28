"""What the kernels answer, called from python and from jitted code, held against
the python-level call and the reference.
"""

import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import EXACT_MEAN_GROUPS, assert_same_result, deselect_when
from numpy_groupies.tests.kernels.helpers import (
    ALL_KERNELS,
    BOOL_A,
    FLOAT_A,
    FROM_JITTED,
    FROM_PYTHON,
    GROUP_IDX,
    INT_A,
    kernel_result,
    layer2_result,
    python_kernel_result,
)


@pytest.mark.parametrize("name", ["sum", "nansum"])
@pytest.mark.parametrize("large", [10**18, 2**63, 2**64 - 2])
def test_uint64_sum_kernel_keeps_integer_precision(name, large):
    kernel = getattr(npg_numba, name)

    @njit_stable
    def compiled(groups, a, size, fill):
        return kernel(groups, a, size, fill)

    groups = np.array([0, 0])
    a = np.array([large, 1], dtype=np.uint64)
    for call in (kernel, compiled):
        actual = call(groups, a, 3, 7)
        assert actual.dtype == np.uint64
        assert [int(value) for value in actual] == [large + 1, 7, 7]


# (kernel name, kwargs) - the kernels run inside a jitted caller and as a
# plain python call, and both are compared against the python-level
# aggregate() of the same name
_FLOAT_OPS = [
    ("sum", {}),
    ("nansum", {}),
    ("prod", {}),
    ("nanprod", {}),
    ("mean", {}),
    ("nanmean", {}),
    ("var", {"ddof": 1}),
    ("nanvar", {"ddof": 1}),
    ("std", {}),
    ("nanstd", {}),
    ("min", {}),
    ("nanmin", {}),
    ("max", {}),
    ("nanmax", {}),
    ("first", {}),
    ("nanfirst", {}),
    ("last", {}),
    ("nanlast", {}),
    ("median", {}),
    ("nanmedian", {}),
    ("quantile", {}),
    ("nanquantile", {}),
    ("percentile", {}),
    ("nanpercentile", {}),
    ("quantile", {"q": 0.9}),
    ("nanquantile", {"q": 0.9}),
    ("percentile", {"q": 90.0}),
    ("nanpercentile", {"q": 90.0}),
    ("trapezoid", {"dx": 1.0}),
    ("nantrapezoid", {"dx": 1.0}),
    ("sumofsquares", {}),
    ("nansumofsquares", {}),
    ("nunique", {}),
    ("nannunique", {}),
    ("mode", {}),
    ("argmin", {}),
    ("nanargmin", {}),
    ("argmax", {}),
    ("nanargmax", {}),
    ("cumsum", {}),
    ("nancumsum", {}),
    ("cummax", {}),
    ("nancummax", {}),
    ("sort", {}),
    ("sort", {"reverse": True}),
    ("topk", {}),
    ("topk", {"k": 3}),
    ("topk", {"k": 3, "largest": False}),
]


_INT_OPS = [
    ("sum", {}),
    ("prod", {}),
    ("len", {}),
    ("nanlen", {}),
    ("nunique", {}),
    ("nannunique", {}),
    ("mode", {}),
    ("min", {}),
    ("max", {}),
    ("first", {}),
    ("last", {}),
    ("median", {}),
    ("quantile", {}),
    ("argmin", {}),
    ("argmax", {}),
    ("cumsum", {}),
    ("cumprod", {}),
    ("cummax", {}),
    ("cummin", {}),
    ("sort", {}),
    ("sort", {"reverse": True}),
    ("topk", {}),
    ("topk", {"k": 3}),
    ("topk", {"k": 3, "largest": False}),
]


_BOOL_OPS = [
    ("all", {}),
    ("nanall", {}),
    ("any", {}),
    ("nanany", {}),
    ("mode", {}),
    ("sort", {}),
    ("sort", {"reverse": True}),
    ("topk", {}),
    ("topk", {"k": 3}),
    ("topk", {"k": 3, "largest": False}),
]


@pytest.mark.parametrize("name,kwargs", _FLOAT_OPS)
def test_float_ops_match_layer2(name, kwargs):
    desired = layer2_result(name, FLOAT_A, **kwargs)
    np.testing.assert_allclose(kernel_result(name, FLOAT_A, **kwargs), desired, equal_nan=True)
    np.testing.assert_allclose(python_kernel_result(name, FLOAT_A, **kwargs), desired, equal_nan=True)
    # labels and values of another byte order answer as the native ones
    big_endian = python_kernel_result(name, FLOAT_A.astype(">f8"), group_idx=GROUP_IDX.astype(">i8"), **kwargs)
    np.testing.assert_allclose(big_endian, desired, equal_nan=True)


@pytest.mark.parametrize("name", ["percentile", "nanpercentile"])
def test_percentile_is_quantile_in_percent(name):
    """The percentile kernel is the quantile kernel in percent."""
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 5.0, 7.0])

    percentile = getattr(npg_numba, name)(group_idx, a, 50.0, "linear", 2, None)
    quantile = getattr(npg_numba, name.replace("percentile", "quantile"))(group_idx, a, 0.5, "linear", 2, None)
    np.testing.assert_array_equal(percentile, quantile)


@pytest.mark.parametrize("name,kwargs", _INT_OPS)
def test_int_ops_match_layer2(name, kwargs):
    desired = layer2_result(name, INT_A, **kwargs)
    np.testing.assert_allclose(kernel_result(name, INT_A, **kwargs), desired)
    np.testing.assert_allclose(python_kernel_result(name, INT_A, **kwargs), desired)


@pytest.mark.parametrize("name,kwargs", _BOOL_OPS)
def test_bool_ops_match_layer2(name, kwargs):
    desired = layer2_result(name, BOOL_A, **kwargs)
    np.testing.assert_array_equal(kernel_result(name, BOOL_A, **kwargs), desired)
    np.testing.assert_array_equal(python_kernel_result(name, BOOL_A, **kwargs), desired)


def test_collecting_kernel_matches_layer2():
    """The collecting kernel hands out the sequences of the groups ``aggregate()`` collects."""
    desired = npg_numba.aggregate(GROUP_IDX, FLOAT_A, func="array")
    # the jitted and the python call of the kernel hand out the same sequences
    for actual in (kernel_result("array", FLOAT_A), python_kernel_result("array", FLOAT_A)):
        assert len(actual) == len(desired)
        for actual_group, desired_group in zip(actual, desired):
            np.testing.assert_array_equal(actual_group, desired_group)
            assert actual_group.dtype == desired_group.dtype
        # the group without values holds an empty sequence
        assert len(actual[2]) == 0


def test_njit_composition():
    """Kernels compose within jitted code."""

    @njit_stable
    def zscore(group_idx, a):
        m = npg_numba.mean(group_idx, a)
        s = npg_numba.std(group_idx, a)
        return (a - m[group_idx]) / s[group_idx]

    actual = zscore(np.array([0, 0, 1, 1]), np.array([1.0, 3.0, 10.0, 14.0]))
    np.testing.assert_allclose(actual, [-1.0, 1.0, -1.0, 1.0])


# (kernel name, kwargs, group_idx, a) the kernel answers from jitted code
# like the reference: the moments; the median, the quantile and the distinct
# values order complex values lexicographically, as numpy does, and a nan in
# either part of a complex value poisons the plain quantile of its group
_FROM_NJIT_CASES = [
    ("skew", {}, [0, 0, 0, 0, 1, 1, 1, 1], [1.0, 2.0, 3.0, 10.0, 1.0, 2.0, 3.0, 4.0]),
    ("kurt", {}, [0, 0, 0, 0, 1, 1, 1, 1], [1.0, 2.0, 3.0, 10.0, 1.0, 2.0, 3.0, 4.0]),
    # float32 values whose running means are halves float32 does not hold: the moments are computed in float64
    ("kurt", {}, [0, 0, 0, 0], (2.0**23 + np.array([0.0, 1.0, 2.0, 9.0])).astype(np.float32)),
    # the sums of narrower floats are added up in float64 and rounded once
    ("nansum", {}, [0] * 1000, np.full(1000, 0.1, np.float32)),
    ("mean", {}, [0] * 1000, np.full(1000, 0.1 + 0.7j, np.complex64)),
    # integers float64 does not tell apart, and flags: the moments of their exact deviations from the mean
    ("skew", {}, [0, 0, 0, 0, 1, 1, 1], 2**62 + np.array([0, 1, 3, 7, 0, 5, 9])),
    ("nankurt", {}, [0, 0, 0, 0, 1, 1, 1, 1], np.array([0, 1, 2**64 - 1, 2**63, 5, 5, 6, 2**64 - 2], dtype=np.uint64)),
    ("kurt", {}, [0, 0, 0, 0, 1, 1, 1, 1], [True, False, False, False, True, True, False, True]),
    ("median", {}, [0, 0, 1], [1 + 2j, 3 + 4j, 5 + 6j]),
    ("quantile", {"q": 0.5}, [0, 0, 1], [1 + 2j, 3 + 4j, 5 + 6j]),
    ("quantile", {"q": 0.5}, [0, 0, 1], [1 + 2j, complex(np.nan, 4.0), 5 + 6j]),
    ("nunique", {}, [0, 0, 0, 1], [1 + 2j, 1 + 2j, 3 + 4j, complex(np.nan, 1.0)]),
    ("nannunique", {}, [0, 0, 0, 1], [1.0, 1.0, 3.0, np.nan]),
]


@pytest.mark.parametrize("name,kwargs,group_idx,a", _FROM_NJIT_CASES)
def test_kernel_from_njit_matches_reference(name, kwargs, group_idx, a):
    group_idx, a = np.array(group_idx), np.array(a)
    actual = kernel_result(name, a, group_idx=group_idx, size=2, **kwargs)
    desired = aggregate_ref(group_idx, a, func=name, size=2, **kwargs)
    np.testing.assert_allclose(actual, desired)


# the kernels asked for the empty labels from jitted code as well: one of every
# kind of answer (a value, a position, one per row, a sequence, a row of values)
_EMPTY_FROM_NJIT = frozenset({"sum", "median", "argmax", "cumsum", "array", "topk"})


@deselect_when(
    lambda kernel_name, style: style == FROM_JITTED and kernel_name not in _EMPTY_FROM_NJIT,
    reason="the jitted way is asked of one kernel of every kind of answer",
)
@pytest.mark.parametrize("style", [FROM_PYTHON, FROM_JITTED])
@pytest.mark.parametrize("size", [-1, 3], ids=["no size", "size 3"])
@pytest.mark.parametrize("kernel_name", ALL_KERNELS)
def test_every_kernel_matches_reference_on_empty_labels(kernel_name, size, style):
    """Empty labels answer: the fill of every group of a size, no group without one, an empty array of
    a kernel that answers per row."""
    group_idx, a = GROUP_IDX[:0], FLOAT_A[:0]
    if style == FROM_PYTHON:
        actual = getattr(npg_numba, kernel_name)(group_idx, a, size=size)
    else:
        actual = kernel_result(kernel_name, a, group_idx=group_idx, size=size)
    desired = aggregate_ref(group_idx, a, func=kernel_name, size=None if size < 0 else size)
    assert_same_result(actual, desired, kernel_name)


def test_sort_orders_complex_from_njit_like_numpy():
    # the kernel jitted code reaches orders complex like numpy does: numba
    # compares the real part first, the imaginary part on a tie, and leaves a
    # value it cannot compare with - one with a nan in either part, even when
    # the real parts differ - behind everything it is reached by
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.sort(group_idx, a)

    for a in (
        np.array([1 + 5j, 1 + complex(np.nan, 0), 3 + 0j, 1 + 2j]),
        np.array([3 + 0j, 1 + 2j, 1 + complex(np.nan, 0), 1 + 5j]),
        np.array([1 + complex(0, np.nan), 2 + 1j, 2 + 0j, 1 + 0j]),
    ):
        group_idx = np.zeros(a.size, dtype=int)
        np.testing.assert_array_equal(wrapped(group_idx, a), npg_numpy.aggregate(group_idx, a, func="sort"))


def test_sum_bool_widens_int64():
    """Documented njit-kernel deviation: bool input widens to int64 instead of
    the python-level length-dependent overflow guesses."""

    @njit_stable
    def caller(group_idx, a):
        return npg_numba.sum(group_idx, a)

    assert caller(GROUP_IDX, BOOL_A).dtype == np.int64


def test_min_default_fill_depends_on_output_dtype():
    """An omitted fill_value resolves like DEFAULT_FILL_VALUE: nan for inexact
    outputs, 0 otherwise - never a garbage nan cast into an integer array."""

    @njit_stable
    def caller(group_idx, a):
        return npg_numba.min(group_idx, a)

    group_idx = np.array([0, 0, 2, 2])  # group 1 empty
    actual = caller(group_idx, np.array([5.0, 2.0, 7.0, 3.0]))
    assert np.isnan(actual[1])
    actual = caller(group_idx, np.array([5, 2, 7, 3], dtype=np.int64))
    assert actual[1] == 0
    # the marker of aggregate()'s default asks a kernel for its own
    ints = np.array([5, 2, 7, 3], dtype=np.int64)
    np.testing.assert_array_equal(npg_numba.min(group_idx, ints, -1, DEFAULT_FILL_VALUE), npg_numba.min(group_idx, ints))


def test_fill_value_passthrough():
    """An explicit fill_value reaches the untouched groups unchanged."""

    @njit_stable
    def caller(group_idx, a, fill_value):
        return npg_numba.sum(group_idx, a, -1, fill_value)

    actual = caller(GROUP_IDX, INT_A, 42)
    assert actual[2] == 42


# the groups of the exact mean (``EXACT_MEAN_GROUPS``), for the doors only
# the bare kernel has - the call from python and from jitted code; the same
# groups through ``aggregate`` are rows of test_dtypes
@pytest.mark.parametrize("a", list(EXACT_MEAN_GROUPS.values()), ids=list(EXACT_MEAN_GROUPS))
def test_integer_mean_is_exact_from_python_and_njit(a):
    """The mean of integers is the float64 of the exact quotient, from python and from
    jitted code.
    """
    kernel = npg_numba.mean

    @njit_stable
    def caller(group_idx, a):
        return kernel(group_idx, a, 2)

    group_idx = np.zeros(len(a), dtype=np.int64)
    desired = aggregate_ref(group_idx, a, func="mean", size=2)
    for call in (lambda g, a: kernel(g, a, 2), caller):
        np.testing.assert_array_equal(call(group_idx, a), desired)
