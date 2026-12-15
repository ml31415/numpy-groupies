"""What the kernels answer, called from python and from jitted code, held against
the python-level call and the reference.
"""

from fractions import Fraction

import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.kernels.helpers import (
    BOOL_A,
    FLOAT_A,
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
    def compiled(groups, values, size, fill):
        return kernel(groups, values, size, fill)

    groups = np.array([0, 0])
    values = np.array([large, 1], dtype=np.uint64)
    for call in (kernel, compiled):
        result = call(groups, values, 3, 7)
        assert result.dtype == np.uint64
        assert [int(value) for value in result] == [large + 1, 7, 7]


# (kernel name, kwargs, values) - the kernels run inside a jitted caller and as a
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
    ("topk", {}),
    ("topk", {"k": 3}),
    ("topk", {"k": 3, "largest": False}),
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
    expected = layer2_result(name, FLOAT_A, **kwargs)
    np.testing.assert_allclose(kernel_result(name, FLOAT_A, **kwargs), expected, equal_nan=True)
    np.testing.assert_allclose(python_kernel_result(name, FLOAT_A, **kwargs), expected, equal_nan=True)


@pytest.mark.parametrize("name", ["percentile", "nanpercentile"])
def test_percentile_is_quantile_in_percent(name):
    """The percentile is the quantile in percent - and it is a kernel of its own.

    The kernel of the percentile scales its argument down before it reaches
    the selection, so that jitted code can call it like every other kernel.
    """
    group_idx = np.array([0, 0, 1, 1])
    values = np.array([1.0, 3.0, 5.0, 7.0])

    percentile = getattr(npg_numba, name)(group_idx, values, 50.0, "linear", 2, None)
    quantile = getattr(npg_numba, name.replace("percentile", "quantile"))(group_idx, values, 0.5, "linear", 2, None)
    np.testing.assert_array_equal(percentile, quantile)


@pytest.mark.parametrize("name,kwargs", _INT_OPS)
def test_int_ops_match_layer2(name, kwargs):
    expected = layer2_result(name, INT_A, **kwargs)
    np.testing.assert_allclose(kernel_result(name, INT_A, **kwargs), expected)
    np.testing.assert_allclose(python_kernel_result(name, INT_A, **kwargs), expected)


@pytest.mark.parametrize("name,kwargs", _BOOL_OPS)
def test_bool_ops_match_layer2(name, kwargs):
    expected = layer2_result(name, BOOL_A, **kwargs)
    np.testing.assert_array_equal(kernel_result(name, BOOL_A, **kwargs), expected)
    np.testing.assert_array_equal(python_kernel_result(name, BOOL_A, **kwargs), expected)


def test_collecting_kernel_matches_layer2():
    """The collecting kernel hands out the sequences of the groups.

    Its result is a list of arrays where every other kernel returns one
    number per group - the python-level aggregate() collects them in an
    object array, and the two hold the same sequences.
    """
    expected = npg_numba.aggregate(GROUP_IDX, FLOAT_A, func="array")
    # the jitted and the python call of the kernel hand out the same sequences
    for result in (kernel_result("array", FLOAT_A), python_kernel_result("array", FLOAT_A)):
        assert len(result) == len(expected)
        for got, other in zip(result, expected):
            np.testing.assert_array_equal(got, other)
            assert got.dtype == other.dtype
        # the group without values holds an empty sequence
        assert len(result[2]) == 0


def test_njit_composition():
    """Kernels compose within jitted code - the motivating use case."""

    @njit_stable
    def zscore(group_idx, values):
        m = npg_numba.mean(group_idx, values)
        s = npg_numba.std(group_idx, values)
        return (values - m[group_idx]) / s[group_idx]

    result = zscore(np.array([0, 0, 1, 1]), np.array([1.0, 3.0, 10.0, 14.0]))
    np.testing.assert_allclose(result, [-1.0, 1.0, -1.0, 1.0])


def test_moments_answer_from_njit_like_reference():
    # the skewness and the kurtosis are available inside jitted code as well
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.skew(group_idx, a), npg_numba.kurt(group_idx, a)

    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([1.0, 2.0, 3.0, 10.0, 1.0, 2.0, 3.0, 4.0])
    skew, kurt = wrapped(group_idx, a)
    np.testing.assert_allclose(skew, aggregate_ref(group_idx, a, func="skew", size=2))
    np.testing.assert_allclose(kurt, aggregate_ref(group_idx, a, func="kurt", size=2))


def test_median_orders_complex_from_njit_like_reference():
    # the median driver selects the middle of every group with the ordering
    # of the package, which for complex values is the lexicographic order
    # numpy uses - so the kernel compiles for them and answers like the
    # reference does.  The backends themselves are compared against the
    # reference by the generic tests of the suite.
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.median(group_idx, a)

    group_idx = np.array([0, 0, 1])
    a = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    np.testing.assert_array_equal(wrapped(group_idx, a), aggregate_ref(group_idx, a, func="median", size=2))


def test_quantile_orders_complex_from_njit_like_reference():
    # the quantile driver selects the wanted quantile out of the block of every
    # group with the ordering of the package, which for complex values is the
    # lexicographic order numpy uses - so the kernel compiles for them and
    # answers like the reference does.
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.quantile(group_idx, a, 0.5, "linear", 2, None)

    group_idx = np.array([0, 0, 1])
    a = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    np.testing.assert_array_equal(wrapped(group_idx, a), aggregate_ref(group_idx, a, func="quantile", q=0.5, size=2))


def test_complex_group_nan_poisons_quantile_from_njit():
    # a nan in either part of a complex value makes the value incomparable, and
    # the whole group answers with a nan - the plain quantile is contagious
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.quantile(group_idx, a, 0.5, "linear", 2, None)

    group_idx = np.array([0, 0, 1])
    a = np.array([1 + 2j, complex(np.nan, 4.0), 5 + 6j])
    np.testing.assert_array_equal(wrapped(group_idx, a), aggregate_ref(group_idx, a, func="quantile", q=0.5, size=2))


def test_nunique_counts_distinct_values_from_njit_like_reference():
    # the driver of the distinct values orders the block of every group, so
    # that the values that differ from their predecessor are the distinct
    # ones - for complex values the order is the lexicographic one numpy
    # uses, and the nans are one value among themselves
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.nunique(group_idx, a)

    group_idx = np.array([0, 0, 0, 1])
    a = np.array([1 + 2j, 1 + 2j, 3 + 4j, complex(np.nan, 1.0)])
    np.testing.assert_array_equal(wrapped(group_idx, a), aggregate_ref(group_idx, a, func="nunique", size=2))


def test_nannunique_leaves_nans_out_from_njit_like_reference():
    @njit_stable
    def wrapped(group_idx, a):
        return npg_numba.nannunique(group_idx, a)

    group_idx = np.array([0, 0, 0, 1])
    a = np.array([1.0, 1.0, 3.0, np.nan])
    np.testing.assert_array_equal(wrapped(group_idx, a), aggregate_ref(group_idx, a, func="nannunique", size=2))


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
    result = caller(group_idx, np.array([5.0, 2.0, 7.0, 3.0]))
    assert np.isnan(result[1])
    result = caller(group_idx, np.array([5, 2, 7, 3], dtype=np.int64))
    assert result[1] == 0
    # the marker of aggregate()'s default asks a kernel for its own
    ints = np.array([5, 2, 7, 3], dtype=np.int64)
    np.testing.assert_array_equal(
        npg_numba.min(group_idx, ints, -1, DEFAULT_FILL_VALUE), npg_numba.min(group_idx, ints)
    )


def test_fill_value_passthrough():
    """An explicit fill_value reaches the untouched groups unchanged."""

    @njit_stable
    def caller(group_idx, a, fill_value):
        return npg_numba.sum(group_idx, a, -1, fill_value)

    result = caller(GROUP_IDX, INT_A, 42)
    assert result[2] == 42


# groups of integers whose sums leave the window float64 holds exactly, for
# the doors only the bare kernel has - the call from python and from jitted
# code; the ends of int64 through ``aggregate`` are rows of test_dtypes.  A
# plain group, the uint64 values that carry a 2**64 of their own, and the
# groups whose float64 mean sits a hair beside the half of a float: a
# quotient rounded twice (to the 64 bits of a long double, then to float64)
# lands on the half and goes to the even neighbour, the exact one goes the
# other way - the numpy backend still rounds twice there (#331)
EXACT_MEAN_GROUPS = [
    np.array([2**60, 2**60 + 1], dtype=np.int64),
    np.array([2**60 + 128] * 16 + [2**60 + 129], dtype=np.int64),
    np.array([-(2**60) - 128] * 16 + [-(2**60) - 129], dtype=np.int64),
    np.array([2**64 - 1, 2**64 - 2, 2**63, 1], dtype=np.uint64),
]


@pytest.mark.parametrize(
    "values", EXACT_MEAN_GROUPS, ids=["plain", "beside a half", "beside a negative half", "uint64"]
)
def test_integer_mean_is_exact_from_python_and_njit(values):
    """The mean of integers is the float64 of the exact quotient, rounded
    once - answered by the kernel itself, called from python and from jitted
    code, where no fallback could step in (#320).  The nan form is the same
    accumulation behind a test of the value, held against the exact answers
    through ``aggregate`` in test_dtypes."""
    kernel = npg_numba.mean

    @njit_stable
    def caller(group_idx, a):
        return kernel(group_idx, a, 2)

    group_idx = np.zeros(len(values), dtype=np.int64)
    want = [float(Fraction(sum(int(value) for value in values), len(values))), np.nan]
    for call in (lambda g, a: kernel(g, a, 2), caller):
        np.testing.assert_array_equal(call(group_idx, values), want)
