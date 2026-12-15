"""Tests for complex input, that are run against all implemented versions of aggregate."""

import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_result_dtype,
    impl_name,
    is_purepy,
)

# no implementation warns about the nan of a group's arithmetic (#291)
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

# The functions with a well-defined complex result, following numpy semantics -
# the order statistics included, as numpy orders complex values lexicographically.
# median is the one order statistic missing: over incomparable values numpy's own
# partition and its sort disagree, so the group loop cannot tell what a poisoned
# group mediates to - what its answer has to look like is pinned by
# test_median_of_a_poisoned_group instead, and a clean group by test_median
complex_funcs = (
    "sum",
    "prod",
    "mean",
    "var",
    "std",
    "trapezoid",
    "sumofsquares",
    "first",
    "last",
    "nansum",
    "nanprod",
    "nanmean",
    "nanvar",
    "nanstd",
    "nanmedian",
    "nantrapezoid",
    "nansumofsquares",
    "cumsum",
    "all",
    "any",
    "allnan",
    "anynan",
    "nanall",
    "nanany",
    "len",
    "nanlen",
    "nanfirst",
    "nanlast",
    "min",
    "max",
    "nanmin",
    "nanmax",
    "mode",
    "argmin",
    "argmax",
    "nanargmin",
    "nanargmax",
)
# their complex result is the real squared magnitude, not complex a*a
complex_real_out_funcs = frozenset({"var", "std", "sumofsquares", "nanvar", "nanstd", "nansumofsquares"})
# these count, test or point at a position, so their result is not a number of
# the input type
complex_bool_funcs = frozenset({"all", "any", "allnan", "anynan", "nanall", "nanany"})
complex_arg_funcs = ("argmin", "argmax", "nanargmin", "nanargmax")
complex_int_funcs = frozenset({"len", "nanlen", *complex_arg_funcs})
# order statistics over the values themselves, as opposed to their positions
complex_order_funcs = ("min", "max", "nanmin", "nanmax", "mode")
# conjugating the input does not simply conjugate the result for these: it
# flips the order of two values sharing a real part
complex_asymmetric_funcs = complex_order_funcs + complex_arg_funcs


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cumsum_nan_components_stay_in_group(impl, dtype):
    """A NaN in one component of a complex cumulative sum must not contaminate
    the other groups' other component.
    """
    group_idx = np.array([0, 1, 0, 1, 2, 2, 3])
    a = np.array([1 + 2j, 3 + 4j, complex(np.nan, 5), 2 + 1j, complex(7, np.nan), 1 + 3j, 4 + 6j], dtype=dtype)
    original = a.copy()
    expected = np.empty_like(a)
    for group in range(4):
        positions = np.flatnonzero(group_idx == group)
        expected[positions] = np.cumsum(a[positions])
    result = np.asarray(impl.aggregate(group_idx, a, func="cumsum"))
    np.testing.assert_array_equal(np.real(result), np.real(expected))
    np.testing.assert_array_equal(np.imag(result), np.imag(expected))
    np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("func", ["cumprod", "nancumprod", "cummax", "nancummax", "cummin", "nancummin"])
def test_running_functions_match_reference(impl, dtype, func):
    """The running product and extremes of complex values: the extremes in
    numpy's lexicographic order, a nan in either part carried to the end of
    its group by the plain forms and left out by the nan forms - the rows
    before the first value of a group hold the fill value.

    Which nan a poisoned group carries differs between the backends (numba
    keeps the latest, numpy the first; the product of a nan and a number is a
    nan in both parts in the one and not the other), so the nans are compared
    as nans.  Group 3 holds nothing but nans, group 4 a nan before and after
    an infinity, interleaved with group 3.
    """
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 2, 2, 3, 4, 3, 4, 4, 4])
    a = np.array(
        [
            1 + 2j,
            1 - 3j,
            complex(np.nan, 1),
            4 + 5j,
            complex(1, np.nan),
            6 + 7j,
            6 - 8j,
            0 + 9j,
            5 + 0j,
            complex(np.nan, np.nan),
            -1 + 1j,
            complex(np.nan, np.nan),
            complex(np.nan, 0),
            complex(np.nan, 0),
            complex(np.inf, np.inf),
            complex(np.nan, 0),
            1 + 0j,
        ],
        dtype=dtype,
    )
    actual = np.asarray(impl.aggregate(group_idx, a, func=func, fill_value=3))
    assert_result_dtype(impl, actual, dtype)
    with np.errstate(all="ignore"):
        desired = aggregate_ref(group_idx, a, func=func, fill_value=3)
    np.testing.assert_allclose(actual, desired, rtol=1e-6, equal_nan=True)


# a group where a part of a complex value decides: an imaginary nan is carried
# to the end of its group even though numpy orders 3+0j after 2+nanj (#257);
# the running product stores the first value of a group as it is - (1+0j) *
# (inf+infj) is nan+nanj, where numpy's running product starts at inf+infj
# (#259), and its nan form leaves a nan out instead of multiplying a 1 in for
# it (#285); the products are numpy's plain formula on every python version,
# not python's, which recovers an infinity from 3.14 on (#287) - numpy's
# product of a group starts at 1 (#290), its running product at the first value;
# a python list of them is multiplied by numpy's formula as well, an integer
# among them included (#306)
_INF = complex(np.inf, np.inf)
_PARTS_CASES = {
    "cummax-imaginary-nan": ("cummax", [1 + 0j, complex(2, np.nan), 3 + 0j]),
    "cummin-imaginary-nan": ("cummin", [3 + 0j, complex(2, np.nan), 1 + 0j]),
    "nancummax-imaginary-nan": ("nancummax", [1 + 0j, complex(2, np.nan), 3 + 0j]),
    "nancummin-imaginary-nan": ("nancummin", [3 + 0j, complex(2, np.nan), 1 + 0j]),
    "cumprod-infinity": ("cumprod", [_INF, _INF]),
    "nancumprod-infinity": ("nancumprod", [_INF, _INF]),
    "cumprod-times-infinity": ("cumprod", [2, _INF]),
    "cumprod-nan-times-infinity": ("cumprod", [complex(np.nan, 0.5), complex(-np.inf, -0.0)]),
    "nancumprod-nan-between": ("nancumprod", [complex(-np.inf, 0.5), complex(np.nan, 0), _INF, 1 + 0j]),
    "nancumprod-infinity-then-nan": ("nancumprod", [_INF, complex(np.nan, 0)]),
    "nancumprod-nan-then-negative-zero": ("nancumprod", [complex(np.nan, 0), complex(-0.0, -2.0)]),
    "prod-infinity": ("prod", [_INF]),
    "prod-negative-zero": ("prod", [complex(-0.0, -2.0)]),
    "prod-imaginary-nan": ("prod", [complex(-2, np.nan)]),
    "prod-times-infinity": ("prod", [2, _INF]),
    "prod-nan-times-infinity": ("prod", [complex(np.nan, 0.5), complex(-np.inf, -0.0)]),
    "nanprod-negative-zero": ("nanprod", [complex(np.nan, 0), complex(-0.0, -2.0)]),
    "nanprod-infinity-then-nan": ("nanprod", [_INF, complex(np.nan, 0), 1 + 0j]),
    "nanprod-infinity": ("nanprod", [_INF]),
}


@pytest.mark.parametrize("skip_negative_idx", [False, True], ids=["all-rows", "skipped-row"])
@pytest.mark.parametrize(
    ("case", "dtype", "form"),
    [(case, dtype, "array") for case in _PARTS_CASES for dtype in (np.complex64, np.complex128)]
    + [(case, np.complex128, "list") for case, (func, _values) in _PARTS_CASES.items() if func.endswith("prod")],
)
def test_products_and_running_functions_match_reference_in_both_parts(impl, case, dtype, form, skip_negative_idx):
    """Each part of the answer against the group loop - a nan in one part of
    a complex value is a nan of the whole value to numpy's testing, whatever
    the other part holds, and a zero equals a negative zero, so the signs of
    the zeros are compared on their own.  A skipped row in front of the group
    leaves it pending.  The values of the products as a list are python's
    numbers, which the pure python implementation multiplies by numpy's
    formula as well (#306)."""
    if form == "list" and not is_purepy(impl):
        pytest.skip("numpy and numba read a list as the array of it")
    func, values = _PARTS_CASES[case]
    group_idx = np.zeros(len(values), dtype=int)
    if skip_negative_idx:
        group_idx = np.r_[-1, group_idx]
        values = [complex(5, 5), *values]
    a = values if form == "list" else np.array(values, dtype=dtype)
    with np.errstate(all="ignore"):
        desired = aggregate_ref(group_idx, a, func=func, skip_negative_idx=skip_negative_idx)
    actual = np.asarray(
        impl.aggregate(group_idx, a, func=func, skip_negative_idx=skip_negative_idx), dtype=desired.dtype
    )
    for actual_part, desired_part in ((actual.real, desired.real), (actual.imag, desired.imag)):
        np.testing.assert_array_equal(actual_part, desired_part)
        zeros = desired_part == 0
        np.testing.assert_array_equal(np.signbit(actual_part[zeros]), np.signbit(desired_part[zeros]))


# real values of every kind, asked for in a complex dtype: the products cast
# them to it first, as numpy's do.  The reference multiplies in the dtype of
# the values and casts after (#294), so the numba products are measured
# against the numpy ones; the nan forms leave a nan before an infinity out of
# the complex product (#285)
_REAL_VALUES_IN_A_COMPLEX_DTYPE = {
    "float64": np.array([np.inf, 2.0, -0.0, 3.0]),
    "float64-nan": np.array([np.nan, np.inf, 2.0, -0.0]),
    "float32": np.array([2.5, -np.inf, 0.5, 4.0], dtype=np.float32),
    "int64": np.array([3, -2, 5, 1]),
    "bool": np.array([True, True, False, True]),
}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("values", list(_REAL_VALUES_IN_A_COMPLEX_DTYPE))
@pytest.mark.parametrize("func", ["prod", "cumprod", "nanprod", "nancumprod"])
def test_products_of_real_values_in_a_complex_dtype(func, values, dtype):
    group_idx = np.array([0, 0, 1, 0])
    a = _REAL_VALUES_IN_A_COMPLEX_DTYPE[values]
    res = npg_numba.aggregate(group_idx, a, func=func, dtype=dtype)
    expected = npg_numpy.aggregate(group_idx, a, func=func, dtype=dtype)
    assert res.dtype == expected.dtype
    np.testing.assert_array_equal(res.real, expected.real)
    np.testing.assert_array_equal(res.imag, expected.imag)


@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
@pytest.mark.parametrize("func", complex_funcs, ids=str)
def test_matches_reference(impl, func, a_dtype):
    group_idx = np.array([0, 1, 1, 2, 2, 2])
    a = np.array([1 + 2j, 3 + 1j, 5 + 5j, -2 + 0j, 4 - 3j, 6 - 6j]).astype(a_dtype)

    res = impl.aggregate(group_idx, a, func=func, size=3)
    # the group loop of the reference is the yardstick - the same one every
    # other test of the suite measures a backend with
    expected = aggregate_ref(group_idx, a, func=func, size=3)

    res = np.asarray(res)
    if func in complex_bool_funcs:
        assert_result_dtype(impl, res, np.dtype(bool))
    elif func in complex_int_funcs:
        # the counts and the positions are int64 in every backend
        assert_result_dtype(impl, res, np.int64)
    elif func in complex_real_out_funcs:
        # the squared magnitude is real, with the real counterpart dtype of
        # the input (complex64 -> float32), exactly like np.var
        expected_real_dtype = {np.complex64: np.float32, np.complex128: np.float64}[a_dtype]
        assert_result_dtype(impl, res, expected_real_dtype)
    else:
        assert_result_dtype(impl, res, a_dtype)
    np.testing.assert_allclose(res, expected, rtol=1e-5)


@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
def test_median(impl, a_dtype):
    # traps: by magnitude these would mediate to -1.5+0j and 2+0j, by the real
    # part alone to 1-1j - only numpy's lexicographic order answers 1+4j, 1+9j
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1])
    a = np.array([1 + 9j, 1 - 1j, 2 + 0j, -5 + 0j, 1 + 9j, 1 - 1j, 2 + 0j]).astype(a_dtype)

    res = impl.aggregate(group_idx, a, func="median", size=2)
    res = np.asarray(res)
    assert_result_dtype(impl, res, a_dtype)
    expected = [np.median(vals) for vals in (a[:4], a[4:])]
    np.testing.assert_allclose(res, expected, rtol=1e-5)


@pytest.mark.parametrize("poisoned_part", ["real", "imag", "both"])
@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
def test_median_of_poisoned_group(impl, a_dtype, poisoned_part):
    """A group poisoned by one of its values answers a nan in every part.

    The answer is about the group: a plain nan (which the implementations used
    to answer with) drops the part the nan never touched - purepy dropped it
    so completely that the whole answer came back as a float.  ``median`` is
    not in ``complex_funcs`` for exactly these cases: the reference cannot
    decide them, since ``np.median`` selects the middle of a partition and
    over incomparable values partition and sort disagree.
    """
    group_idx = np.zeros(3, dtype=int)
    real = np.array([1.0, 5.0, np.nan if poisoned_part in ("real", "both") else 3.0])
    imag = np.array([2.0, 1.0, np.nan if poisoned_part in ("imag", "both") else 3.0])
    a = (real + 1j * imag).astype(a_dtype)

    res = np.asarray(impl.aggregate(group_idx, a, func="median", size=1))
    assert_result_dtype(impl, res, a_dtype)
    assert np.isnan(res[0].real) and np.isnan(res[0].imag), res[0]


@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
@pytest.mark.parametrize("reverse", [False, True], ids=["ascending", "descending"])
def test_sort(impl, a_dtype, reverse):
    # sorting follows numpy's lexicographic complex order
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([3 + 1j, 1 + 2j, 1 - 5j, 1 + 5j]).astype(a_dtype)

    res = np.asarray(impl.aggregate(group_idx, a, func="sort", reverse=reverse))
    assert_result_dtype(impl, res, a_dtype)
    order = slice(None, None, -1) if reverse else slice(None)
    expected = np.concatenate([np.sort(a[group_idx == grp])[order] for grp in range(2)])
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
@pytest.mark.parametrize("reverse", [False, True], ids=["ascending", "descending"])
def test_sort_moves_incomparable_values_last(impl, a_dtype, reverse):
    # numpy reaches a value with a nan in either part by no comparison at all -
    # also one whose real part differs from the others - and sorts it behind
    # every value it cannot be compared with, in either direction.  The pure
    # python implementation orders with the same partial comparison its sorted()
    # uses, which leaves such a value where it happens to sit.
    nan = complex(np.nan, 0)
    nanj = complex(0, np.nan)
    group_idx = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])
    a = np.array(
        [3 + 1j, 1 + 2j, 1 - 5j, 1 + 5j, 1 + nanj, nan + 1j, 0 - 0j, 0 + 0j, 2 + nanj],
        dtype=a_dtype,
    )

    res = np.asarray(impl.aggregate(group_idx, a, func="sort", reverse=reverse))
    assert_result_dtype(impl, res, a_dtype)
    # not the ascending order turned around: the incomparable values stay last
    # - the group loop is the reference, not the numpy backend the test also
    # runs on
    expected = aggregate_ref(group_idx, a, func="sort", reverse=reverse)
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("a_dtype", [np.complex64, np.complex128], ids=["complex64", "complex128"])
def test_empty_group(impl, a_dtype):
    # an empty group takes the nan default, which complex dtypes can hold
    group_idx = np.array([0, 0, 2, 2])
    a = np.array([1 + 2j, 3 + 1j, 5 + 5j, 4 - 3j]).astype(a_dtype)

    res = np.asarray(impl.aggregate(group_idx, a, func="mean", size=3))
    assert_result_dtype(impl, res, a_dtype)
    # the nan default of a complex output is a nan in *both* parts, so all
    # implementations fill an empty group identically
    assert np.isnan(res[1].real) and np.isnan(res[1].imag)


def test_nan_handling(impl):
    group_idx = np.array([0, 0, 0, 1])
    a = np.array([1 + 2j, np.nan + 0j, 3 + 1j, 5 + 5j])

    res = np.asarray(impl.aggregate(group_idx, a, func="nanmean", size=2))
    np.testing.assert_allclose(res, [np.mean([1 + 2j, 3 + 1j]), 5 + 5j], rtol=1e-5)

    # the plain mean stays poisoned by the nan, like numpy
    res = np.asarray(impl.aggregate(group_idx, a, func="mean", size=2))
    assert np.isnan(res[0].real) and np.isnan(res[0].imag)
    np.testing.assert_allclose(res[1], 5 + 5j)


# every complex function but cumsum, which yields one value per input item and
# so cannot be indexed per group
complex_nan_funcs = tuple(func for func in complex_funcs if func != "cumsum")
# and without the order statistics, which conjugating the input does not survive
complex_symmetric_funcs = tuple(func for func in complex_funcs if func not in complex_asymmetric_funcs)


@pytest.mark.parametrize("func", complex_funcs, ids=str)
def test_matches_equivalent_real_input(impl, rng, func):
    # values with a zero imaginary part have to aggregate exactly like the very
    # same values as floats - representing them as complex may not change a result
    group_idx = np.repeat(np.arange(4), 5)
    x = rng.random(group_idx.size) * 10 - 5
    if func.startswith("nan"):
        x[::4] = np.nan

    expected = np.asarray(impl.aggregate(group_idx, x, func=func, size=4))
    res = np.asarray(impl.aggregate(group_idx, x.astype(np.complex128), func=func, size=4))
    np.testing.assert_allclose(res, expected.astype(np.complex128), rtol=1e-9, equal_nan=True)


@pytest.mark.parametrize("func", complex_symmetric_funcs, ids=str)
def test_conjugation_symmetry(impl, rng, func):
    # negating every imaginary part may only negate the imaginary part of the
    # result - the functions measuring a squared magnitude ignore it entirely
    group_idx = np.repeat(np.arange(3), 4)
    a = (rng.random(group_idx.size) * 4 - 2) + 1j * (rng.random(group_idx.size) * 4 - 2)

    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=3))
    conj = np.asarray(impl.aggregate(group_idx, a.conj(), func=func, size=3))
    if func in complex_real_out_funcs | complex_bool_funcs | complex_int_funcs:
        np.testing.assert_allclose(conj, res, rtol=1e-6)
    else:
        np.testing.assert_allclose(conj, np.conj(res), rtol=1e-6)


@pytest.mark.parametrize("func", complex_nan_funcs, ids=str)
def test_nan_in_either_part(impl, func):
    # a nan in the imaginary part has to hit the result exactly like a nan in
    # the real part - the nan check looks at both parts
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([1 + 2j, 2 + 3j, np.nan + 1j, 4 + 5j, 5 + 6j, 6 + 7j, 7 + 8j, np.nan + 9j])

    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=2))
    imag_nan = np.asarray(impl.aggregate(group_idx, a.conj(), func=func, size=2))
    if func in complex_bool_funcs | complex_int_funcs:
        # truthiness and counting do not care where the nan sits
        np.testing.assert_array_equal(imag_nan, res)
        return
    if func in complex_arg_funcs:
        # these report an index, which cannot conjugate - the nan only shows up
        # in which index is (not) chosen
        np.testing.assert_array_equal(imag_nan, res)
        return
    if func in ("first", "last", "mode"):
        # these pick a value of the group, so the value simply follows the
        # conjugation - the mode's tie breaks the other way round only for
        # two values that share a real part, which these do not
        np.testing.assert_allclose(imag_nan, np.conj(res), rtol=1e-9)
        return
    if not func.startswith("nan"):
        # the plain functions propagate the nan, whichever part it hides in,
        # while their nan counterparts skip it in both parts alike
        assert np.isnan(res[0]).any() and np.isnan(imag_nan[0]).any()
    if func in complex_real_out_funcs:
        np.testing.assert_allclose(imag_nan, res, rtol=1e-6, equal_nan=True)
    else:
        np.testing.assert_allclose(imag_nan, np.conj(res), rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize(
    "dtype",
    [np.float64, bool],
    ids=["float64", "bool"],
)
@pytest.mark.parametrize("func", ["sum", "prod", "mean", "median", "first", "last", "trapezoid", "cumsum"])
def test_rejects_non_complex_dtype(impl, func, dtype):
    # a non-complex dtype would silently throw the imaginary part away
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array([1 + 2j, 3 - 1j, -2 + 4j, 5 + 5j, 6 - 6j])

    with pytest.raises(TypeError) as raised:
        impl.aggregate(group_idx, a, func=func, size=3, dtype=dtype)
    if np.dtype(dtype) is not np.dtype(bool):
        # bool is refused one step earlier, as a result dtype too narrow
        assert "cannot aggregate complex values into the non-complex dtype" in str(raised.value)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("func", ["sum", "prod", "mean"])
@pytest.mark.parametrize("as_list", [False, True])
def test_accepts_complex_scalar_dtype_classes(impl, dtype, func, as_list):
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array([1 + 2j, 3 - 1j, -2 + 4j, 5 + 5j, 6 - 6j], dtype=np.complex64)
    expected = [getattr(np, func)(a[group_idx == group], dtype=np.dtype(dtype)) for group in range(3)]
    values = list(a) if as_list else a
    result = np.asarray(impl.aggregate(group_idx, values, func=func, dtype=dtype))
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert_result_dtype(impl, result, dtype)


@pytest.mark.parametrize(
    ("func", "dtype"),
    [
        ("var", np.float32),
        ("std", np.float64),
        ("sumofsquares", np.float64),
        ("nanvar", np.float64),
        ("len", np.int64),
        ("nunique", np.int64),
        ("nannunique", np.int64),
        ("argmax", np.int64),
        ("all", bool),
    ],
)
def test_accepts_real_result_dtypes(impl, func, dtype):
    # var, std and sumofsquares measure a real squared magnitude, and the
    # counting and testing functions never were complex to begin with
    group_idx = np.array([0, 0, 1, 1, 2])
    a = np.array([1 + 2j, 3 - 1j, -2 + 4j, 5 + 5j, 6 - 6j]).astype(np.complex64)

    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=3, dtype=dtype))
    assert_result_dtype(impl, res, dtype)


@pytest.mark.parametrize("func", ["sum", "prod", "mean", "var", "std", "min", "max"])
def test_scalar(impl, func):
    # a scalar is one and the same value in every group: sum and prod can do
    # something with that, everything reducing over an array of them cannot
    group_idx = np.arange(0, 20, dtype=int).repeat(5)
    if func in ("sum", "prod"):
        res = np.asarray(impl.aggregate(group_idx, 2 + 3j, func=func))
        expected = np.asarray(impl.aggregate(group_idx, np.full(group_idx.size, 2 + 3j), func=func))
        np.testing.assert_allclose(res, expected)
    else:
        with pytest.raises((ValueError, NotImplementedError)):
            impl.aggregate(group_idx, 2 + 3j, func=func)


# the value a group missing from group_idx is filled with, for complex input -
# a nan in *both* parts wherever numpy's own default is a nan at all
complex_fill_cases = [
    ("mean", np.nan),
    ("median", np.nan),
    ("first", np.nan),
    ("last", np.nan),
    ("min", np.nan),
    ("max", np.nan),
    ("nanmean", np.nan),
    ("nanmedian", np.nan),
    ("var", np.nan),
    ("std", np.nan),
    ("nanvar", np.nan),
    ("nanstd", np.nan),
    ("sum", 0),
    ("nansum", 0),
    ("prod", 1),
    ("len", 0),
    ("nanlen", 0),
    ("trapezoid", 0),
    ("sumofsquares", 0),
    ("nansumofsquares", 0),
    ("all", 0),
    ("any", 0),
]


@pytest.mark.parametrize(("func", "fill"), complex_fill_cases)
def test_default_fill_value(impl, func, fill):
    group_idx = np.array([0, 0, 2, 2, 2])
    a = np.array([1 + 2j, 3 + 1j, 5 + 5j, 4 - 3j, 6 + 1j])

    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=3))
    if not np.isnan(fill):
        np.testing.assert_allclose(res[1], fill)
    elif func in complex_real_out_funcs:
        # a real result has no imaginary part to poison
        assert np.isnan(res[1])
    else:
        assert np.isnan(res[1].real) and np.isnan(res[1].imag)


def test_explicit_fill_value(impl):
    group_idx = np.array([0, 0, 2, 2])
    a = np.array([1 + 2j, 3 + 1j, 5 + 5j, 4 - 3j])

    res = np.asarray(impl.aggregate(group_idx, a, func="mean", size=3, fill_value=1 - 2j))
    np.testing.assert_allclose(res[1], 1 - 2j)

    # a real fill value is a complex one with a zero imaginary part
    res = np.asarray(impl.aggregate(group_idx, a, func="mean", size=3, fill_value=1.0))
    np.testing.assert_allclose(res[1], 1 + 0j)


@pytest.mark.parametrize("axis", (0, 1))
def test_axis(impl, rng, axis):
    # the labels run along the requested axis, the remaining axes are kept
    group_idx = np.array([1, 0, 0, 1])
    shape = (4, 3) if axis == 0 else (3, 4)
    a = rng.random(shape) + 1j * rng.random(shape)

    res = np.asarray(impl.aggregate(group_idx, a, func="sum", axis=axis))
    groups = np.unique(group_idx)
    if axis == 0:
        expected = np.stack([a[group_idx == grp].sum(axis=0) for grp in groups])
    else:
        expected = np.stack([a[:, group_idx == grp].sum(axis=1) for grp in groups], axis=1)
    np.testing.assert_allclose(res, expected, rtol=1e-9)
    assert_result_dtype(impl, res, a.dtype)


@pytest.mark.parametrize("func", ["sum", "mean", "var", "max", "first", "last"])
def test_non_contiguous_input(impl, rng, func):
    # a strided view is as valid an input as a contiguous array
    base = rng.random(40) + 1j * rng.random(40)
    a = base[::2]  # 20 values, stride 2 - and not contiguous
    assert not a.flags["C_CONTIGUOUS"] and not a.flags["F_CONTIGUOUS"]
    group_idx = np.repeat(np.arange(5), 4)

    expected = np.asarray(impl.aggregate(group_idx, a.copy(), func=func, size=5))
    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=5))
    np.testing.assert_allclose(res, expected, rtol=1e-9)


def test_list_input(impl):
    group_idx = np.array([0, 0, 1, 1, 1])
    a = [1 + 2j, 3 - 1j, -2 + 4j, 5 + 5j, 6 - 6j]

    res = np.asarray(impl.aggregate(group_idx, a, func="mean", size=2))
    np.testing.assert_allclose(res, [np.mean(a[:2]), np.mean(a[2:])], rtol=1e-5)
    assert_result_dtype(impl, res, np.complex128)


@pytest.mark.parametrize("func", complex_order_funcs + complex_arg_funcs)
def test_order_functions_follow_numpy_lexicographic(impl, func):
    # the traps tell magnitude, real part alone and lexicographic order apart;
    # -0.0 against 0.0 pins that a tie keeps the first of the two, like np.min
    group_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    a = np.array(
        [
            3 + 0j,  # of the smaller magnitude, but of the larger real part
            1 + 9j,
            1 + 9j,  # same real part: the imaginary parts have to decide
            1 - 1j,
            2 + 5j,  # same magnitude, same real part
            2 - 5j,
            -0.0 + 0j,  # equal by ==, but not equal in bits
            0.0 - 0j,
            float("inf") + 1j,  # an infinite real part beats every finite one
            3 - 2j,
            complex(float("inf"), float("inf")),  # the largest value there is -
            complex(float("inf"), float("inf")),  # the reduction may not start below it
        ]
    )

    res = np.asarray(impl.aggregate(group_idx, a, func=func, size=6))
    expected = aggregate_ref(group_idx, a, func=func, size=6)
    np.testing.assert_array_equal(res, np.asarray(expected))


@pytest.mark.parametrize("func", complex_order_funcs + complex_arg_funcs)
def test_order_functions_are_not_rejected_by_numba(func):
    # the numba kernels used to refuse complex values here; they compare the two
    # parts themselves now, so they have to agree with the numpy implementation
    group_idx = np.array([0, 0, 1, 1, 2, 2])
    a = np.array([1 + 9j, 1 - 1j, 3 + 0j, 2 + 5j, -0.0 + 0j, 0.0 - 0j])

    res = np.asarray(npg_numba.aggregate(group_idx, a, func=func, size=3))
    expected = np.asarray(aggregate_ref(group_idx, a, func=func, size=3))
    np.testing.assert_array_equal(res, expected)


def test_nan_in_one_part_of_order_functions(impl):
    # a nan in either part is a nan of the value, wherever it sits in it.  The
    # value is built with complex(): `np.nan * 1j` puts a nan in both parts
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([1 + 2j, 2 + 3j, complex(1.0, np.nan), 4 + 5j, 5 + 6j, 6 + 7j, 7 + 8j, np.nan + 9j])

    for func, expected in (("argmin", [-1, -1]), ("argmax", [-1, -1])):
        np.testing.assert_array_equal(np.asarray(impl.aggregate(group_idx, a, func=func, size=2)), expected)
    for func, expected in (("nanargmin", [0, 4]), ("nanargmax", [3, 6])):
        np.testing.assert_array_equal(np.asarray(impl.aggregate(group_idx, a, func=func, size=2)), expected)
    # min and max propagate the value itself, as np.min and np.max do
    for func in ("min", "max"):
        np.testing.assert_array_equal(
            np.asarray(impl.aggregate(group_idx, a, func=func, size=2)), [complex(1.0, np.nan), complex(np.nan, 9.0)]
        )
    np.testing.assert_array_equal(np.asarray(impl.aggregate(group_idx, a, func="nanmin", size=2)), [1 + 2j, 5 + 6j])
    np.testing.assert_array_equal(np.asarray(impl.aggregate(group_idx, a, func="nanmax", size=2)), [4 + 5j, 7 + 8j])


def test_order_functions_use_extreme_value_of_order():
    # the extreme of a complex dtype is inf+infj, not inf+0j: the reductions
    # seed with it, and the nan variants mask the nans with it
    group_idx = np.array([0, 1])
    a = np.array([complex(np.inf, np.inf), complex(-np.inf, -np.inf)])
    # each group holds one value, so min, max and the indices are all determined
    for func in ("min", "max", "nanmin", "nanmax"):
        np.testing.assert_array_equal(np.asarray(aggregate_ref(group_idx, a, func=func, size=2)), a)
    for func in ("argmin", "argmax", "nanargmin", "nanargmax"):
        np.testing.assert_array_equal(np.asarray(aggregate_ref(group_idx, a, func=func, size=2)), [0, 1])

    # masking with inf+0j would leave no value equal to the found minimum
    impls = [npg_numpy.aggregate, npg_numba.aggregate]
    both_in_one_group = np.array([0, 0])
    for impl in impls:
        for values, func in (
            ([complex(np.nan, 0), complex(np.inf, np.inf)], "nanargmin"),
            ([complex(np.nan, 0), complex(np.inf, np.inf)], "nanargmax"),
            ([complex(np.nan, 0), complex(-np.inf, -np.inf)], "nanargmin"),
            ([complex(np.nan, 0), complex(-np.inf, -np.inf)], "nanargmax"),
        ):
            res = np.asarray(impl(both_in_one_group, np.array(values), func=func, size=1))
            np.testing.assert_array_equal(res, [1])


@pytest.mark.parametrize("func", ["min", "max"])
def test_incomparable_value_poisons_extreme(impl, func):
    """a group holding values that cannot be compared has no comparable extreme.

    All three backends name a value with a nan in it, but not the same one: this
    group gives ``nan+nanj`` to numpy and purepy, ``nan+1j`` to numba, and
    ``nan+1j`` to numpy as well once the group is rotated - the fold names
    whichever of the incomparable values it is left with.  Which one it names is
    therefore left open here, that no backend names a comparable value is not.
    """
    a = np.array([0.665 + 1j * np.nan, np.nan + 1j, -1.32 - 1.32j, 0.28 + 0.28j])
    got = impl.aggregate(np.zeros(a.size, dtype=int), a, func=func)[0]
    assert np.isnan(got.real) or np.isnan(got.imag), f"{impl_name(impl)} names {got}"
