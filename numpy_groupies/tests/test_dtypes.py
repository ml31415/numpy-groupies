"""The dtype policy across backends: narrow integers widen, integer sums and means are
exact beyond 2**53, and an integer variance is exact or refused with an ``OverflowError``."""

import functools
import itertools
import re

import numpy as np
import pytest

from numpy_groupies.dtypes import (
    minimum_dtype,
    resolve_output_dtype,
    resolve_output_dtype_for_input,
    widen_for_fill,
)
from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.inputs import check_nton_shape
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
    EXACT_MEAN_GROUPS,
    FLOAT_MAX,
    INT64,
    assert_equal_by_parts,
    assert_requested_dtype,
    assert_result_dtype,
    checked,
    deselect_when,
    is_numpy_dtype_for_purepy,
    is_purepy,
    not_purepy,
    numpy_dtypes_not_purepy,
    row,
)
from numpy_groupies.validation import ONE_PER_ITEM_NO_PLACE


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32])
def test_sum_dtype_guess_survives_single_group(impl, dtype):
    # a single group receives every value - the sum overflow guess has to be
    # based on the input length, not on the (here smaller) number of output
    # groups, or the result silently wraps in the input dtype
    maximum = int(np.iinfo(dtype).max)
    group_idx = np.array([0, 0])
    a = np.array([maximum, maximum], dtype=dtype)
    # detected output size: one single group - the worst case for the guess
    actual = impl.aggregate(group_idx, a, func="sum")
    np.testing.assert_array_equal(actual, [2 * maximum])
    # an explicitly larger output size with fill values must not change this
    # the fill value has to fit into the dtype of the answer, which keeps the
    # sign of the input: an unsigned input answers with an unsigned dtype
    fill = -1 if np.dtype(dtype).kind == "i" else 2**31
    actual = impl.aggregate(group_idx, a, func="sum", size=3, fill_value=fill)
    np.testing.assert_array_equal(actual, [2 * maximum, fill, fill])
    assert_result_dtype(impl, actual, minimum_dtype(2 * maximum, np.dtype(dtype)))


def test_sum_bool_dtype_guess_ignores_empty_groups(impl):
    # empty groups inflate the output size, but never the number of values
    # that get summed into one group - the bool sum guess stays narrow
    actual = impl.aggregate(np.array([0, 0]), np.array([True, True]), func="sum", size=300)
    values = np.asarray(actual)
    assert values[0] == 2
    assert not values[1:].any()
    assert_result_dtype(impl, actual, np.int8)


# the sums of the two largest values of the uint64 and the int64 accumulator, which wrap to the value
# below the end of the range; the samples of a trapezoid, added in the same accumulator: they wrap there,
# are turned into a float once (beyond 2**53) and do not wrap in their own narrow dtype, as in np.trapezoid
_INTEGER_SUMS_IN_ACCUMULATOR = [
    pytest.param(np.array([2**64 - 1, 2**64 - 1], dtype=np.uint64), "sum", id="sum uint64"),
    pytest.param(np.array([2**63 - 1, 2**63 - 1], dtype=np.int64), "sum", id="sum int64"),
    pytest.param(np.array([2**64 - 1, 1], dtype=np.uint64), "trapezoid", id="trapezoid uint64"),
    pytest.param(np.array([2**63 - 1, 1], dtype=np.int64), "trapezoid", id="trapezoid int64"),
    pytest.param(np.array([2**53 + 1, 2**53 + 2], dtype=np.int64), "trapezoid", id="trapezoid beyond 2**53"),
    pytest.param(np.array([127, 1], dtype=np.int8), "trapezoid", id="trapezoid int8"),
    pytest.param(np.array([2**31 - 1, 2**31 - 1], dtype=np.int32), "sum", id="sum int32"),
    pytest.param(np.array([2**31 - 1, 1], dtype=np.int32), "trapezoid", id="trapezoid int32"),
    pytest.param(np.array([2**32 - 1, 1], dtype=np.uint32), "trapezoid", id="trapezoid uint32"),
]


@not_purepy("pure python adds python integers, which do not wrap")
@pytest.mark.parametrize(("a", "func"), _INTEGER_SUMS_IN_ACCUMULATOR)
def test_integer_sums_wrap_in_accumulator(impl, a, func):
    """The sums of integers, and the integer samples a trapezoid adds, wrap in the accumulator of their
    sign, as numpy's do, and are turned into a float once (pure python, with python integers, does not wrap)."""
    group_idx = np.zeros(a.size, dtype=int)
    actual = impl.aggregate(group_idx, a, func=func, size=1)
    desired = aggregate_ref(group_idx, a, func=func, size=1)
    np.testing.assert_array_equal(actual, desired)


_NARROW_INTEGER_DTYPES = [np.dtype(t) for t in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32)]
_SQUARES_CASES = list(itertools.product(_NARROW_INTEGER_DTYPES, ("sumofsquares", "nansumofsquares")))


def _compose_widest_values(dtype):
    """Two pairs of values of ``dtype``: the widest ones (at most 50000) and a half of the widest and a one."""
    maximum = min(int(np.iinfo(dtype).max), 50000)
    return np.array([maximum, maximum - 1, maximum // 2, 1], dtype=dtype)


# the labels of a group of two rows and of two groups of two rows, which many rows below share
_in_one_pair = functools.partial(row, np.array([0, 0]))
_in_two_pairs = functools.partial(row, np.array([0, 0, 1, 1]))

# the sum of the squares of integers is exact in the accumulator of their sign; a signed one fills a third group
# with -1
_SQUARES_OF_NARROW_INTEGERS = [
    _in_two_pairs(
        _compose_widest_values(dtype),
        func,
        **({"size": 3, "fill_value": -1} if dtype.kind == "i" else {"size": 2}),
        id=f"{func} {dtype}",
    )
    for dtype, func in _SQUARES_CASES
]

# the square of the widest value of the dtype is exact as well, one value per group: two squares of the widest
# uint32 leave even the uint64
_SQUARE_OF_THE_WIDEST_VALUE = [
    row(np.array([0]), np.array([np.iinfo(dtype).max], dtype), func, size=1, id=f"{func} {dtype}, widest value")
    for dtype, func in _SQUARES_CASES
]

# a float dtype asked for takes the exact sum of the squares
_SQUARES_IN_A_FLOAT_DTYPE = [
    _in_one_pair(
        np.array([[20000, -20000], [10000, -10000]], dtype=np.int16),
        func,
        axis=1,
        dtype=np.float64,
        id=f"{func} int16 in float64",
    )
    for func in ("sumofsquares", "nansumofsquares")
]


def _narrow_product(dtype, func):
    """The row of a product of the widest value of ``dtype`` and two small ones, or of a trapezoid of it and a one."""
    maximum = int(np.iinfo(dtype).max)
    a = np.array([maximum, 2, 3] if func == "prod" else [maximum, 1], dtype=dtype)
    one_group = np.zeros(a.size, dtype=int)
    return row(one_group, a, func, size=1, id=f"{func} of {dtype} not wrapped")


# no product or trapezoid of narrow integers is wrapped in their own dtype: the product of the widest value and two
# small ones, the widest value and a one, whose pair added in the dtype would wrap (the square of the widest value:
# _SQUARE_OF_THE_WIDEST_VALUE)
_NARROW_PRODUCTS_NEVER_WRAPPED = [
    _narrow_product(dtype, func) for dtype in _NARROW_INTEGER_DTYPES for func in ("prod", "trapezoid")
]

# an integer sum is exact where its partial sums leave float64: of uint64 beyond int64, with a fill or without
_in_groups_0_2 = functools.partial(row, np.array([0, 2, 0, 2]), size=4)
_SUMS_OF_UINT64_BEYOND_INT64 = [
    _in_groups_0_2(np.array([big, 3, 1, 4], np.uint64), func, fill_value=fill, id=f"{func} uint64 {big}, fill {fill}")
    for func, big, fill in itertools.product(("sum", "nansum"), (10**18, 2**63, 2**64 - 2), (0, 7))
]


# sums beyond 2**60 that fit the dtype, the one derived and the one asked for
_SUMS_BEYOND_2_60 = [
    _in_groups_0_2(
        np.array([2**60 + 1, 2**53 + 1, 2**60 + 2, 2**53 + 2], dtype=dtype),
        func,
        fill_value=fill_value,
        dtype=dtype if is_requested else None,
        id=f"{func} {np.dtype(dtype)} beyond 2**60, fill {fill_value}" + (", dtype asked for" if is_requested else ""),
    )
    for func, dtype, fill_value, is_requested in itertools.product(
        ("sum", "nansum"), (np.int64, np.uint64), (0, 7), (False, True)
    )
]

# the ends of int64 cancel to -1, which float64 partial sums round away; a sum inside float64 stays on the plain
# path; along an axis the sums are exact as well
_SUMS_AT_THE_EDGES_OF_FLOAT64 = [
    *[
        row(
            np.array([0, 1, 0, 1]), np.array([2**60 + 1, INT64.min, -(2**60), INT64.max]), func, size=2, id=f"{func} cancellation"
        )
        for func in ("sum", "nansum")
    ],
    *[_in_one_pair(np.array([-(2**52), 2**52]), func, size=1, id=f"{func} inside float64") for func in ("sum", "nansum")],
    *[
        _in_one_pair(np.array([[2**60 + 1, -(2**60)], [2**53 + 1, -(2**53)]]), func, axis=1, id=f"{func} along an axis")
        for func in ("sum", "nansum")
    ],
]

# groups of one to five values, so that the median of narrow integers and flags takes both the odd and the even
# branch: values spread over the range of the dtype, in an order of no pattern
_NARROW_MEDIAN_COUNTS = [1, 2, 3, 4, 5, 2, 4]
_NARROW_MEDIAN_LABELS = np.repeat(np.arange(len(_NARROW_MEDIAN_COUNTS)), _NARROW_MEDIAN_COUNTS)
_NARROW_MEDIAN_ORDER = (np.arange(_NARROW_MEDIAN_LABELS.size) * 8) % _NARROW_MEDIAN_LABELS.size


_MEDIAN_OF_NARROW_INTEGERS = [
    row(
        _NARROW_MEDIAN_LABELS,
        (_NARROW_MEDIAN_ORDER % 2 == 0)
        if dtype is np.bool_
        else np.linspace(0, np.iinfo(dtype).max, _NARROW_MEDIAN_LABELS.size)[_NARROW_MEDIAN_ORDER].astype(dtype),
        func,
        id=f"{func} of {np.dtype(dtype)}",
    )
    for func in ("median", "nanmedian")
    for dtype in (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32)
]

# a position of uint64 values float64 does not tell apart keeps their order, flat and along an axis
_UINT64_POSITION_CASES = list(itertools.product(("argmin", "argmax", "nanargmin", "nanargmax"), (2**53, 2**63, 2**64 - 8)))


def _compose_uint64_values(base):
    return np.array([base + 1, base, base + 2, base + 3, base + 2, base + 3], dtype=np.uint64)


_position_of_uint64 = functools.partial(row, np.array([0, 0, 2, 2, 2, 2]), fill_value=-1)
_POSITIONS_OF_UINT64 = [
    _position_of_uint64(_compose_uint64_values(base), func, id=f"{func} of uint64 at {base}")
    for func, base in _UINT64_POSITION_CASES
]
_POSITIONS_OF_UINT64_ALONG_AN_AXIS = [
    _position_of_uint64(
        np.stack([_compose_uint64_values(base)] * 2), func, axis=-1, id=f"{func} of uint64 at {base} along an axis"
    )
    for func, base in _UINT64_POSITION_CASES
]

# the variance of integers is exact around a large offset, of int64 and of uint64 beyond 2**63 (whose deviation
# comes out of the bit pattern of the difference), with or without a degree of freedom and along an axis; the
# squared deviations of int32 still dominate the variance below the gate of exactness, where the plain path of
# float64 is taken
_VARIANCE_OF_INTEGERS = [
    *[
        _in_two_pairs(
            np.array([2**60, 2**60 + 1, 2**60 + 7, 2**60 + 10], dtype),
            func,
            ddof=ddof,
            size=3,
            fill_value=7,
            id=f"{func} of {dtype} at 2**60, ddof {ddof}",
        )
        for func in ("var", "std", "nanvar", "nanstd")
        for dtype, ddof in itertools.product(map(np.dtype, (np.int64, np.uint64)), (0, 1))
    ],
    _in_one_pair(np.array([2**63 + 10**18, 2**63 + 10**18 + 4], dtype=np.uint64), "var", size=1, id="var of uint64 beyond 2**63"),
    _in_two_pairs(
        np.array([2**31 - 1, -(2**31) + 3, 2**31 - 1, -(2**31) + 7], dtype=np.int32), "var", size=2, id="var of int32 at its ends"
    ),
    _in_two_pairs(np.array([100, 103, -50, -46], dtype=np.int16), "var", size=2, id="var"),
    _in_one_pair(
        np.array([[2**60, 2**60 + 1], [2**60 + 10, 2**60 + 13]], dtype=np.int64), "var", axis=1, id="var at 2**60 along an axis"
    ),
]

# the mean of integers is exact whatever the size of its total: sums that cancel to a small mean at the ends of
# int64, a total at the gate 2**53 and beyond it, and small integers
_MEAN_OF_INTEGERS = [
    *[
        row(
            np.array([0, 0, 1, 1, 1]),
            np.array([INT64.max, -INT64.max + 1, INT64.max, INT64.max, INT64.max]),
            func,
            size=3,
            id=f"{func} cancelling at the ends of int64",
        )
        for func in ("mean", "nanmean")
    ],
    _in_one_pair(np.array([2**52, 2**52]), "mean", size=1, id="mean at 2**53"),
    row(np.array([0, 0, 0]), np.array([2**52, 2**52, 2**52]), "mean", size=1, id="mean beyond 2**53"),
    row(np.array([0, 0, 0, 1, 1, 1]), np.array([1, 2, 3, 4, 5, 6]), "mean", size=2, id="mean"),
]

# a function of the floats answers a float of integers
_FLOATS_OF_INTEGERS = [
    row(np.arange(10).repeat(3), np.arange(30), func, id=f"{func.__name__} of integers")
    for func in (np.std, np.var, np.mean, np.median, np.nanmedian, np.trapezoid)
]

# flags have a smallest and a largest value, and the positions name them; a product of flags is an integer
_FLAGS = [
    _in_two_pairs(np.array([True, False, False, True]), func, size=2, id=func)
    for func in ("min", "max", "argmin", "argmax", "prod")
]

# the calls of integers and flags the reference answers exactly: labels, values and keywords
_ANSWERED_CALLS = [
    *_SQUARES_OF_NARROW_INTEGERS,
    *_SQUARE_OF_THE_WIDEST_VALUE,
    *_SQUARES_IN_A_FLOAT_DTYPE,
    *_NARROW_PRODUCTS_NEVER_WRAPPED,
    *_SUMS_OF_UINT64_BEYOND_INT64,
    *_SUMS_BEYOND_2_60,
    *_SUMS_AT_THE_EDGES_OF_FLOAT64,
    *_MEDIAN_OF_NARROW_INTEGERS,
    *_POSITIONS_OF_UINT64,
    *_POSITIONS_OF_UINT64_ALONG_AN_AXIS,
    *_VARIANCE_OF_INTEGERS,
    *_MEAN_OF_INTEGERS,
    *_FLOATS_OF_INTEGERS,
    *_FLAGS,
]


@deselect_when(lambda impl, kwargs: is_purepy(impl) and "axis" in kwargs, reason="pure python takes no axis")
@deselect_when(
    lambda impl, kwargs: is_numpy_dtype_for_purepy(impl, kwargs.get("dtype")),
    reason="pure python takes python number types alone",
)
@pytest.mark.parametrize(("group_idx", "a", "func", "kwargs"), _ANSWERED_CALLS)
def test_matches_the_reference(impl, group_idx, a, func, kwargs):
    """Every backend answers the value of the group loop exactly, in its dtype, and leaves the values as they were."""
    before = a.copy()
    reference = aggregate_ref_along_axis if "axis" in kwargs else aggregate_ref
    actual = impl.aggregate(group_idx, a, func=func, **kwargs)
    desired = reference(group_idx, a, func=func, **kwargs)
    assert_requested_dtype(impl, actual, desired.dtype)
    np.testing.assert_array_equal(np.asarray(actual), desired)
    np.testing.assert_array_equal(a, before)


# fractions, whose partial sums (and products) their dtype does not hold: the exact result, rounded once into it. One
# rounded at every step, as np.sum of so few values does it, is the float beside it (0.70000005)
_fractions_in_float32 = functools.partial(checked, np.zeros(3, dtype=int))
_FRACTIONS_ROUNDED_ONCE = [
    _fractions_in_float32(np.array([0.1, 0.2, 0.4], np.float32), "sum", np.float32([0.7]), id="sum"),
    _fractions_in_float32(np.array([0.1, 0.2, 0.4], np.float32), "nanmean", np.float32([0.23333333]), id="nanmean"),
    _fractions_in_float32(np.array([0.1, 0.3, 0.3], np.float32), "sumofsquares", np.float32([0.19000001]), id="sumofsquares"),
    _fractions_in_float32(np.array([0.1, 0.7, 0.4], np.float32), "trapezoid", np.float32([0.95]), id="trapezoid"),
    checked(np.array([0, 0]), np.array([0.1, 0.3], np.float32), "var", np.float32([0.010000001]), id="var"),
    checked(np.array([0, 0, 0, 0]), np.array([0.1, 0.2, np.nan, 0.4], np.float32), "nansum", np.float32([0.7]), id="nansum"),
    _fractions_in_float32(np.array([0.1, 0.7, 0.3], np.float32), "std", np.float32([0.24944381]), id="std"),
    checked(
        np.zeros(4, dtype=int), np.array([1.1, 1.3, 1.7, 1.9], np.float16), "prod", np.float16([4.617]), id="prod of float16"
    ),
]

# float16 results from float16 values, and from float32 values with float16 asked for: the exact result lies behind the
# middle of two float16 numbers by less than float32 holds. Rounded into float32 first it is the middle, then the even
# one of the two (1.0 instead of 1.001; the last digit of the moments differs by one or two)
_BEHIND_THE_MIDDLE = [1, 2**-11, 2**-24]
_SPREAD_BEHIND_THE_MIDDLE = [2, -2, 2**-5, -(2**-5), 2**-5, -(2**-5), 2**-11, -(2**-11)]
_FLOAT16_ROUNDED_ONCE = [
    checked(np.zeros(len(a), dtype=int), np.array(a, dtype), func, np.float16([desired]), id=f"{func}, {name}", **kwargs)
    for a, func, desired in (
        (_BEHIND_THE_MIDDLE, "sum", 1.001),
        ([4, 2**-9, 2**-22, 0], "nanmean", 1.001),
        ([1, 2**-6, 2**-6, 2**-12], "sumofsquares", 1.001),
        ([0, *_BEHIND_THE_MIDDLE, 0], "trapezoid", 1.001),
        (_SPREAD_BEHIND_THE_MIDDLE, "nanvar", 1.001),
        ([4.625, 4.75, 4.5, 4.25, 1.125, 1.75], "skew", -0.988),
        ([4.75, 2.75, 3.125, 3.125, 3.625], "nankurt", 2.084),
    )
    for dtype, kwargs, name in ((np.float16, {}, "float16"), (np.float32, {"dtype": np.float16}, "float32 in float16"))
]


@deselect_when(
    lambda impl, kwargs: is_numpy_dtype_for_purepy(impl, kwargs.get("dtype")),
    reason="pure python takes python number types alone",
)
@pytest.mark.parametrize(("group_idx", "a", "func", "kwargs", "desired"), [*_FRACTIONS_ROUNDED_ONCE, *_FLOAT16_ROUNDED_ONCE])
def test_result_of_narrow_floats_is_rounded_once(impl, group_idx, a, func, kwargs, desired):
    """Every backend, and the reference they are measured against, rounds the exact result once into the dtype of the
    result (pure python's float is rounded by its caller)."""
    assert_equal_by_parts(impl.aggregate(group_idx, a, func=func, **kwargs), desired)
    assert_equal_by_parts(aggregate_ref(group_idx, a, func=func, **kwargs), desired)


# no sum or running sum of narrow integers or of flags is wrapped in their own dtype: the widest value twice and a
# half of it, and two flags, whose sum is a count
_SUMS_WIDENED_BY_THE_ROWS = [
    *[
        row(
            np.zeros(3, dtype=int),
            np.array([np.iinfo(dtype).max] * 2 + [np.iinfo(dtype).max // 2], dtype),
            func,
            size=1,
            id=f"{func} of {dtype} not wrapped",
        )
        for dtype, func in itertools.product(_NARROW_INTEGER_DTYPES, ("sum", "cumsum"))
    ],
    *[_in_two_pairs(np.array([True, False, False, True]), func, size=2, id=func) for func in ("sum", "cumsum")],
]


@pytest.mark.parametrize(("group_idx", "a", "func", "kwargs"), _SUMS_WIDENED_BY_THE_ROWS)
def test_sums_widened_by_the_rows_match_the_reference(impl, group_idx, a, func, kwargs):
    """Every backend answers the sum of the group loop exactly, in the kind of its dtype: the width of a sum
    widened by the rows is the package's own (``test_fill_dtype_rule``), the reference sums in the accumulator."""
    actual = impl.aggregate(group_idx, a, func=func, **kwargs)
    desired = aggregate_ref(group_idx, a, func=func, **kwargs)
    np.testing.assert_array_equal(np.asarray(actual), desired)
    if is_purepy(impl):
        assert_requested_dtype(impl, actual, desired.dtype)
    else:
        assert actual.dtype.kind == desired.dtype.kind


# the functions that answer the middle of the two values of an even group
_MIDDLE_FUNCTIONS = [
    pytest.param("median", {}, id="median"),
    pytest.param("nanmedian", {}, id="nanmedian"),
    pytest.param("quantile", {}, id="quantile"),
    pytest.param("quantile", {"method": "midpoint"}, id="quantile midpoint"),
    pytest.param("nanquantile", {}, id="nanquantile"),
]
# flags and narrow integers are not summed in their dtype, which overflows and adds flags as a logical or
_MIDDLES_OF_FLAGS_AND_NARROW_INTEGERS = [
    pytest.param(np.array([True, True]), 1.0, id="bool"),
    pytest.param(np.array([False, False]), 0.0, id="bool zero"),
    pytest.param(np.array([False, True]), 0.5, id="bool half"),
    pytest.param(np.array([100, 100], dtype=np.int8), 100.0, id="int8"),
    pytest.param(np.array([100, 104], dtype=np.int8), 102.0, id="int8 sum"),
    pytest.param(np.array([200, 200], dtype=np.uint8), 200.0, id="uint8"),
    pytest.param(np.array([30000, 32000], dtype=np.int16), 31000.0, id="int16"),
]
# integers of 64 bits: the exact middle, rounded once, also beyond the mantissa and the range of int64
_MIDDLES_OF_WIDE_INTEGERS = [
    pytest.param(np.array([np.int64(2**62), np.int64(2**62)]), 2.0**62, id="int64"),
    pytest.param(np.array([INT64.min, INT64.max]), -0.5, id="int64 ends"),
    pytest.param(np.array([3, 2**54 + 1]), 2.0**53 + 2, id="int64 wide"),
    pytest.param(np.array([2**64 - 4, 2**64 - 1], dtype=np.uint64), 2.0**64, id="uint64 wide"),
]
# floats: no overflow at the ends of their range, an infinity where one is among the values
_MIDDLES_OF_FLOATS = [
    pytest.param(np.array([FLOAT_MAX, FLOAT_MAX]), FLOAT_MAX, id="float ends"),
    pytest.param(np.array([FLOAT_MAX / 2, FLOAT_MAX]), 0.75 * FLOAT_MAX, id="float sum"),
    pytest.param(np.array([1.0, np.inf]), np.inf, id="infinity"),
    pytest.param(np.array([-np.inf, np.inf]), np.nan, id="infinities"),
    pytest.param(np.array([np.inf, np.inf]), np.inf, id="one infinity twice"),
    pytest.param(np.array([-np.inf, -np.inf]), -np.inf, id="one negative infinity twice"),
]
# complex values: the middle part by part
_MIDDLES_OF_COMPLEX_VALUES = [pytest.param(np.array([1 + 2j, 3 - 1j]), 2 + 0.5j, id="complex")]
_MIDDLES_OF_EVEN_GROUPS = [
    *_MIDDLES_OF_FLAGS_AND_NARROW_INTEGERS,
    *_MIDDLES_OF_WIDE_INTEGERS,
    *_MIDDLES_OF_FLOATS,
    *_MIDDLES_OF_COMPLEX_VALUES,
]


@pytest.mark.parametrize(("func", "kwargs"), _MIDDLE_FUNCTIONS)
@pytest.mark.parametrize(("a", "desired"), _MIDDLES_OF_EVEN_GROUPS)
def test_middle_of_even_group(impl, func, kwargs, a, desired):
    """The middle of the two values of an even group: not summed in the dtype
    of the values, which overflows for narrow integers and makes bool
    addition a logical or; exact for the integers beyond the float mantissa,
    rounded once; no overflow at the ends of the floats - the same middle for
    the median and the quantile at a half, in every backend."""
    group_idx = np.array([0, 0])
    np.testing.assert_array_equal(impl.aggregate(group_idx, a, func, size=1, **kwargs), [desired])


@pytest.mark.parametrize(("func", "kwargs"), _MIDDLE_FUNCTIONS)
@pytest.mark.parametrize(("a", "desired"), _MIDDLES_OF_EVEN_GROUPS)
def test_reference_middle_of_even_group(func, kwargs, a, desired):
    """The group loop answers the middles of ``test_middle_of_even_group``, the yardstick of the sweeps."""
    actual = aggregate_ref(np.array([0, 0]), a, func=func, size=1, **kwargs)
    np.testing.assert_array_equal(actual, [desired])


@pytest.mark.parametrize("func", ["var", "std"])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_variance_full_span_raises(impl, dtype, func):
    limits = np.iinfo(dtype)
    a = np.array([limits.min, limits.max], dtype=dtype)
    with pytest.raises(OverflowError, match="span"):
        impl.aggregate(np.array([0, 0]), a, func=func, size=1)
    np.testing.assert_array_equal(a, np.array([limits.min, limits.max]))


# the groups of the exact mean, and a small one inside the window of float64,
# which answers in the requested dtype alike
MEAN_GROUPS = {"small": np.array([1, 2], dtype=np.int64), **EXACT_MEAN_GROUPS}


@pytest.mark.parametrize("func", ["mean", "nanmean"])
@pytest.mark.parametrize("a", list(MEAN_GROUPS.values()), ids=list(MEAN_GROUPS))
@pytest.mark.parametrize(
    ("dtype", "fill_value"),
    [
        (float, DEFAULT_FILL_VALUE),
        (np.float32, 2.5),
        # the default of a complex answer is a nan in both parts
        (complex, DEFAULT_FILL_VALUE),
        (np.complex64, 1j),
    ],
)
@numpy_dtypes_not_purepy
def test_integer_mean_beyond_exact_window_exact(impl, func, a, dtype, fill_value):
    # the mean is the float64 of the exact quotient of the exact total,
    # rounded once; a float32 or a complex dtype takes that float64 as it
    # casts it, and the fill in that dtype - as the reference takes it
    kwargs = {"func": func, "size": 2, "dtype": dtype, "fill_value": fill_value}
    group_idx = np.zeros(len(a), dtype=int)
    actual = impl.aggregate(group_idx, a, **kwargs)
    assert_requested_dtype(impl, actual, dtype)
    desired = aggregate_ref(group_idx, a, **kwargs)
    assert_equal_by_parts(actual, desired)


# the exact mean of flags and of integers narrower than 64 bits, at the ends of their dtype: the means of the groups
# [first, second] and [3]. The building block is called directly, as a call of aggregate reaches it for these dtypes
# only from millions of rows (the number of the values times their largest magnitude beyond 2**53)
_EXACT_MEAN_OF_NARROW_VALUES = [
    pytest.param(np.array([True, False, True]), [0.5, 1.0], id="bool"),
    pytest.param(np.array([127, -128, 3], dtype=np.int8), [-0.5, 3.0], id="int8"),
    pytest.param(np.array([32767, -32768, 3], dtype=np.int16), [-0.5, 3.0], id="int16"),
    pytest.param(np.array([2**31 - 1, -(2**31), 3], dtype=np.int32), [-0.5, 3.0], id="int32"),
    pytest.param(np.array([255, 0, 3], dtype=np.uint8), [127.5, 3.0], id="uint8"),
    pytest.param(np.array([65535, 0, 3], dtype=np.uint16), [32767.5, 3.0], id="uint16"),
    pytest.param(np.array([2**32 - 1, 0, 3], dtype=np.uint32), [2147483647.5, 3.0], id="uint32"),
]


@pytest.mark.parametrize(("a", "desired"), _EXACT_MEAN_OF_NARROW_VALUES)
def test_exact_integer_group_mean_of_narrow_values(a, desired):
    actual = exact_integer_group_mean(np.array([0, 0, 1]), a, 2, DEFAULT_FILL_VALUE, np.dtype(np.float64))
    np.testing.assert_array_equal(actual, desired)


INTEGER_DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


# the dtype of the values, the rows, the dtype of their sum: no row and one row keep the dtype of the values, flags
# counted in int8
_SUM_LADDER_BOTTOM = [(dtype, n, "int8" if dtype == "bool" else dtype) for dtype, n in itertools.product(INTEGER_DTYPES, (0, 1))]
# the first step: the sum of 128 flags leaves int8, two rows of a narrow integer widen to the dtype of 32 bits of its
# sign, of a 32-bit one to 64 bits
_SUM_LADDER_FIRST_STEP = [
    ("bool", 128, "int32"),
    ("int8", 2, "int32"),
    ("int16", 2, "int32"),
    ("int32", 2, "int64"),
    ("uint8", 2, "uint32"),
    ("uint16", 2, "uint32"),
    ("uint32", 2, "uint64"),
]
# past the integers the ladder ends in float64. A signed dtype reaches one further at its negative end, which decides
# its edges; an unsigned one has none
_SUM_LADDER_EDGES = [
    *((dtype, 10**30, "float64") for dtype in ("bool", "int8", "int16", "int32", "uint8", "uint16", "uint32")),
    ("int16", 2**16, "int32"),
    ("int16", 2**16 + 1, "int64"),
    ("int32", 2**32, "int64"),
    ("int32", 2**32 + 1, "float64"),
    ("uint8", (2**32 - 1) // 255, "uint32"),
    ("uint8", (2**32 - 1) // 255 + 1, "uint64"),
    ("uint16", (2**32 - 1) // 65535, "uint32"),
    ("uint16", (2**32 - 1) // 65535 + 1, "uint64"),
]
# the integers of 64 bits are the accumulator of their sign: no count of rows widens them
_SUM_LADDER_TOP = [("int64", 10**30, "int64"), ("uint64", 10**30, "uint64")]
_SUM_LADDER = [*_SUM_LADDER_BOTTOM, *_SUM_LADDER_FIRST_STEP, *_SUM_LADDER_EDGES, *_SUM_LADDER_TOP]


@pytest.mark.parametrize(("dtype", "n", "desired"), _SUM_LADDER)
def test_sum_ladder_by_number_of_rows(dtype, n, desired):
    """The dtype of a sum of ``n`` rows holds ``n`` times the smallest and ``n`` times the largest value;
    a sum no integer dtype holds answers float64, never float32."""
    assert resolve_output_dtype(None, "sum", np.dtype(dtype), n) == np.dtype(desired)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_dtype_policy_of_running_values_and_products(dtype):
    """The dtype policy of the answers that accumulate: the running sums
    widen by the number of rows as the sums do (the same dtype for the same values), the
    products land in the accumulator of the input's own sign, and the
    functions that hand the values of the group out keep the dtype of the
    values.  The widening ends in numpy's accumulator (int64 for the signed values
    and bool, uint64 for the unsigned ones) with a 32-bit step in the
    middle, and it never crosses the sign: an unsigned input
    never lands in a signed dtype, where half of its range would read as
    negative.
    """
    a_dtype = np.dtype(dtype)
    n = 1000
    # the running sums widen as the sums do, whatever the size of a
    # single group - their growth is linear, and the count is known
    for func in ("sum", "nansum", "cumsum", "nancumsum"):
        assert resolve_output_dtype(None, func, a_dtype, n) == resolve_output_dtype(None, "sum", a_dtype, n), func
    # the products grow exponentially - no widening by the rows can promise
    # them anything, and the wide accumulator of the input's own sign is the
    # floor
    accumulator = np.promote_types(a_dtype, np.uint if a_dtype.kind == "u" else np.int_)
    for func in ("prod", "nanprod", "cumprod", "nancumprod"):
        assert resolve_output_dtype(None, func, a_dtype, n) == accumulator, func
    # the extrema and the sorted values hand out the values of the group
    # themselves - their dtype is the dtype of the values
    for func in ("min", "max", "sort", "cummin", "cummax"):
        assert resolve_output_dtype(None, func, a_dtype, n) == a_dtype, func


@pytest.mark.parametrize("func", ["len", "nanlen", "nunique", "nannunique", "argmax", "argmin", "nanargmin", "nanargmax"])
def test_counts_and_positions_are_of_the_platform_width(func):
    """A count and a position are ``intp``, as numpy's arg reductions."""
    assert resolve_output_dtype(None, func, np.dtype(np.float64), 4) == np.dtype(np.intp)


# the two helpers of the numpy level the tests above only reach through
# ``aggregate``: the dtype policy asked directly, and the shape check


def test_resolve_output_dtype_for_input():
    dtype = resolve_output_dtype_for_input(None, "mean", np.arange(10, dtype=int), 10)
    assert np.issubdtype(dtype, np.floating)


@pytest.mark.parametrize("n_values", [2, 4], ids=["fewer values than cells", "more values than cells"])
def test_check_nton_shape_names_values_and_cells(n_values):
    """A one-out-per-in function whose values do not fill the cells of the size says how many there are of each."""
    ret = np.arange(n_values)
    message = ONE_PER_ITEM_NO_PLACE.format(func="sort", n_values=n_values, n_cells=3, size=(3,))
    with pytest.raises(ValueError, match=re.escape(message)):
        check_nton_shape(ret, 3, "sort")


@pytest.mark.parametrize(
    ("size", "desired"),
    [
        pytest.param(3, "(3,)", id="int"),
        pytest.param((3,), "(3,)", id="tuple"),
        pytest.param(np.array([3]), "(3,)", id="array"),
    ],
)
def test_check_nton_shape_names_size_in_all_forms(size, desired):
    """The size is a tuple of its dimensions, no matter how the caller wrote it."""
    ret = np.arange(2)
    with pytest.raises(ValueError, match=re.escape(f"cells of size {desired}")):
        check_nton_shape(ret, size, "sort")


def test_check_nton_shape_stays_quiet_for_agreeing_sizes():
    """No complaint when the output holds as many entries as the size asks for."""
    check_nton_shape(np.arange(3), 3, "sort")
    check_nton_shape(np.arange(6), (2, 3), "sort")


@pytest.mark.parametrize(
    ("func", "dtype", "fill_value", "widened"),
    [
        # a fraction, a nan and an infinity are no integers
        ("sum", np.int64, 1.5, np.float64),
        ("mode", np.int8, np.nan, np.float64),
        ("cumsum", np.int32, -np.inf, np.float64),
        # a whole number out of their range: the narrowest wider integer dtype
        # that holds it, signed for a negative one among unsigned values
        ("max", np.int8, 300, np.int32),
        ("max", np.int8, -200, np.int32),
        ("max", np.int8, 300.0, np.int32),
        ("sum", np.int8, 200, np.int32),
        ("first", np.uint8, 300, np.uint32),
        ("first", np.uint8, -1, np.int32),
        ("sort", np.uint16, -1, np.int32),
        ("topk", np.uint32, -1, np.int64),
        ("first", np.uint64, -1, np.float64),
        ("first", np.int64, 2**63, np.float64),
        # a fill the integers hold
        ("max", np.int8, 2.0, np.int8),
        ("max", np.int8, True, np.int8),
        ("sumofsquares", np.uint64, 2**64 - 1, np.uint64),
        # a float beyond the range of a float dtype - one that rounds stays,
        # and the widest float widens no further: the rule refuses the fill
        ("first", np.float16, 1e10, np.float32),
        ("mean", np.float32, 1e300, np.float64),
        ("first", np.float16, 1e300, np.float64),
        ("var", np.float32, 2**200, np.float64),
        ("first", np.complex64, 1e300j, np.complex128),
        ("first", np.float16, 0.1, np.float16),
        ("first", np.float16, 65519.0, np.float16),
        ("first", np.float16, 65520.0, np.float32),
        ("first", np.float32, 3.4028235e38, np.float32),
        ("first", np.float32, np.inf, np.float32),
        ("first", np.float64, 2**1100, np.float64),
        # a fill of another kind widens nothing: the rule refuses it
        ("first", np.float64, 1j, np.float64),
        ("first", np.int64, "x", np.int64),
        # a flag, a position and a count answer in a dtype of their own kind
        ("max", np.bool_, 2, np.bool_),
        ("any", np.bool_, 2, np.bool_),
        ("argmax", np.intp, 2**63, np.intp),
        ("len", np.intp, 1.5, np.intp),
    ],
    ids=lambda value: str(getattr(value, "__name__", value)),
)
def test_widen_for_fill(func, dtype, fill_value, widened):
    """Without a dtype of the caller, the dtype derived from the values is
    widened to hold the fill as well - a fill is never cut: the policy of the package,
    which the reference does not copy."""
    assert widen_for_fill(func, np.dtype(dtype), fill_value) == np.dtype(widened)
