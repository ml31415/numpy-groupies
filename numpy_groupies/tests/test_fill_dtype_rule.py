"""The fill and dtype rules of ``docs/conventions.md``, measured against the group loop.

Every call sits in one list: refused (every backend refuses as the loop does, in its words) or
answered (every backend answers alike). Words of a refusal are pinned in ``test_validation``.
"""

from decimal import Decimal
from fractions import Fraction
from functools import partial

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
    GROUP_IDX,
    assert_equal_by_parts,
    assert_refuses_alike,
    assert_requested_dtype,
    assert_result_dtype,
    assert_same_result,
    deselect_when,
    is_numba,
    is_numpy_dtype_for_purepy,
    is_purepy,
    not_purepy,
    row,
)

INTS = np.array([1, 2, 3])
INTS8 = INTS.astype(np.int8)
UINTS8 = INTS.astype(np.uint8)
UINTS64 = INTS.astype(np.uint64)
BOOLS = np.array([True, False, True])
FLOATS = np.array([1.0, 2.0, 3.0])
FLOATS16 = FLOATS.astype(np.float16)
FLOATS32 = FLOATS.astype(np.float32)
NAN_AMONG_FLOATS32 = np.array([np.nan, 1.5, 3.0], dtype=np.float32)
COMPLEX = FLOATS.astype(np.complex128)
DATES = INTS.astype("M8[D]")
DURATIONS = INTS.astype("m8[s]")
# a fill of a finer unit that the unit of DURATIONS holds
SEVEN_SECONDS_IN_MS = np.timedelta64(7000, "ms")
STRINGS = np.array(["a", "bb", "c"])
NEGATIVE = np.array([0, -1, 2])
# exact in float64, with running means of halves float32 does not hold
MOMENTS_OF_HALVES = 2.0**23 + np.array([0.0, 1.0, 2.0, 9.0])
MOMENTS_OF_HALVES32 = MOMENTS_OF_HALVES.astype(np.float32)
# one group of their four rows
ROWS_4 = np.zeros(4, dtype=int)
# a group of each of their three rows
ONE_ROW_PER_GROUP = np.array([0, 1, 2])
# and a row skipped after them, or before them
ROWS_4_SKIP_1 = np.array([0, 0, 0, 0, -1])
SKIP_1_ROWS_4 = np.array([-1, 0, 0, 0, 0])
# values float32 does not tell apart, with results exact in float64: a narrower float or complex dtype
# asked for is computed in the derived dtype and rounded once
NOT_IN_FLOAT32 = np.array([2.0**24 + 1, -(2.0**24), 3.0, 5.0])
# and a fifth value, of a row skipped by the labels ROWS_4_SKIP_1
NOT_IN_FLOAT32_AND_7 = np.append(NOT_IN_FLOAT32, 7.0)
SPREAD_NOT_IN_FLOAT32 = 2.0**24 + np.array([1.0, 3.0, 5.0, 7.0])
# integers beyond 2**53 that float32 rounds to another float through float64 than at once, a value and a sum of two
# (labels ``[0, 1, 1]``): an integer result asked for in a narrower float or complex dtype is rounded twice
ROUNDED_TWICE = np.array([2**60 + 2**36 + 1, 2**60, 2**36 + 1])
# and float16 does not tell apart
NOT_IN_FLOAT16 = np.array([2.0**11 + 1, -(2.0**11), 3.0, 5.0], dtype=np.float32)
NOT_IN_FLOAT16_AND_7 = np.append(NOT_IN_FLOAT16, 7)
# float16 values whose squared deviations sum beyond float16, where their variance does not
SPREAD_OF_SQUARES_BEYOND_FLOAT16 = np.array([200.0, -200.0, 200.0, -200.0], dtype=np.float16)
# integers whose squares int64 does not hold, where a float dtype asked for does
SQUARES_BEYOND_INT64 = np.array([2**40, 3, 2**40 + 1])
# labels far beyond the rows of a call, whose groups the memory does not hold (or, along an axis, those of every
# column), for a result per row, which has no cell per group; a call is told by these very arrays
# (``_is_numba_sparse_call``), which ``_calls`` hands on as they are
SPARSE_LABELS = np.array([0, 2**62, 1])
SPARSE_LABELS_ALONG_AXIS = np.array([0, 2**40, 1])
# the rows of one group beyond what a narrow integer dtype holds: their
# positions, their count, their sums
ROWS_300 = np.zeros(300, dtype=int)
# and of every column of two slices of 100 values
ROWS_100 = np.zeros(100, dtype=int)
TWO_SLICES_OF_100 = np.arange(200).reshape(2, 100)
# integers float64 does not tell apart, whose moments it would compute as those of equal values
CLOSE_BEYOND_2_53 = 2**62 + np.array([0, 1, 3, 7])
# and the smallest int64 before them, of a skipped row (SKIP_1_ROWS_4)
MIN_AND_CLOSE_BEYOND_2_53 = np.append(np.iinfo(np.int64).min, CLOSE_BEYOND_2_53)
CLOSE_BEYOND_2_53_UNSIGNED = CLOSE_BEYOND_2_53.astype(np.uint64)
# one uint64 beyond 2**53, the limit itself in float64
JUST_BEYOND_2_53_UNSIGNED = np.array([2**53 + 1], dtype=np.uint64)
# the ends of int64 and of uint64: their deviations from one another int64 does not hold
SPAN_BEYOND_INT64 = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max])
# the two ends in slices of their own, each slice beside a zero
SPAN_BEYOND_INT64_BY_SLICES = np.array([[SPAN_BEYOND_INT64[0], 0], [0, SPAN_BEYOND_INT64[1]]])
SPAN_BEYOND_INT64_UNSIGNED = np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64)


# every function of an answer of the values or of their sums, with the labels
# and the arguments it fills under: a group without values, the places of a
# group with fewer than k values, a skipped row of an answer per row (but of the sort, which takes no fill)
_FILLING = [
    *[
        (func, GROUP_IDX, {})
        for func in ("sum", "prod", "first", "last", "min", "max", "mode", "sumofsquares")
        + ("nansum", "nanprod", "nanfirst", "nanlast", "nanmin", "nanmax", "nansumofsquares")
    ],
    ("topk", GROUP_IDX, {"k": 2}),
    *[
        (func, NEGATIVE, {"skip_negative_idx": True})
        for func in ("cumsum", "cumprod", "cummax", "cummin") + ("nancumsum", "nancumprod", "nancummax", "nancummin")
    ],
]
# the ones that hand out no value, and answer a number of flags as well
_COMPUTING = frozenset(
    {"sum", "prod", "sumofsquares", "nansum", "nanprod", "nansumofsquares"}
    | {"cumsum", "cumprod", "nancumsum", "nancumprod"}
)
# a sequence of sizes whose cells the memory does not hold
_SIZE_BEYOND_THE_MEMORY = (2**30, 2**30)


# the callables of the caller the rows below hand over, by name
def _first_value(values):
    return values[0]


def _last_value(values):
    return values[-1]


def _largest_value(values):
    return values.max()


def _count_values(values):
    return len(values)


def _count_as_string(values):
    return str(len(values))


def _has_more_than_one_value(values):
    return len(values) > 1


def _first_value_or_one(values):
    return values[0] if len(values) > 1 else 1


def _first_value_or_a_day(values):
    return values[0] if len(values) > 1 else np.timedelta64(1, "D")


def _first_value_or_it_in_seconds(values):
    return values[0] if len(values) > 1 else values[0].astype("M8[s]")


def _date_of_first_duration(values):
    return np.datetime64(0, "s") + values[0]


# the functions of a position and of a count, by name and as the callable of numpy or python that names them
_POSITION_AND_COUNT_FUNCS = (
    *("argmin", "argmax", "nanargmin", "nanargmax", np.argmax),
    *("len", "nanlen", "nunique", "nannunique", len),
)
# the fill of a position and of a count is a whole number, of any type: a 0-d array is the scalar it holds, a
# whole float and a complex number without an imaginary part are whole numbers
_WHOLE_FILLS = (5, np.int32(5), np.uint8(5), -1, True, np.bool_(True), np.array(5), 5.0, np.float32(2), 5 + 0j)
# and no other: a fraction, a nan, an infinity, which is beyond every integer, a complex number, a string, a
# sequence, a fraction of python, a duration (refused by the rules of its kind)
_NOT_WHOLE_FILLS = (np.nan, 1.5, np.inf, 5 + 1j, "x", [1], (1,), np.array([1]), Fraction(5), np.timedelta64(5, "s"))
# the functions of a position and of a count that meet every one of these fills: a position and a count, by name
# and as a callable
_POSITION_AND_COUNT_FUNCS_OF_EVERY_FILL = ("argmax", np.argmax, "nanlen", len)
# and the others, which ask the same rule and meet one fill each
_POSITION_AND_COUNT_FUNCS_OF_ONE_FILL = ("argmin", "nanargmin", "nanargmax", "len", "nunique", "nannunique")

# a whole number is taken as the fill of a position or a count of numbers: the result is one of integers whatever
# the fill, a flag fill included
_WHOLE_POSITION_FILLS_OF_NUMBERS = [
    row(FLOATS, func, fill_value=fill_value) for func in _POSITION_AND_COUNT_FUNCS for fill_value in _WHOLE_FILLS
]

# and of dates, whose positions and counts are integers as well
_WHOLE_POSITION_FILLS_OF_DATES = [
    row(DATES, func, fill_value=fill_value) for func in _POSITION_AND_COUNT_FUNCS for fill_value in _WHOLE_FILLS
]

# a fill of a position or a count of numbers that is no whole number is refused
_NOT_WHOLE_POSITION_FILLS_OF_NUMBERS = [
    row(FLOATS, func, fill_value=fill_value)
    for func in _POSITION_AND_COUNT_FUNCS_OF_EVERY_FILL
    for fill_value in _NOT_WHOLE_FILLS
]

# and of dates alike
_NOT_WHOLE_POSITION_FILLS_OF_DATES = [
    row(DATES, func, fill_value=fill_value)
    for func in _POSITION_AND_COUNT_FUNCS_OF_EVERY_FILL
    for fill_value in _NOT_WHOLE_FILLS
]

# the other functions of a position or a count refuse a fraction as well
_NOT_WHOLE_POSITION_FILL_OF_THE_OTHER_FUNCS = [
    row(FLOATS, func, fill_value=1.5) for func in _POSITION_AND_COUNT_FUNCS_OF_ONE_FILL
]

# the refused fills of a position or a count, which pure python refuses before it looks at the values
_REFUSED_POSITION_FILLS = [
    *_NOT_WHOLE_POSITION_FILLS_OF_NUMBERS,
    *_NOT_WHOLE_POSITION_FILLS_OF_DATES,
    *_NOT_WHOLE_POSITION_FILL_OF_THE_OTHER_FUNCS,
]

# the functions a date or a duration as the fill of numbers is tried with: values, sums, counts and positions
_FUNCS_OF_TEMPORAL_FILLS_OF_NUMBERS = ("min", "max", "sum", "mean", "len", "nunique", "argmin")

# a date is no number: numpy casts it into the seconds since the epoch, and a compiled kernel refuses it with a
# TypingError, which is no TypeError
_DATE_FILLS_OF_NUMBERS = [
    row(values, func, fill_value=np.datetime64("2000-01-01", "s"))
    for values in (INTS, FLOATS)
    for func in _FUNCS_OF_TEMPORAL_FILLS_OF_NUMBERS
]

# nor is a duration, which numpy casts into its ticks: five seconds into 5
_DURATION_FILLS_OF_NUMBERS = [
    row(values, func, fill_value=np.timedelta64(5, "s"))
    for values in (INTS, FLOATS)
    for func in _FUNCS_OF_TEMPORAL_FILLS_OF_NUMBERS
]

# the sort and the array take no fill: a fill of them but their default and its placeholder is refused - a number
# among numbers, a longer string among strings, anything among strings, None
_FILLS_TAKEN_BY_NONE = [
    row(INTS, "sort", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=1.5),
    row(STRINGS, "sort", group_idx=NEGATIVE, skip_negative_idx=True, fill_value="long string"),
    row(STRINGS, "sort", fill_value=5),
    *(row(FLOATS, "array", fill_value=fill_value) for fill_value in (None, -1, np.nan, [1.0])),
]

# a sequence is no fill of a result of strings, an empty one neither, as of a result of numbers
_EMPTY_SEQUENCE_FILLS_OF_STRINGS = [
    row(["a", "bb", "c"], func, fill_value=fill) for func in ("first", "mode") for fill in ([], ())
]

# a fill of another type than the dtype asked for, or out of its range; a dtype in another spelling is named as
# numpy names it
_FILLS_OF_ANOTHER_TYPE_THAN_THE_DTYPE = [
    row(INTS, "sum", fill_value=1.5, dtype=np.int64),
    row(INTS, "sum", fill_value=1.5, dtype=int),
    row(INTS, "sum", fill_value=300, dtype=np.int8),
    row(INTS, "sum", fill_value=-1, dtype=np.uint8),
    row(INTS, "nansum", fill_value=300, dtype=np.int8),
    row(INTS, "sum", fill_value=300, dtype="i1"),
    row(INTS, "sum", fill_value=1j, dtype="f4"),
]

# None is the fill of no result
_NONE_AS_THE_FILL = [row(INTS, func, fill_value=None) for func in ("sum", "mean", "all", "len", "argmax", "min")]

# a group holds one value, and a sequence names one per place; so does every empty place of a topk: no fill per
# column, none per cell, no fraction cut among integers
_SEQUENCES_AS_THE_FILL = [
    row(INTS, "sum", fill_value=[1, 2]),
    row(INTS, "topk", k=2, fill_value=[1, 2]),
    row(INTS, "topk", k=2, fill_value=(7,)),
    row(INTS, "topk", k=2, fill_value=np.array([[1, 2], [3, 4], [5, 6]])),
    row(INTS, "topk", k=2, fill_value=[1.5, 2]),
    row(INTS, "topk", k=5, fill_value=[1, 2]),
]

# nor of floats: a complex fill of a float dtype, a string, bytes
_FILLS_OF_ANOTHER_TYPE_THAN_FLOATS = [
    row(FLOATS, "mean", fill_value=1j, dtype=np.float32),
    row(FLOATS, "max", fill_value="x"),
    row(FLOATS, "max", fill_value=b"1.5"),
    row(FLOATS, "sum", fill_value=5 + 1j),
]

# a number is decided by its value: no whole number among integers asked for (nor as the fill of a position or a
# count: _REFUSED_POSITION_FILLS)
_FRACTIONS_AMONG_INTEGERS = [
    row(INTS, "max", fill_value=3.5, dtype=np.int64),
    row(INTS, "first", fill_value=3.5 + 0j, dtype=np.int8),
]

# a float answer takes no integer dtype: of float or complex values in any function
_FLOAT_RESULTS_IN_AN_INTEGER_DTYPE = [
    row(FLOATS, "sum", dtype=np.int64),
    row(FLOATS, "max", dtype=int),
    row(FLOATS, "max", dtype=np.uint8),
    row(FLOATS, "cumsum", dtype=np.int32),
    row(FLOATS, "mean", dtype=np.int64),
    row(COMPLEX, "prod", dtype=np.int64),
    row(COMPLEX, "var", dtype=np.int64),
]

# a complex answer takes no real dtype, which would drop its imaginary part
_COMPLEX_RESULTS_IN_A_REAL_DTYPE = [
    row(COMPLEX, "sum", dtype=float),
    row(COMPLEX, "cumsum", dtype=np.float32),
]

# a duration of the generic unit has no hash: a sequence of numbers asked
# for in a narrower dtype is refused without the memo of the narrowing
_GENERIC_DURATION_FILL_OF_A_LIST = [
    row(INTS.tolist(), "sum", fill_value=INTS.astype("m8")[0], dtype=np.int8),
]

# a function that answers a float of integers or of flags takes no integer dtype
_FLOAT_RESULTS_OF_INTEGERS_IN_AN_INTEGER_DTYPE = [
    row(INTS, "mean", dtype=np.int64),
    row(INTS, "median", dtype=int),
    row(INTS, "quantile", q=0.3, method="lower", dtype=np.int64),
    row(INTS, "nanpercentile", q=30, method="nearest", dtype=np.int64),
    row(INTS, "std", dtype=np.uint8),
    row(INTS, "trapezoid", dtype=np.int64),
    row(INTS, "skew", dtype=np.int32),
    row(BOOLS, "nanmean", dtype=np.int8),
    row(BOOLS, "var", dtype=np.int64),
]

# an answer a narrower integer dtype cannot hold: computed in the
# derived dtype, its range checked - never wrapped
_RESULTS_A_NARROWER_INTEGER_DTYPE_DOES_NOT_HOLD = [
    row(INTS * 100, "sum", dtype=np.int8),
    row(INTS * 100, "cumsum", dtype=np.int8),
    row(INTS * 100, "max", dtype=np.int8, fill_value=7),
    row(INTS * 100, "nanmax", dtype=np.uint8),
    row(INTS * 100, "prod", dtype=np.int8),
    row(-INTS, "sum", dtype=np.uint8),
    row(-INTS, "min", dtype=np.uint64),
    row(INTS.astype(np.int8) * -1, "last", dtype=np.uint8),
    row(np.array([1, 2**63, 3], dtype=np.uint64), "max", dtype=np.int64, fill_value=-1),
    row(np.arange(300), "len", group_idx=ROWS_300, dtype=np.int8),
    row(np.arange(300), "argmax", group_idx=ROWS_300, dtype=np.int8),
    row(np.arange(300), "nannunique", group_idx=ROWS_300, dtype=np.uint8),
    row(np.arange(300), "sum", group_idx=ROWS_300, dtype=np.int16),
    # (the positions and the counts of dates and durations alike)
    row(np.arange(300).astype("M8[D]"), "len", group_idx=ROWS_300, dtype=np.int8),
    row(np.arange(300).astype("M8[D]"), "nanargmax", group_idx=ROWS_300, dtype=np.int8),
]

# a finite fill beyond the range of a float dtype: the one of the caller
# refuses it - beyond the widest float no dtype holds it
_FINITE_FILLS_BEYOND_A_FLOAT_DTYPE = [
    row(FLOATS, "first", fill_value=1e300, dtype=np.float32),
    row(FLOATS, "mean", fill_value=-1e39, dtype="f4"),
    row(FLOATS, "max", fill_value=1e5, dtype=np.float16),
    row(FLOATS, "sum", fill_value=1e300j, dtype=np.complex64),
    row(FLOATS, "first", fill_value=2**1100),
    row(FLOATS, "mean", fill_value=-65520.0, dtype=np.float16),
    row(INTS, "sum", fill_value=2**1100),
    row(INTS, "mode", fill_value=-(2**1100)),
]

# sort, topk and array take no dtype, the one of the values neither, object neither
_DTYPES_OF_SORT_TOPK_AND_ARRAY = [
    row(INTS, "sort", dtype=np.float32),
    row(INTS, "sort", dtype=np.int64),
    row(INTS, "topk", k=1, dtype=np.float32),
    row(INTS, "topk", dtype=np.int64, fill_value=1.5),
    row(INTS, "array", dtype=np.float64),
    row(INTS, "array", dtype=np.int64),
    row(FLOATS, "sort", dtype=object),
    row(FLOATS, "array", dtype=object),
    row(DATES, "sort", dtype=np.int64),
    row(DATES, "topk", dtype="M8[D]"),
    row(DATES, "array", dtype="M8[D]"),
    row(DATES, "topk", dtype="O"),
    row(DATES, "array", dtype="O"),
    row(STRINGS, "sort", dtype="U5"),
    row(STRINGS, "array", dtype="U5"),
]

# an object answer is a callable's alone
_OBJECT_RESULTS = [
    *[
        row(values, func, dtype=dtype)
        for func in ("sum", "max", "first", "mode", "mean", "argmax", "len", "any", "cumsum")
        for values in (INTS, FLOATS)
        for dtype in (object, "O")
    ],
    row(DATES, "max", dtype=object),
    row(DATES, "nanlen", dtype=object),
    row(STRINGS, "first", dtype=object),
]

# the dtype against the kind of the answer
_DTYPES_OF_ANOTHER_KIND_THAN_THE_RESULT = [
    row(INTS, "argmax", dtype=np.uint8),
    row(INTS, "argmax", dtype=np.float64),
    row(INTS, "nanargmin", dtype="m8[s]"),
    row(INTS, "len", dtype="m8[s]"),
    row(INTS, "nunique", dtype=np.float64),
    row(INTS, "nanlen", dtype=np.float32),
    row(INTS, "any", dtype=np.int64),
    row(INTS, "nanany", dtype=np.int8),
    row(INTS, "sum", dtype=bool),
    row(INTS, "sum", dtype="U3"),
    row(INTS, "sum", dtype="M8[D]"),
    row(FLOATS, "max", dtype="m8[s]"),
]

# bool holds flags handed out, not numbers handed out (also of a list, of no dtype before it is read), dates
# handed out keep their dtype (of a list as well), and no result of flags that is no flag; sort, topk and array
# take no dtype
_DTYPES_OF_FLAGS = [
    row(INTS, "first", dtype=bool),
    row(INTS, "nancummax", dtype=bool),
    row(FLOATS, "mode", dtype=bool),
    row([1, 2, 3], "max", dtype=bool),
    row(DATES, "max", dtype=bool),
    row(list(DURATIONS), "first", dtype=bool),
    row(BOOLS, "cumsum", dtype=bool),
    row(BOOLS, "mean", dtype=bool),
    row(BOOLS, "argmax", dtype=bool),
    row(BOOLS, "sort", dtype=bool),
    row(BOOLS, "topk", dtype=bool),
    row(BOOLS, "array", dtype=bool),
]

# the fill of a flag
_FILLS_OF_A_FLAG = [
    row(INTS, "any", fill_value=2.0),
    row(INTS, "allnan", fill_value=0.5),
    row(INTS, "any", fill_value=-1),
    row(INTS, "nanall", fill_value=2),
    row(INTS, "all", fill_value=0.5, dtype=bool),
]

# dates and durations
_DTYPES_AND_FILLS_OF_DATES_AND_DURATIONS = [
    row(DATES, "argmax", dtype=np.uint8),
    row(DATES, "len", dtype="M8[D]"),
    row(DATES, "max", fill_value=1.5, dtype=np.int64),
    row(DATES, "max", fill_value=np.timedelta64(5, "s")),
    row(DATES, "any", fill_value=2.0),
    # a date is no flag, and no sequence one value
    row(DATES, "anynan", fill_value=np.datetime64(1, "s")),
    # an answer of dates keeps their dtype: no ticks, no other unit
    row(DATES, "last", dtype=np.int64),
    row(DATES, "mean", dtype=np.float64),
    row(DATES, "first", fill_value=7, dtype="M8[s]"),
    row(DURATIONS, "max", dtype="M8[s]"),
    row(DURATIONS, "argmax", fill_value=np.timedelta64(5, "s")),
    row(DURATIONS, "max", dtype=np.int64),
    # a fill the unit of the values holds no whole number of ticks of,
    # which their unit would cut
    row(DURATIONS, "sum", fill_value=np.timedelta64(1500, "ms")),
    row(DATES, "max", fill_value=np.datetime64(36, "h")),
]

# a date or a duration is no complex number, and no position or count whatever the values
_TEMPORAL_FILLS_OF_COMPLEX_NUMBERS_AND_STRINGS = [
    row(COMPLEX, "sum", fill_value=np.datetime64(7, "D")),
    row(COMPLEX, "len", fill_value=np.timedelta64(7, "s")),
    row(STRINGS, "len", fill_value=np.datetime64(7, "D")),
    row(STRINGS, "nanargmax", fill_value=np.timedelta64(7, "s")),
]

# a fill whose tick in the unit of the values is beyond int64, refused
# before numpy casts it: numpy before 2.5 wraps a duration silently, every
# numpy a date of months
_FILLS_OF_TICKS_BEYOND_INT64 = [
    row(DURATIONS.astype("m8[ns]"), "max", fill_value=np.timedelta64(2**62, "s")),
    row(DATES.astype("M8[ns]"), "max", fill_value=np.datetime64(2**40, "M")),
    row(DATES.astype("M8[ns]"), "max", fill_value=np.datetime64(-(2**40), "M")),
]

# a fill near the lower end of int64, inside the range of the seconds but no whole second: lossy,
# not out of range, where numpy's cast back overflows
_LOSSY_FILL_NEAR_THE_END_OF_INT64 = [
    row(DURATIONS, "max", fill_value=np.timedelta64(-(2**63) + 1, "ms")),
]

# byte strings are no values: they are decoded into strings first
_BYTE_STRINGS = [
    row(np.array([b"a", b"bb", b"c"]), "topk", k=2),
    row(np.array([b"a", b"bb", b"c"]), "first"),
]

# strings are counted, ordered and handed out, nothing is computed of them
_ARITHMETIC_OF_STRINGS = [
    row(STRINGS, "sum"),
    row(STRINGS, "anynan"),
]

# a tick beyond int64, which the ticks of dates and durations widen for
# no fill
_FILLS_BEYOND_INT64_OF_DATES = [
    row(DATES, "topk", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=-(2**70)),
    row(DATES, "max", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=2**63),
    # and a position or a count beyond intp
    row(DATES, "argmax", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=2**63),
    row(DATES, "len", fill_value=2**63),
]

# strings: handed out in a dtype of strings as wide as they are
_STRINGS_IN_ANOTHER_DTYPE = [
    row(STRINGS, "first", fill_value=0),
    row(STRINGS, "first", dtype="U1"),
    row(STRINGS, "first", dtype=np.float64),
    row(STRINGS, "len", dtype="U5"),
]

# a call wrong twice: the fill, the dtype and the arguments of the
# function come before the input
_CALLS_WRONG_TWICE = [
    row(FLOATS[:2], "argmax", fill_value=2.5),
    row(FLOATS[:2], "len", fill_value=2.5),
    row(FLOATS[:2], "sum", fill_value=np.datetime64(1, "D")),
    row(FLOATS[:2], "any", dtype=np.int64),
    row(FLOATS[:2], "quantile", q=2),
    row(FLOATS[:2], "nanpercentile", q=200),
    row(FLOATS[:2], "topk", k=-1),
    row(FLOATS[:2], "argmax", fill_value=2.5, skip_negative_idx=True),
    row(FLOATS[:2], np.ptp, fill_value=1.5, dtype=np.int64),
    row(FLOATS[:2], _largest_value, fill_value=1.5, dtype=np.int64),
    row(FLOATS[:2], "array", fill_value=1.5, dtype=np.int64),
    # the input alone
    row(FLOATS[:2], "sum"),
    row(FLOATS, "argmax", group_idx=NEGATIVE, fill_value=2.5),
    row(FLOATS, "quantile", group_idx=NEGATIVE, method="cubic"),
    row(FLOATS, "sum", group_idx=NEGATIVE),
    row(INTS, "sum", group_idx=NEGATIVE, fill_value=300, dtype=np.int8),
    row(INTS, _largest_value, group_idx=NEGATIVE, fill_value=1.5, dtype=np.int8, skip_negative_idx=True),
    row(FLOATS, "argmax", group_idx=np.array([0, 1, 5]), fill_value=2.5, size=3),
    row(FLOATS, "sum", group_idx=np.array([0, 1, 5]), size=3),
    row(np.array([], dtype=float), "argmax", group_idx=np.array([], dtype=int), fill_value=2.5),
    row(FLOATS, "argmax", group_idx=np.array([[0, -1, 1], [0, 0, 1]]), fill_value=2.5, size=(2, 2)),
]

# a list numpy reads as objects is read with the input, after the fill: a wrong fill is refused first; an
# object array is refused by its dtype first
_LISTS_READ_AS_OBJECTS = [
    row([Decimal(1), 2.0, 3.0], "len", fill_value=2.5),
    row([Decimal(1), 2.0, 3.0], "argmax", fill_value=2.5),
    row(np.array([Decimal(1), 2.0, 3.0], dtype=object), "len", fill_value=2.5),
]

# a list of values has no dtype before its validation: the kind of a fill
# is asked after its length
_LISTS_OF_NO_DTYPE = [
    row([1.0, 2.0], "argmax", fill_value=2.5),
    row([1.0, 2.0], "sum", fill_value=np.datetime64(1, "D")),
    row([1.0, 2.0, 3.0], "sum", fill_value=np.datetime64(1, "D")),
    row([1.0, 2.0, 3.0], "argmax", fill_value=np.datetime64(1, "D")),
]

# a result of strings holds strings alone, of a named function and of a callable of the caller alike: none
# cut to a narrower dtype of strings asked for, held as bytes or read as numbers, no number beside them, and no
# date or duration as their fill
_RESULTS_OF_STRINGS = [
    row(["a", "bb", "c"], "first", dtype="U1"),
    row(["a", "bb", "c"], "first", fill_value=np.datetime64(1, "D")),
    row(["a", "bb", "c"], "first", fill_value=np.timedelta64(1, "s")),
    row(["a", "bb", "c"], _last_value, dtype="U1"),
    row(["a", "bb", "c"], _last_value, dtype="S2"),
    row(["a", "bb", "c"], _count_as_string, dtype=int),
    row(["a", "bb", "c"], _first_value, fill_value=0),
    row(["a", "bb", "c"], _first_value_or_one),
    row(["a", "bb", "c"], _first_value_or_one, dtype="U5"),
]

# a result of dates or durations holds dates or durations of one unit alone, of a callable of the caller as of
# first of them: a fill that names none, a fill of another unit it does not hold, a fill of the other kind; a
# number (also in a dtype of dates asked for), a duration or a date of another unit beside dates, a number
# beside durations
_RESULTS_OF_DATES_OR_DURATIONS = [
    row(DATES, _first_value, fill_value=1.5),
    row(DATES, _first_value, fill_value=np.datetime64(36, "h")),
    row(DATES, _first_value_or_one),
    row(DATES, _first_value_or_one, dtype="M8[D]"),
    row(DATES, _first_value_or_a_day),
    row(DATES, _first_value_or_it_in_seconds),
    row(DURATIONS, _date_of_first_duration, fill_value=np.timedelta64(1, "s")),
    # the results decide the kind of the fill, not the values: a duration fill of numbers made of durations
    row(DURATIONS, _count_values, fill_value=np.timedelta64(1, "s")),
    row(DURATIONS, _first_value_or_one),
]

# a dtype asked for of a callable of the caller is one of the kind of its results, as of first of them: numbers
# take no string, date or duration (of a function compiled with numba as well) and no bool, dates no number,
# string, duration or date of another unit
_DTYPES_OF_CALLABLES = [
    row(INTS, _count_values, dtype="U5"),
    row(INTS, nb.njit(_count_values), dtype="U5"),
    row(INTS, _count_values, dtype="M8[D]"),
    row(INTS, _count_values, dtype=bool),
    row(DATES, _last_value, dtype=float),
    row(DATES, _last_value, dtype="U30"),
    row(DATES, _last_value, dtype="m8[D]"),
    row(DATES, _last_value, dtype="M8[s]"),
]

# floats take no integer dtype, complex numbers no integer and no real one, and an integer dtype holds every
# integer result (numba narrows int64 results into int8 after its loop, and hands uint64 to numpy)
_NUMBER_DTYPES_OF_CALLABLES = [
    row(FLOATS, _last_value, dtype=int),
    row(COMPLEX, _last_value, dtype=int),
    row(COMPLEX, _last_value, dtype=float),
    row(INTS * 100, _last_value, dtype=np.int8),
    row(-INTS, _last_value, dtype=np.uint64),
]

# an answer larger than the memory of the machine, refused before it is
# allocated: of a label, of a size, of the rows of k of a topk, of a label
# of uint64 beyond int64 (the compiled count of numba sees it before any cast)
_RESULTS_BEYOND_THE_MEMORY = [
    row(FLOATS[:2], "sum", group_idx=np.array([0, 2**50])),
    row(FLOATS[:2], "mean", group_idx=np.array([0, 2**50])),
    row(FLOATS[:2], "sum", group_idx=np.array([0, 1]), size=2**50),
    row(FLOATS[:2], "topk", group_idx=np.array([0, 2**20]), k=2**30),
    row(FLOATS[:2], "sum", group_idx=np.array([0, 2**63], dtype=np.uint64)),
    # a label beyond a size that is beyond the memory: the label is the complaint
    row(FLOATS[:2], "sum", group_idx=np.array([0, 2**51]), size=2**50),
    # of a callable of the caller, whose groups are collected before it answers
    row(FLOATS[:2], _largest_value, group_idx=np.array([0, 2**50])),
]

# a fill of the caller the answers of a callable do not hold, known after it has run: a complex fill of
# integers, a nan among flags
_FILLS_A_CALLABLE_DOES_NOT_HOLD = [
    row(INTS, _first_value, fill_value=1j),
    row(INTS, _has_more_than_one_value, fill_value=np.nan),
    # no group has a value and the callable refuses none: a float result holds no complex fill
    row(FLOATS[:0], _first_value, group_idx=GROUP_IDX[:0], fill_value=1j, size=2),
]

# an answer beyond the memory of labels of two dimensions with no column, by their size
_SIZE_OF_LABELS_WITHOUT_COLUMNS = [
    row(FLOATS[:0], "sum", group_idx=np.empty((2, 0), dtype=int), size=_SIZE_BEYOND_THE_MEMORY),
]

# labels of two dimensions with no row name no dimension of the result
_LABELS_WITHOUT_ROWS = [
    row(FLOATS[:0], "sum", group_idx=np.empty((0, 0), dtype=int), size=()),
    row(FLOATS[:0], "sum", group_idx=np.empty((0, 0), dtype=int)),
    row(FLOATS, "sum", group_idx=np.empty((0, 3), dtype=int)),
]

# a size counts groups, as a shape of numpy: a float is none, also a whole one, and neither is a flag
_SIZES_THAT_COUNT_NO_GROUPS = [
    row(FLOATS, "sum", size=3.0),
    row(FLOATS, "cumsum", size=3.0),
    row(FLOATS, _first_value, size=3.0),
    row(FLOATS, "sum", size=np.float64(3)),
    row(FLOATS, "sum", size=np.array(3.0)),
    row(FLOATS, "sum", size=True),
    row(DATES, "max", size=3.0),
    # before the labels and before what the function asks of the values
    row(FLOATS, "sum", group_idx=GROUP_IDX.astype(float), size=3.0),
    row(np.array([b"a", b"bb", b"c"]), "first", size=3.0),
    row(STRINGS, "sum", size=3.0),
    row(FLOATS[:2], "sum", group_idx=np.array([[0, 1], [0, 1]]), size=(3.0, 2)),
    row(FLOATS[:2], "sum", group_idx=np.array([[0, 1], [0, 1]]), size=(np.float32(3), 2)),
    row(FLOATS[:2], "sum", group_idx=np.array([[0, 1], [0, 1]]), size=(2, True)),
]

# the spreads of integers whose deviations int64 would not hold: the span of the values of the call, also where
# those of every group are narrower
_SPANS_BEYOND_INT64 = [
    row(SPAN_BEYOND_INT64, "var", group_idx=np.array([0, 1])),
    row(SPAN_BEYOND_INT64, "nanstd", group_idx=np.array([0, 1])),
    row(SPAN_BEYOND_INT64_UNSIGNED, "std", group_idx=np.array([0, 1])),
]

# a dtype of a non-native byte order, of a named function and of a callable of the caller alike
_DTYPES_OF_ANOTHER_BYTE_ORDER = [
    row(INTS, "sum", dtype=">f8"),
    row(INTS, _first_value, dtype=">f8"),
    row(INTS, "argmax", dtype=np.dtype(">i4")),
    row(DATES, "max", dtype=">M8[D]"),
    row(STRINGS, "first", dtype=">U5"),
]

# the calls of the sweep the reference refuses - labels, values and keywords,
# nothing about the refusal: the reference says what it is
_REFUSED_CALLS = [
    *_FILLS_OF_ANOTHER_TYPE_THAN_THE_DTYPE,
    *_NONE_AS_THE_FILL,
    *_SEQUENCES_AS_THE_FILL,
    *_FILLS_OF_ANOTHER_TYPE_THAN_FLOATS,
    *_FRACTIONS_AMONG_INTEGERS,
    *_REFUSED_POSITION_FILLS,
    *_FLOAT_RESULTS_IN_AN_INTEGER_DTYPE,
    *_COMPLEX_RESULTS_IN_A_REAL_DTYPE,
    *_GENERIC_DURATION_FILL_OF_A_LIST,
    *_FLOAT_RESULTS_OF_INTEGERS_IN_AN_INTEGER_DTYPE,
    *_RESULTS_A_NARROWER_INTEGER_DTYPE_DOES_NOT_HOLD,
    *_FINITE_FILLS_BEYOND_A_FLOAT_DTYPE,
    *_DTYPES_OF_SORT_TOPK_AND_ARRAY,
    *_OBJECT_RESULTS,
    *_DTYPES_OF_ANOTHER_KIND_THAN_THE_RESULT,
    *_DTYPES_OF_FLAGS,
    *_FILLS_OF_A_FLAG,
    *_DTYPES_AND_FILLS_OF_DATES_AND_DURATIONS,
    *_DATE_FILLS_OF_NUMBERS,
    *_DURATION_FILLS_OF_NUMBERS,
    *_TEMPORAL_FILLS_OF_COMPLEX_NUMBERS_AND_STRINGS,
    *_FILLS_OF_TICKS_BEYOND_INT64,
    *_LOSSY_FILL_NEAR_THE_END_OF_INT64,
    *_BYTE_STRINGS,
    *_ARITHMETIC_OF_STRINGS,
    *_FILLS_BEYOND_INT64_OF_DATES,
    *_STRINGS_IN_ANOTHER_DTYPE,
    *_CALLS_WRONG_TWICE,
    *_LISTS_READ_AS_OBJECTS,
    *_LISTS_OF_NO_DTYPE,
    *_RESULTS_OF_STRINGS,
    *_EMPTY_SEQUENCE_FILLS_OF_STRINGS,
    *_FILLS_TAKEN_BY_NONE,
    *_RESULTS_OF_DATES_OR_DURATIONS,
    *_DTYPES_OF_CALLABLES,
    *_NUMBER_DTYPES_OF_CALLABLES,
    *_RESULTS_BEYOND_THE_MEMORY,
    *_FILLS_A_CALLABLE_DOES_NOT_HOLD,
    *_SIZE_OF_LABELS_WITHOUT_COLUMNS,
    *_LABELS_WITHOUT_ROWS,
    *_SIZES_THAT_COUNT_NO_GROUPS,
    *_SPANS_BEYOND_INT64,
    *_DTYPES_OF_ANOTHER_BYTE_ORDER,
]

# a fill of the type of the dtype asked for, and in its range
_FILLS_OF_THE_DTYPE = [
    row(INTS, "sum", fill_value=100, dtype=np.int8),
    row(INTS, "sum", fill_value=1, dtype=np.float32),
    row(INTS, "max", fill_value=-128, dtype=np.int8),
    row(FLOATS, "mean", fill_value=1.5, dtype=np.complex128),
]

# a real result asked for in a complex dtype: its fill keeps the imaginary part
_COMPLEX_FILLS_OF_REAL_RESULTS = [
    row(INTS, "sumofsquares", dtype=np.complex128, fill_value=1j),
    row(INTS, "nansumofsquares", dtype=np.complex128, fill_value=np.complex128(1j)),
    row(FLOATS, "var", dtype=np.complex128, fill_value=2 + 1j),
    row(FLOATS, "nanstd", dtype=np.complex128, fill_value=2 + 1j),
    row(FLOATS, "skew", dtype=np.complex128, fill_value=2 + 1j),
    row(FLOATS, "nankurt", dtype=np.complex128, fill_value=2 + 1j),
    row(FLOATS, "max", dtype=np.complex128, fill_value=2 + 1j),
    row(FLOATS, "cummin", group_idx=NEGATIVE, skip_negative_idx=True, dtype=np.complex128, fill_value=2 + 1j),
    # (a nan among the values, and flags: each is cast into the complex dtype before the extreme)
    row(np.array([1.0, np.nan, 3.0]), "nanmin", dtype=np.complex128, fill_value=2 + 1j),
    row(np.array([1.0, np.nan, 3.0]), "nancummax", dtype=np.complex128, fill_value=2 + 1j),
    row(BOOLS, "max", dtype=np.complex128, fill_value=2 + 1j),
    row(BOOLS, "min", dtype=np.complex128, fill_value=2 + 1j),
]

# a real result of real values asked for in a complex dtype is computed in the complex dtype whose parts
# hold them: float64 values that float32 does not tell apart are not rounded first, the result rounded once
_REAL_RESULTS_IN_A_COMPLEX_DTYPE = [
    row(np.array([2.0**24 + 1, 2.0**24 + 3, 5.0]), "var", dtype=np.complex64),
    row(np.array([2.0**24 + 1, 2.0**24 + 3, 5.0]), "nanstd", dtype=np.complex64),
]

# real values in python's complex, pure python's half of the products of real values in a complex dtype
# (_CALLS_COMPUTED_IN_RESULT_DTYPE): real products, the imaginary part of a nan or an infinity 0
_PRODUCTS_IN_PYTHONS_COMPLEX = [
    row(np.array([np.nan, 2.0, np.inf, 2.0]), "prod", group_idx=np.array([0, 0, 1, 1]), dtype=complex),
    row(np.array([np.nan, 2.0, np.inf, 2.0]), "cumprod", group_idx=np.array([0, 0, 1, 1]), dtype=complex),
    row(np.array([np.nan, 2.0, np.inf, 2.0]), "nanprod", group_idx=np.array([0, 0, 1, 1]), dtype=complex),
    row(np.array([np.nan, 2.0, np.inf, 2.0]), "nancumprod", group_idx=np.array([0, 0, 1, 1]), dtype=complex),
]

# the default fill of the dtype asked for, a python type as the dtype
_DEFAULT_FILLS_OF_THE_DTYPE = [
    row(INTS, "first", dtype=np.int16),
    row(INTS, "max", dtype=np.float64),
    row(INTS, "sum", dtype=int),
    row(INTS, "max", dtype=float),
    row(INTS, "sum", dtype=complex),
]

# a number is decided by its value: a whole float among integers
# asked for, a complex number without an imaginary part among real
# values
_NUMBERS_DECIDED_BY_THEIR_VALUE = [
    row(INTS, "sum", fill_value=3.0, dtype=np.int64),
    row(INTS, "max", fill_value=np.float32(-128.0), dtype=np.int8),
    row(INTS, "max", fill_value=3 + 0j),
    row(INTS, "max", fill_value=3.5 + 0j),
    row(INTS, "allnan", fill_value=1.0),
    # (of a skipped row of a result per row, the dtype asked for as a scalar type)
    row(BOOLS, "cumsum", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=1 + 0j, dtype=np.int64),
]

# and a complex number without an imaginary part among floats
_COMPLEX_FILLS_WITHOUT_AN_IMAGINARY_PART_OF_FLOATS = [
    row(FLOATS, "sum", fill_value=5 + 0j),
    row(FLOATS, "first", fill_value=5 - 0j, dtype=np.float32),
]

# a narrower integer dtype holds the answer: computed in the
# derived dtype, its range checked, cast - a fill it holds as well
_RESULTS_A_NARROWER_INTEGER_DTYPE_HOLDS = [
    row(INTS, "sum", dtype=np.int8),
    row(INTS, "cumsum", dtype=np.uint8),
    row(INTS, "max", dtype=np.int8, fill_value=-128),
    row(INTS, "prod", dtype=np.uint16),
    row(INTS, "sumofsquares", dtype=np.int8),
    row(INTS * 40, "max", dtype=np.int8),
    row(INTS * 40, "nancumsum", dtype=np.int16),
    row(INTS.astype(np.int8), "max", dtype=np.uint8, fill_value=200),
    row(UINTS64, "max", dtype=np.int64, fill_value=-1),
    row(UINTS64, "first", dtype=np.int8),
    row(BOOLS, "sum", dtype=np.uint8),
    row(BOOLS, "nancumsum", dtype=np.int8),
    row(np.arange(300) % 100, "argmax", group_idx=ROWS_300, dtype=np.int8),
    row(np.arange(300) % 100, "nunique", group_idx=ROWS_300, dtype=np.int8),
    row(np.arange(300) % 100, "max", group_idx=ROWS_300, dtype=np.int8),
    row(np.ones(300, dtype=np.int8), "sum", group_idx=ROWS_300, dtype=np.int16),
]

# the default fill of an absent group in the derived dtype, not in the type of the default
_DEFAULT_FILLS_IN_THE_DERIVED_DTYPE = [
    row(FLOATS, "sum"),
    row(BOOLS, "first"),
]

# flags handed out in bool, the dtype they have without one, with its default fill and one of the caller
_FLAGS_IN_BOOL = [
    *[
        row(BOOLS, func, group_idx=group_idx, dtype=bool, **fill, **kwargs)
        for func, group_idx, kwargs in _FILLING
        if func not in _COMPUTING and func not in ("sort", "topk")
        for fill in ({}, {"fill_value": True})
    ],
    row([True, False, True], "last", dtype=bool),
]

# the moments of floats in their dtype, as their variance; the squares of unsigned integers in uint64, as
# their sum, which holds the largest fill of uint64
_MOMENTS_OF_FLOATS_IN_THEIR_DTYPE = [
    row(FLOATS32, "skew"),
    row(FLOATS16, "nankurt"),
    row(FLOATS.astype(np.longdouble), "kurt"),
]

# the moments are computed in float64 and rounded once: their running means are halves float32 does not hold
_NARROWER_FLOAT_DTYPES_ROUNDED_ONCE = [
    row(MOMENTS_OF_HALVES, "skew", group_idx=ROWS_4, dtype=np.float32),
    row(MOMENTS_OF_HALVES, "nankurt", group_idx=ROWS_4, dtype=np.float32),
    row(MOMENTS_OF_HALVES, "kurt", group_idx=ROWS_4, dtype=np.complex64),
    row(MOMENTS_OF_HALVES32, "kurt", group_idx=ROWS_4),
    row(MOMENTS_OF_HALVES32, "nanskew", group_idx=ROWS_4),
    *[
        row(NOT_IN_FLOAT32, func, group_idx=ROWS_4, dtype=np.float32)
        for func in ("sum", "nanprod", "mean", "nantrapezoid", "sumofsquares", "cumsum", "nancumprod")
    ],
    row(NOT_IN_FLOAT32.astype(np.int64), "sum", group_idx=ROWS_4, dtype=np.float32),
    row(NOT_IN_FLOAT32.astype(np.int64), "mean", group_idx=ROWS_4, dtype=np.float32),
    row(NOT_IN_FLOAT32.astype(np.int64), "cumsum", group_idx=ROWS_4, dtype=np.float32),
    row(ROUNDED_TWICE, "sum", group_idx=np.array([0, 1, 1]), dtype=np.float32),
    row(ROUNDED_TWICE, "max", group_idx=np.array([0, 1, 1]), dtype=np.float32),
    row(ROUNDED_TWICE, "sum", group_idx=np.array([0, 1, 1]), dtype=np.complex64),
    row(ROUNDED_TWICE, "max", group_idx=np.array([0, 1, 1]), dtype=np.complex64),
    row(SQUARES_BEYOND_INT64, "sumofsquares", dtype=np.float32),
    row(SQUARES_BEYOND_INT64.astype(np.uint64), "nansumofsquares", dtype=np.complex64),
    row(NOT_IN_FLOAT32 * (1 + 1j), "sum", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32 * (1 + 1j), "mean", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32 * (1 + 1j), "cumsum", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32 * (1 + 1j), "sumofsquares", group_idx=ROWS_4, dtype=np.complex64),
]

# real values asked for in complex64: computed in complex128 and rounded once
_REAL_VALUES_IN_COMPLEX64 = [
    row(NOT_IN_FLOAT32, "sum", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32, "mean", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32, "nantrapezoid", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32, "nancumprod", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32, "sumofsquares", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32.astype(np.int64), "nansum", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32.astype(np.int64), "cumsum", group_idx=ROWS_4, dtype=np.complex64),
]

# float32 values asked for in float16, and float16 values, which numba widens to float32 (it has no
# float16): computed in float32 and rounded once
_RESULTS_IN_FLOAT16 = [
    row(NOT_IN_FLOAT16, "sum", group_idx=ROWS_4, dtype=np.float16),
    row(NOT_IN_FLOAT16, "mean", group_idx=ROWS_4, dtype=np.float16),
    row(NOT_IN_FLOAT16.astype(np.float16), "max", group_idx=ROWS_4, dtype=np.float16),
    row(NOT_IN_FLOAT16.astype(np.float16), "trapezoid", group_idx=ROWS_4, dtype=np.float16),
    row(SPREAD_OF_SQUARES_BEYOND_FLOAT16, "var", group_idx=ROWS_4, dtype=np.float16),
    row(SPREAD_OF_SQUARES_BEYOND_FLOAT16, "nanstd", group_idx=ROWS_4, dtype=np.float16),
    # and in their own dtype; pure python computes on python floats, which hold the squares
    row(SPREAD_OF_SQUARES_BEYOND_FLOAT16, "var", group_idx=ROWS_4),
    row(SPREAD_OF_SQUARES_BEYOND_FLOAT16, "std", group_idx=ROWS_4),
]

# a running function in float16 as well, from values of every float dtype and integers, its fill in a skipped
# row; a derived dtype float16 holds (an extreme of int8 values or of flags) is computed in float32
_RUNNING_FUNCTIONS_IN_FLOAT16 = [
    *[
        row(values, "cumsum", group_idx=ROWS_4_SKIP_1, skip_negative_idx=True, dtype=np.float16)
        for values in (NOT_IN_FLOAT16_AND_7.astype(dtype) for dtype in (np.float64, np.float32, np.float16, np.int64))
    ],
    row(NOT_IN_FLOAT16_AND_7, "nancummin", group_idx=ROWS_4_SKIP_1, skip_negative_idx=True, dtype=np.float16),
    row(INTS8, "cummax", group_idx=NEGATIVE, skip_negative_idx=True, dtype=np.float16, fill_value=np.nan),
    row(BOOLS, "max", dtype=np.float16),
    row(SPREAD_NOT_IN_FLOAT32, "var", group_idx=ROWS_4, dtype=np.float32),
    row(SPREAD_NOT_IN_FLOAT32, "nanstd", group_idx=ROWS_4, dtype=np.float32),
    row(SPREAD_NOT_IN_FLOAT32 * (1 + 1j), "var", group_idx=ROWS_4, dtype=np.complex64),
    row(SPREAD_NOT_IN_FLOAT32 * (1 + 1j), "nanstd", group_idx=ROWS_4, dtype=np.complex64),
    row(NOT_IN_FLOAT32_AND_7, "nansum", group_idx=ROWS_4_SKIP_1, skip_negative_idx=True, dtype=np.float32),
    row(NOT_IN_FLOAT32_AND_7, "cumprod", group_idx=ROWS_4_SKIP_1, skip_negative_idx=True, dtype=np.float32),
]

# a dtype of the native byte order spelled out, of no byte order
_DTYPES_OF_THE_NATIVE_BYTE_ORDER = [
    row(INTS, "sum", dtype="=f8"),
    row(INTS, "any", dtype="|b1"),
    row(UINTS8, "sumofsquares"),
    row(UINTS64, "nansumofsquares", fill_value=2**64 - 1),
]

# the derived dtype: a nan and a fraction take the integers to floats, in
# every function - a fill is never cut
_FILLS_THAT_TAKE_INTEGERS_TO_FLOATS = [
    row(INTS, "sum", fill_value=np.nan),
    row(INTS, "mode", fill_value=np.inf),
    *[
        row(values, func, group_idx=group_idx, fill_value=fill_value, **kwargs)
        for func, group_idx, kwargs in _FILLING
        for values in (INTS, INTS8)
        for fill_value in (1.5, 0.1)
    ],
    # (an answer per row holds the fill where it fills no row, too)
    row(INTS, "cumsum", fill_value=1.5),
]

# a finite fill beyond the range of a float dtype: a derived one widens,
# and a fill that rounds is held
_FINITE_FILLS_BEYOND_A_FLOAT_DTYPE_WIDEN = [
    *[
        row(FLOATS32, func, group_idx=group_idx, fill_value=1e300, **kwargs)
        for func, group_idx, kwargs in _FILLING
        if func in ("first", "max", "sum", "mode", "topk", "cumsum")
    ],
    row(FLOATS32, "mean", fill_value=-1e300),
    row(FLOATS32, "var", fill_value=1e39),
    row(FLOATS.astype(np.complex64), "first", fill_value=1e300j),
]

# an extreme of float32 values asked for in float64, a nan among them: computed in float32 where it holds
# the fill (the default, 0.5), in float64 where it does not (0.1 rounds, 1e300 is beyond it)
_EXTREMES_OF_FLOATS32_IN_FLOAT64 = [
    *[
        row(NAN_AMONG_FLOATS32, func, group_idx=group_idx, **fill, **kwargs, dtype=np.float64)
        for func, group_idx, kwargs in _FILLING
        if func.removeprefix("nan").removeprefix("cum") in ("min", "max")
        for fill in ({}, {"fill_value": 0.5}, {"fill_value": 0.1}, {"fill_value": 1e300})
    ],
    row(FLOATS, "max", fill_value=0.1, dtype=np.float32),
    row(FLOATS, "first", fill_value=3.4028235e38, dtype=np.float32),
    row(FLOATS, "min", fill_value=np.inf, dtype=np.float32),
]

# a whole number out of the range of integers handed out: wider integers -
# a 0-d array is the scalar it holds
_WHOLE_FILLS_BEYOND_THE_INTEGERS = [
    row(INTS8, "max", fill_value=300),
    row(INTS8, "topk", k=2, fill_value=-200),
    row(INTS8, "max", fill_value=np.array(300)),
    row(UINTS8, "first", fill_value=-1),
    row(UINTS8, "mode", fill_value=300),
    row(FLOATS16, "nanmax", fill_value=1e30),
    row(FLOATS16, "first", fill_value=65519.0),
]

# a python integer beyond 64 bits fills floats as the float it is
_PYTHON_INTEGERS_BEYOND_64_BITS = [
    *[row(FLOATS, func, fill_value=2**70) for func in ("mean", "median", "var", "sum", "max")],
]

# the dtype of the kind of the answer, and the default of a position
_DTYPES_OF_POSITIONS_AND_COUNTS = [
    row(INTS, "argmax", dtype=np.int32),
    row(INTS, "argmin", fill_value=255, dtype=np.uint8),
    row(INTS, "len", fill_value=True, dtype=np.int16),
]

# the fill of a flag, a flag in every backend
_FILLS_OF_A_FLAG_TAKEN = [
    row(INTS, "any", fill_value=1),
    row(INTS, "all", fill_value=np.True_, dtype=bool),
    row(INTS, "anynan", fill_value=False),
]

# dates and durations
_DATES_AND_DURATIONS = [
    row(DATES, "max", fill_value=np.datetime64(5, "D")),
    row(DATES, "argmax", dtype=np.int32),
    row(DATES, "len", dtype=np.int16),
    row(DURATIONS, "sum", fill_value=np.timedelta64(5, "s")),
]

# the last whole second the nanoseconds of int64 hold
_FILLS_NEAR_THE_ENDS_OF_THE_TICKS = [
    row(DURATIONS.astype("m8[ns]"), "max", fill_value=np.timedelta64(9223372036, "s")),
    # fills of another unit the unit of the values holds exactly, near the lower end of int64 or of a
    # unit with a count, read exactly where numpy's casts overflow
    row(DURATIONS.astype("m8[ns]"), "max", fill_value=np.timedelta64(-9223372036, "s")),
    row(DATES.astype("M8[ns]"), "max", fill_value=np.datetime64("1677-09-22", "D")),
    row(DURATIONS.astype("m8[7s]"), "max", fill_value=np.timedelta64(7 * 2**60, "2s")),
    # dates of a unit with a count that numpy neither hashes nor prints (an OverflowError): the last
    # tick of int64, and 2**47 whole days in ticks of two seconds as a fill of days
    row(DATES.astype("M8[2s]"), "max", fill_value=np.datetime64(2**63 - 1, "2s")),
    row(DATES, "max", fill_value=np.datetime64(43200 * 2**47, "2s")),
]

# the fill and the dtype of dates the sweep along an axis does not ask
# (``test_temporal_axis``): a fill in another unit, and the dtype of the
# values, the one an answer of them takes
_DATES_NOT_ASKED_ALONG_AN_AXIS = [
    row(DATES, "max", fill_value=np.datetime64(48, "h")),
    row(DATES, "mean", dtype="M8[D]"),
]

# the skipped rows of a running answer hold a fill of a finer unit, read
# in the unit of the values
_FINER_FILLS_OF_SKIPPED_ROWS = [
    row(DURATIONS, "cumsum", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=SEVEN_SECONDS_IN_MS),
    row(DATES, "nancummin", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=np.datetime64(48, "h")),
]

# the mean of ticks float64 does not hold: exact, cut towards zero
_EXACT_MEAN_OF_TICKS = [
    row((2**62 + np.array([1, 2, 4])).view("M8[ns]"), "mean"),
]

# a duration of another unit among durations of numpy's generic unit: its
# ticks
_DURATIONS_OF_THE_GENERIC_UNIT = [
    row(INTS.astype("m8"), "max", fill_value=np.timedelta64(5, "s")),
]

# strings: handed out in a dtype of strings as wide as they are, ordered,
# and widened for a longer fill
_STRINGS_HANDED_OUT = [
    row(STRINGS, "first", dtype="U5", fill_value="zz"),
    row(STRINGS, "max", fill_value="long string"),
    row(STRINGS, "nanmin"),
    row(STRINGS, "topk", k=2, fill_value="long string"),
]

# a group of the array without values holds the empty array, its default given in either spelling
_EMPTY_ARRAYS_OF_ABSENT_GROUPS = [
    row(FLOATS, "array"),
    row(FLOATS, "array", fill_value=[]),
]

# a skipped row of the sort keeps its own value, its default given in either spelling
_SKIPPED_ROWS_OF_THE_SORT = [
    row(STRINGS, "sort", group_idx=NEGATIVE, skip_negative_idx=True),
    row(STRINGS, "sort", group_idx=NEGATIVE, skip_negative_idx=True, fill_value=[]),
    row(INTS8, "sort", group_idx=NEGATIVE, skip_negative_idx=True, reverse=True),
    row(DATES, "sort", group_idx=NEGATIVE, skip_negative_idx=True),
]

# the running product of flags is one of integers, like numpy's
_RUNNING_PRODUCT_OF_FLAGS = [
    row(BOOLS, "nancumprod"),
]

# a result per row has no cell per group: a label far beyond the rows of the call asks for no memory
_RESULTS_PER_ROW_OF_SPARSE_LABELS = [
    row(FLOATS, "cumsum", group_idx=SPARSE_LABELS),
    row(FLOATS, "sort", group_idx=SPARSE_LABELS),
]

# a size of an integer of numpy counts groups as a python int does
_SIZE_OF_A_NUMPY_INTEGER = [
    row(FLOATS, "sum", size=np.uint8(4)),
]

# the moments of integers float64 does not tell apart: those of their exact deviations from the mean
_MOMENTS_OF_INTEGERS_BEYOND_2_53 = [
    row(CLOSE_BEYOND_2_53, "skew", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "kurt", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "nanskew", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "nankurt", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53_UNSIGNED, "kurt", group_idx=ROWS_4),
    row(JUST_BEYOND_2_53_UNSIGNED, "skew", group_idx=np.array([0])),
    # and a skipped row is in no sum and widens no span: the smallest int64 beside them
    row(MIN_AND_CLOSE_BEYOND_2_53, "skew", group_idx=SKIP_1_ROWS_4, skip_negative_idx=True),
    row(MIN_AND_CLOSE_BEYOND_2_53, "nankurt", group_idx=SKIP_1_ROWS_4, skip_negative_idx=True),
]

# the spreads of integers float64 does not tell apart: those of their exact deviations from the first value of
# the group, also in a wider dtype asked for
_SPREADS_OF_INTEGERS_BEYOND_2_53 = [
    row(CLOSE_BEYOND_2_53, "var", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "std", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "nanvar", group_idx=ROWS_4, ddof=1),
    row(CLOSE_BEYOND_2_53, "nanstd", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53_UNSIGNED, "var", group_idx=ROWS_4),
    row(CLOSE_BEYOND_2_53, "var", group_idx=ROWS_4, dtype=np.longdouble),
    # and their span counts no skipped row
    row(SPAN_BEYOND_INT64, "var", group_idx=np.array([0, -1]), skip_negative_idx=True),
]

# the calls of the sweep the reference answers
_ANSWERED_CALLS = [
    *_FILLS_OF_THE_DTYPE,
    *_COMPLEX_FILLS_OF_REAL_RESULTS,
    *_REAL_RESULTS_IN_A_COMPLEX_DTYPE,
    *_PRODUCTS_IN_PYTHONS_COMPLEX,
    *_DEFAULT_FILLS_OF_THE_DTYPE,
    *_NUMBERS_DECIDED_BY_THEIR_VALUE,
    *_WHOLE_POSITION_FILLS_OF_NUMBERS,
    *_WHOLE_POSITION_FILLS_OF_DATES,
    *_COMPLEX_FILLS_WITHOUT_AN_IMAGINARY_PART_OF_FLOATS,
    *_RESULTS_A_NARROWER_INTEGER_DTYPE_HOLDS,
    *_DEFAULT_FILLS_IN_THE_DERIVED_DTYPE,
    *_FLAGS_IN_BOOL,
    *_MOMENTS_OF_FLOATS_IN_THEIR_DTYPE,
    *_NARROWER_FLOAT_DTYPES_ROUNDED_ONCE,
    *_REAL_VALUES_IN_COMPLEX64,
    *_RESULTS_IN_FLOAT16,
    *_RUNNING_FUNCTIONS_IN_FLOAT16,
    *_DTYPES_OF_THE_NATIVE_BYTE_ORDER,
    *_FILLS_THAT_TAKE_INTEGERS_TO_FLOATS,
    *_FINITE_FILLS_BEYOND_A_FLOAT_DTYPE_WIDEN,
    *_EXTREMES_OF_FLOATS32_IN_FLOAT64,
    *_WHOLE_FILLS_BEYOND_THE_INTEGERS,
    *_PYTHON_INTEGERS_BEYOND_64_BITS,
    *_DTYPES_OF_POSITIONS_AND_COUNTS,
    *_FILLS_OF_A_FLAG_TAKEN,
    *_DATES_AND_DURATIONS,
    *_FILLS_NEAR_THE_ENDS_OF_THE_TICKS,
    *_DATES_NOT_ASKED_ALONG_AN_AXIS,
    *_FINER_FILLS_OF_SKIPPED_ROWS,
    *_EXACT_MEAN_OF_TICKS,
    *_DURATIONS_OF_THE_GENERIC_UNIT,
    *_STRINGS_HANDED_OUT,
    *_EMPTY_ARRAYS_OF_ABSENT_GROUPS,
    *_SKIPPED_ROWS_OF_THE_SORT,
    *_RUNNING_PRODUCT_OF_FLAGS,
    *_RESULTS_PER_ROW_OF_SPARSE_LABELS,
    *_SIZE_OF_A_NUMPY_INTEGER,
    *_MOMENTS_OF_INTEGERS_BEYOND_2_53,
    *_SPREADS_OF_INTEGERS_BEYOND_2_53,
]

# the calls along an axis, measured against the loop of the slices: the
# refused ones and the ones that answer
_REFUSED_CALLS_ALONG_AXIS = [
    row(np.ones((2, 4)), "argmax", fill_value=2.5, axis=1),
    row(np.ones((2, 200), int), "len", group_idx=np.zeros(200, dtype=int), dtype=np.int8, axis=1),
    row(np.ones((4, 2)), "len", dtype=np.float64, axis=0),
    row(np.ones((2, 3), int), "sort", dtype=np.int64, axis=1),
    # a duration names no position and no count, along an axis of two dimensions as well
    *[
        row(np.array([[10, 20, 30]] * 2, dtype="m8[s]"), func, fill_value=np.timedelta64(5, "s"), axis=1)
        for func in ("argmin", "argmax", "nanargmin", "nanargmax", "len", "nunique")
    ],
    # the topk answers a matrix with a row per group: an axis of a value of more dimensions makes labels of more
    # dimensions, refused before anything else
    row(np.zeros((3, 4)), "topk", group_idx=np.array([0, 1, 0]), k=1, axis=0),
    row(np.zeros((3, 4)), "topk", group_idx=np.array([0, 1, 0, 0]), k=1, axis=-1),
    # a position of dates beyond intp, which a mark stands in for along an axis
    row(np.ones((2, 3), int).astype("M8[D]"), "argmax", fill_value=2**63, axis=1),
    # an answer larger than the memory: the groups along the axis in every cell across it
    row(np.ones((3, 2)), "sum", group_idx=np.array([0, 2**50]), axis=1),
    # (along an axis that is not the last one, cells beyond int64; a label of uint64 beyond int64)
    row(np.ones((3, 2)), "sum", group_idx=np.array([0, 2**62, 1]), axis=0),
    row(np.ones((2, 3)), "sum", group_idx=np.array([0, 2**63, 1], dtype=np.uint64), axis=1),
    row(np.ones((2, 3)), "sum", dtype=">f8", axis=1),
    row(np.ones((2, 3)), "sum", size=3.0, axis=1),
    # and the spreads of integers the span of every slice
    row(SPAN_BEYOND_INT64_BY_SLICES, "var", group_idx=np.array([0, 1]), axis=1),
    # a list numpy reads as objects is read with the input, after the fill
    row([[Decimal(1), 2.0, 3.0], [1.0, 2.0, 3.0]], "len", fill_value=2.5, axis=1),
    # two things wrong: an argument the function does not take before the labels, the memory and the values
    row(np.ones((2, 3)), "sum", size=2, ddof=1, axis=1),
    row(np.ones((3, 2)), "sum", group_idx=np.array([0, 2**50]), ddof=1, axis=1),
]
_ANSWERED_CALLS_ALONG_AXIS = [
    row(np.ones((2, 3)), "sum", fill_value=1.5, axis=1),
    row(np.ones((2, 3), int), "mode", fill_value=1.5, axis=1),
    row(np.ones((3, 2), int), "sumofsquares", fill_value=0.5, axis=0),
    row(np.ones((2, 3), int), "cummax", group_idx=NEGATIVE, fill_value=1.5, axis=1, skip_negative_idx=True),
    row(np.ones((2, 3), np.float32), "max", fill_value=1e300, axis=1),
    # positions along an axis in a narrower dtype: the ones along the axis,
    # not the ones in the raveled values
    row(TWO_SLICES_OF_100, "argmax", group_idx=ROWS_100, dtype=np.int8, axis=1),
    row(TWO_SLICES_OF_100.astype("M8[D]"), "nanargmin", group_idx=ROWS_100, dtype=np.int8, axis=1),
    row(np.ones((2, 3), int), "sum", dtype=np.int8, fill_value=3.0, axis=1),
    # labels of two dimensions with no column and no size: no group along the axis
    row(np.ones((2, 0)), "sum", group_idx=np.empty((2, 0), dtype=int), axis=1),
    row(np.ones((3, 2)), "cumsum", group_idx=SPARSE_LABELS_ALONG_AXIS, axis=0),
    # an empty dimension beside the axis: no value of the moments of integers
    row(np.ones((0, 3), int), "skew", axis=1),
    # the moments of the integers of every slice from their exact deviations from the mean
    row(np.stack([CLOSE_BEYOND_2_53, -CLOSE_BEYOND_2_53]), "skew", group_idx=ROWS_4, axis=1),
    # a narrower float dtype: computed in the derived dtype and rounded once
    *[
        row(np.stack([NOT_IN_FLOAT32, -NOT_IN_FLOAT32]), func, group_idx=ROWS_4, dtype=np.float32, axis=1)
        for func in ("mean", "nancumsum")
    ],
]


def _named(value):
    """The id of a parameter: values by their dtype, a function by its name."""
    if isinstance(value, np.ndarray):
        return f"{value.dtype}{list(value.shape)}"
    return str(getattr(value, "__name__", value))


def _is_numba_sparse_call(impl, group_idx):
    """Whether numba is asked for a result per row of labels whose groups the memory does not hold: its kernels
    keep a state with a cell per group, and refuse it."""
    return is_numba(impl) and (group_idx is SPARSE_LABELS or group_idx is SPARSE_LABELS_ALONG_AXIS)


def _assert_same_result_and_dtype(impl, actual, desired):
    """The answer of a backend is the one of the measure, in its values and
    in its dtype - pure python's in the python numbers of the kind of that
    dtype, all of one kind; a complex answer part by part; the groups of an array one by one, in the dtype of the
    values (pure python's lists of python numbers)."""
    if desired.dtype == object:
        assert_same_result(actual, desired, "array")
        assert is_purepy(impl) or [group.dtype for group in actual] == [group.dtype for group in desired]
        return
    assert_equal_by_parts(actual, desired)
    assert_requested_dtype(impl, actual, desired.dtype)


def _is_purepy_of_temporal_values(impl, values):
    """Whether pure python is asked for dates or durations, which it does not know."""
    return is_purepy(impl) and np.asarray(values).dtype.kind in "mM"


def _is_refused_position_fill(kwargs):
    """Whether the call is refused for a fill of a position or a count that is no whole number, which pure python
    refuses before it looks at the values: its keywords are those of a row of the list."""
    return any(kwargs is listed.values[3] for listed in _REFUSED_POSITION_FILLS)


@deselect_when(
    lambda impl, values, kwargs: (
        is_numpy_dtype_for_purepy(impl, kwargs.get("dtype"))
        or (is_purepy(impl) and isinstance(kwargs.get("size"), np.ndarray))
        or (is_purepy(impl) and isinstance(kwargs.get("size"), tuple) and kwargs["size"] == _SIZE_BEYOND_THE_MEMORY)
        or (_is_purepy_of_temporal_values(impl, values) and not _is_refused_position_fill(kwargs))
    ),
    reason="pure python takes python number types alone, no array as the size and no sequence of sizes of valid "
    "numbers and knows no dates or durations, but refuses the fill of a position or a count before it looks at the "
    "values",
)
@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _REFUSED_CALLS)
def test_backend_refuses_what_the_reference_refuses(impl, group_idx, values, func, kwargs):
    """Every backend refuses what the group loop refuses, in the same words."""
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, values, func=func, **kwargs),
        lambda: aggregate_ref(group_idx, values, func=func, **kwargs),
    )


@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _ANSWERED_CALLS)
@deselect_when(
    lambda impl, group_idx, values, kwargs: (
        is_numpy_dtype_for_purepy(impl, kwargs.get("dtype"))
        or _is_purepy_of_temporal_values(impl, values)
        or _is_numba_sparse_call(impl, group_idx)
    ),
    reason="pure python takes python number types alone and knows no dates or durations; the numba kernels keep a "
    "cell per group for a result per row",
)
def test_backend_matches_the_reference(impl, group_idx, values, func, kwargs):
    """Every backend answers what the group loop answers, in the same dtype."""
    _assert_same_result_and_dtype(
        impl,
        impl.aggregate(group_idx, values, func=func, **kwargs),
        aggregate_ref(group_idx, values, func=func, **kwargs),
    )


@not_purepy("pure python takes no axis")
@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _REFUSED_CALLS_ALONG_AXIS)
def test_backend_along_an_axis_refuses_what_the_reference_refuses(impl, group_idx, values, func, kwargs):
    """The same refusals along an axis, against the loop of the slices."""
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, values, func=func, **kwargs),
        lambda: aggregate_ref_along_axis(group_idx, values, func=func, **kwargs),
    )


@not_purepy("pure python takes no axis")
@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _ANSWERED_CALLS_ALONG_AXIS)
@deselect_when(_is_numba_sparse_call, reason="the numba kernels keep a cell per group for a result per row")
def test_backend_along_an_axis_matches_the_reference(impl, group_idx, values, func, kwargs):
    """The same answers along an axis, against the loop of the slices."""
    _assert_same_result_and_dtype(
        impl,
        impl.aggregate(group_idx, values, func=func, **kwargs),
        aggregate_ref_along_axis(group_idx, values, func=func, **kwargs),
    )


# the functions whose result the derivation widens for a fill it does not
# hold - a result of flags holds a flag: the values handed out are bools
_WIDENED_CALLS = [
    (func, values)
    for func in ("sum", "prod", "first", "last", "min", "max", "nansum", "nanprod", "nanfirst", "nanlast", "nanmin")
    for values in (INTS, INTS8, INTS.astype(np.uint64), np.array([True, False, True]))
    if values.dtype != bool or func.removeprefix("nan") in ("sum", "prod")
]


@pytest.mark.parametrize(("func", "values"), _WIDENED_CALLS, ids=_named)
@pytest.mark.parametrize("fill_value", [1.5, 0.1, 2.0, True, 7])
def test_derived_dtype_widens_for_fill_alike(impl, func, values, fill_value):
    """Without ``dtype=`` a fraction takes a result of integers to floats: the
    values of the group loop, the dtype of the numpy backend (the widening of the integer sums)."""
    desired = aggregate_ref(GROUP_IDX, values, func=func, fill_value=fill_value)
    actual = impl.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value)
    np.testing.assert_array_equal(np.asarray(actual, dtype=np.float64), desired.astype(np.float64))
    if not is_purepy(impl):
        assert (
            np.asarray(actual).dtype == npg_numpy.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value).dtype
        )


# the values and the fills out of the range of the dtype derived from them -
# a fill of 1e30 among float16 is held by float32 the way float32 holds it
_OUT_OF_RANGE_FILLS = [
    (INTS8, 300),
    (INTS8, -200),
    (UINTS8, -1),
    (UINTS8, 300),
    (UINTS64, -1),
    (INTS, 2**63),
    (BOOLS, 200),
    (FLOATS16, 1e10),
    (FLOATS16, -70000),
    (FLOATS16, 1e30),
]
# the functions whose answer the loop derives from the dtype of the values as
# the package does: the ones that hand a value out of a group - the sums and
# the running functions of the loop compute in the accumulator of numpy
_HANDING_OUT = frozenset({"first", "last", "min", "max", "mode", "topk", "nanfirst", "nanlast", "nanmin", "nanmax"})


@deselect_when(
    lambda func, values: values.dtype == bool and func not in _COMPUTING, reason="a flag handed out holds a flag"
)
@pytest.mark.parametrize(("func", "group_idx", "kwargs"), _FILLING, ids=_named)
@pytest.mark.parametrize(("values", "fill_value"), _OUT_OF_RANGE_FILLS, ids=_named)
def test_derived_dtype_widens_for_fill_out_of_range_alike(impl, func, group_idx, kwargs, values, fill_value):
    """Without ``dtype=`` a fill out of the range of the derived dtype widens it:
    the values and the dtype of a value handed out of the
    group loop, the dtype of a sum of the numpy backend (the widening of the integer sums)."""
    kwargs = {"func": func, "fill_value": fill_value, **kwargs}
    desired = aggregate_ref(group_idx, values, **kwargs)
    actual = impl.aggregate(group_idx, values, **kwargs)
    # (the python numbers of the pure python backend as the dtype of the loop holds them)
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=desired.dtype).astype(np.float64), desired.astype(np.float64)
    )
    if not is_purepy(impl):
        assert np.asarray(actual).dtype == npg_numpy.aggregate(group_idx, values, **kwargs).dtype
        if func in _HANDING_OUT:
            assert np.asarray(actual).dtype == desired.dtype


# the calls whose answer is wider than the values, computed in the dtype of
# the answer from the start: real values in a complex dtype, which are real
# values in every function, the products included, so that a nan or an
# infinity keeps the imaginary part 0 (nan+0j, inf+0j, where (1+0j) * (inf+0j)
# would be inf+nanj) and the nan forms leave a nan before an infinity out; and
# the sums and products of integers widened to float64 for a fraction fill,
# which round every partial sum beyond 2**53 - the reference casts the values
# of a group to the answer first
_REAL_VALUES_IN_A_COMPLEX_DTYPE = [
    np.array([np.inf, 2.0, -0.0, 3.0]),
    np.array([np.nan, np.inf, 2.0, -0.0]),
    np.array([2.5, -np.inf, 0.5, 4.0], dtype=np.float32),
    np.array([3, -2, 5, 1]),
    np.array([True, True, False, True]),
]
BEYOND_2_53 = np.array([2**53 + 1, 1, 1, 7])
# the square of each of these leaves the dtype of the values: one rounds, one
# overflows, one underflows there - one value per group, so each of the three
# shows
SQUARES16 = np.array([181.0, 300.0, 2.0**-14], dtype=np.float16)
SQUARES32 = np.array([4097.0, 2.0**90, 2.0**-90], dtype=np.float32)
SQUARES_COMPLEX64 = np.array([1 + 3j, 1j * 2.0**90, 1j * 2.0**-90], dtype=np.complex64)
_NAN_AMONG_REALS = np.array([1.0, np.nan, 3.0, 0.5])
# a product int8 does not hold
PRODUCT_BEYOND_INT8 = np.array([100, -3, 5, 7], dtype=np.int8)
# a complex fill of a real product: the groups and rows without a value take it
_compose_product_with_a_complex_fill = partial(
    row,
    _NAN_AMONG_REALS,
    group_idx=np.array([0, 0, 2, -1]),
    dtype=np.complex128,
    fill_value=1 + 2j,
    skip_negative_idx=True,
)
# real values in a complex dtype (_REAL_VALUES_IN_A_COMPLEX_DTYPE), and a nan among reals in every function of a sum
_PRODUCTS_AND_SUMS_OF_REALS_IN_A_COMPLEX_DTYPE = [
    *[
        row(values, func, group_idx=np.array([0, 0, 1, 0]), dtype=dtype)
        for values in _REAL_VALUES_IN_A_COMPLEX_DTYPE
        for func in ("prod", "cumprod", "nanprod", "nancumprod")
        for dtype in (np.complex64, np.complex128)
    ],
    *[
        row(_NAN_AMONG_REALS, func, group_idx=np.array([0, 0, 1, 0]), dtype=dtype, **kwargs)
        for func, kwargs in (
            ("sum", {}),
            ("mean", {}),
            ("median", {}),
            ("quantile", {"q": 0.5}),
            ("percentile", {"q": 50}),
            ("trapezoid", {}),
        )
        for dtype in (np.complex64, np.complex128)
    ],
]

# an infinity at an end of a group, and a group of one value
_INFINITY_AT_AN_END_OF_A_GROUP = [
    row(np.array([np.inf, 2.0, 3.0]), "mean", group_idx=np.array([0, 0, 1]), dtype=np.complex128),
    row(np.array([np.inf, 2.0, 3.0]), "median", group_idx=np.array([0, 0, 1]), dtype=np.complex128),
    row(np.array([np.inf, 2.0, 3.0]), "quantile", group_idx=np.array([0, 0, 1]), dtype=np.complex128, q=0.75),
    row(np.array([np.inf, 2.0, 3.0]), "percentile", group_idx=np.array([0, 0, 1]), dtype=np.complex128, q=50),
    row(np.array([np.inf, 2.0, 3.0]), "trapezoid", group_idx=np.array([0, 0, 1]), dtype=np.complex128),
    row(np.array([np.inf, 2.0, 3.0]), "nantrapezoid", group_idx=np.array([0, 0, 1]), dtype=np.complex128),
]

# a complex fill of a real product: the groups and rows without a value take it
_COMPLEX_FILLS_OF_REAL_PRODUCTS = [
    _compose_product_with_a_complex_fill("prod"),
    _compose_product_with_a_complex_fill("cumprod"),
    row(BEYOND_2_53, "sum", group_idx=np.array([0, 0, 0, 2]), fill_value=1.5),
    row(BEYOND_2_53, "nansum", group_idx=np.array([0, 0, 0, 2]), fill_value=0.5),
    row(BEYOND_2_53, "prod", group_idx=np.array([0, 0, 0, 2]), fill_value=1.5),
    row(BEYOND_2_53, "sum", group_idx=np.array([0, 0, 0, 2]), dtype=np.float64),
    row(BEYOND_2_53, "cumsum", group_idx=np.array([0, 0, 0, -1]), skip_negative_idx=True, fill_value=1.5),
    row(BEYOND_2_53, "cumprod", group_idx=np.array([0, 0, 0, -1]), skip_negative_idx=True, fill_value=1.5),
]

# narrower values folded into the answer by ``ufunc.at``, cast to its
# dtype once before (a product int8 does not hold)
_NARROWER_VALUES_FOLDED_INTO_THE_RESULT = [
    row(PRODUCT_BEYOND_INT8, "prod", group_idx=np.array([0, 0, 0, 2]), dtype=np.int64),
    row(PRODUCT_BEYOND_INT8, "max", group_idx=np.array([0, 0, 0, 2]), dtype=np.int64),
    row(PRODUCT_BEYOND_INT8, "nanmin", group_idx=np.array([0, 0, 0, 2]), dtype=np.float64),
    row(FLOATS32, "max", dtype=np.float64),
    row(MOMENTS_OF_HALVES32, "skew", group_idx=ROWS_4, dtype=np.float64),
    row(MOMENTS_OF_HALVES32, "nankurt", group_idx=ROWS_4, dtype=np.float64),
    row(SQUARES16, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float32),
    row(SQUARES16, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES16, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES16, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
    row(SQUARES16, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
    row(SQUARES_COMPLEX64, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES_COMPLEX64, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES_COMPLEX64, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
    row(SQUARES_COMPLEX64, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
    row(SQUARES32, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES32, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.float64),
    row(SQUARES32, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
    row(SQUARES32, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.complex128),
]

_CALLS_COMPUTED_IN_RESULT_DTYPE = [
    *_PRODUCTS_AND_SUMS_OF_REALS_IN_A_COMPLEX_DTYPE,
    *_INFINITY_AT_AN_END_OF_A_GROUP,
    *_COMPLEX_FILLS_OF_REAL_PRODUCTS,
    *_NARROWER_VALUES_FOLDED_INTO_THE_RESULT,
]
# a longdouble wider than float64 (not on every platform): the sums, the means and the squares of it
# are computed in it, not in the float64 of ``np.bincount``; numba hands these calls to numpy
LONGDOUBLES = np.array([2**53 + 1, -(2**53), 3], dtype=np.longdouble)
# squares beyond float64 and below it
SQUARES_BEYOND_FLOAT64 = np.array([2.0**600, 3.0, 2.0**-600])
if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize:
    _CALLS_COMPUTED_IN_RESULT_DTYPE += [
        # the first group sums to one more than float64 holds
        row(np.array([2.0**53, 1.0, 3.0]), "sum", dtype=np.longdouble),
        row(np.array([2.0**53, 1.0, 3.0]), "mean", dtype=np.longdouble),
        row(np.array([2.0**53, 1.0, 3.0]), "max", dtype=np.longdouble),
        row(LONGDOUBLES, "sum"),
        row(LONGDOUBLES, "sum", dtype=np.float64),
        row(LONGDOUBLES, "nanprod", dtype=np.float64),
        row(LONGDOUBLES, "trapezoid", dtype=np.float64),
        row(LONGDOUBLES, "cumsum", dtype=np.float64),
        row(LONGDOUBLES, "mean"),
        row(LONGDOUBLES, "max"),
        row(LONGDOUBLES, "var"),
        row(LONGDOUBLES, "std"),
        row(LONGDOUBLES, "sumofsquares"),
        row(LONGDOUBLES, "len"),
        row(LONGDOUBLES, "argmax"),
        row(LONGDOUBLES * (1 + 1j), "sum"),
        row(LONGDOUBLES * (1 + 1j), "mean"),
        row(LONGDOUBLES * (1 + 1j), "var"),
        row(LONGDOUBLES * (1 + 1j), "first"),
        row(LONGDOUBLES.astype(np.float64), "sum", dtype=np.clongdouble),
        row(LONGDOUBLES.astype(np.float64), "mean", dtype=np.clongdouble),
        row(SQUARES_BEYOND_FLOAT64, "sumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.longdouble),
        row(SQUARES_BEYOND_FLOAT64, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.clongdouble),
        row(1j * SQUARES_BEYOND_FLOAT64, "nansumofsquares", group_idx=ONE_ROW_PER_GROUP, dtype=np.longdouble),
    ]


@not_purepy("pure python computes in the kind of the dtype, not in its width")
@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize(("group_idx", "values", "func", "kwargs"), _CALLS_COMPUTED_IN_RESULT_DTYPE)
def test_wider_result_is_computed_in_its_dtype(impl, group_idx, values, func, kwargs):
    """An answer wider than the values is computed in its dtype, asked for or
    widened for the fill; real and imaginary parts compared apart.
    Pure python computes in the kind of the dtype, not its width."""
    actual = impl.aggregate(group_idx, values, func=func, **kwargs)
    desired = aggregate_ref(group_idx, values, func=func, **kwargs)
    assert actual.dtype == desired.dtype
    assert_equal_by_parts(actual, desired)


def test_widened_result_into_out():
    """The widened answer of the numba backend is the one its ``out=`` takes."""
    out = np.empty(3)
    actual = npg_numba.aggregate(GROUP_IDX, INTS, func="sum", fill_value=1.5, out=out)
    assert actual is out
    np.testing.assert_array_equal(out, aggregate_ref(GROUP_IDX, INTS, func="sum", fill_value=1.5))


@not_purepy("pure python answers python numbers, of no dtype")
@deselect_when(lambda impl, through_kernel: through_kernel and not is_numba(impl), reason="the kernels are numba's")
@pytest.mark.parametrize("through_kernel", [False, True], ids=["aggregate", "kernel"])
def test_fill_beyond_int64_after_a_smaller_one(impl, through_kernel):
    """A uint64 fill beyond int64 is answered after a call with a smaller fill;
    the order of the two calls is the point: the resolution of a fill is memoized,
    and numba compiles its kernel for the type of the fill."""
    for fill_value in (7, 2**64 - 1):
        if through_kernel:
            actual = impl.max(GROUP_IDX, UINTS64, 3, fill_value)
        else:
            actual = impl.aggregate(GROUP_IDX, UINTS64, func="max", fill_value=fill_value)
        desired = aggregate_ref(GROUP_IDX, UINTS64, func="max", fill_value=fill_value)
        np.testing.assert_array_equal(actual, desired)
        assert actual.dtype == desired.dtype


# the edges of the widening of the integer sums by the rows: the count of all rows of the
# call decides, the skipped ones among them, on either side of the edge -
# the values, the rows in groups, the rows skipped, the dtype of the sum
_LADDER_EDGES = [
    pytest.param(np.bool_, 127, 0, np.int8, id="bool-127+0"),
    pytest.param(np.bool_, 117, 10, np.int8, id="bool-117+10"),
    pytest.param(np.bool_, 118, 10, np.int32, id="bool-118+10"),
    # a sum of 130 rows of flags widens past int8
    pytest.param(np.bool_, 120, 10, np.int32, id="bool-120+10"),
    pytest.param(np.bool_, 128, 0, np.int32, id="bool-128+0"),
    # a sum of one flag and of none counts them as well
    pytest.param(np.bool_, 1, 0, np.int8, id="bool-1+0"),
    pytest.param(np.bool_, 0, 1, np.int8, id="bool-0+1"),
    pytest.param(np.int8, 1, 0, np.int8, id="int8-1+0"),
    pytest.param(np.int8, 1, 1, np.int32, id="int8-1+1"),
    # the negative end of int8 decides: int32 holds the sum of 2**24 rows of -128, not of one row more
    pytest.param(np.int8, 2**24, 0, np.int32, id="int8-16777216+0"),
    pytest.param(np.int8, 2**24, 1, np.int64, id="int8-16777216+1"),
    # unsigned values widen to the unsigned dtype of 32 bits
    pytest.param(np.uint8, 3, 0, np.uint32, id="uint8-3+0"),
]
# the rows beyond which a case of the ladder takes seconds
_LADDER_MANY_ROWS = 2**20


def _is_repeated_case_of_many_rows(impl, func, fill_value, size, in_groups, skipped, labels_dtype):
    """Whether a case of many rows is one of the repeats its seconds are not spent on: of them, the plain
    sum and running sum of numpy and numba run; pure python, which derives no dtype, takes seconds alone."""
    if in_groups + skipped <= _LADDER_MANY_ROWS:
        return False
    is_plain = fill_value is DEFAULT_FILL_VALUE and size is None and labels_dtype is np.int32
    return is_purepy(impl) or func.startswith("nan") or not is_plain


@deselect_when(_is_repeated_case_of_many_rows, reason="see _is_repeated_case_of_many_rows")
@pytest.mark.parametrize("func", ["sum", "nansum", "cumsum", "nancumsum"])
@pytest.mark.parametrize("fill_value", [DEFAULT_FILL_VALUE, 100, 200])
@pytest.mark.parametrize("size", [None, 2])
@pytest.mark.parametrize(
    ("values_dtype", "in_groups", "skipped", "ladder_dtype"),
    _LADDER_EDGES,
)
@pytest.mark.parametrize("labels_dtype", [np.int64, np.int32])
def test_derived_dtype_counts_all_rows_of_the_call(
    impl, func, fill_value, size, values_dtype, in_groups, skipped, ladder_dtype, labels_dtype
):
    """The dtype of a sum of flags or narrow integers counts all rows of the
    call, the skipped ones included, and widens for a fill it does not
    hold; the widening is the package's own, so the numpy backend is the measure."""
    group_idx = np.r_[np.zeros(in_groups, int), -np.ones(skipped, int)].astype(labels_dtype)
    values = np.ones(in_groups + skipped, values_dtype)
    kwargs = {"func": func, "size": size, "skip_negative_idx": True, "fill_value": fill_value}
    actual = impl.aggregate(group_idx, values, **kwargs)
    _assert_same_result_and_dtype(impl, actual, npg_numpy.aggregate(group_idx, values, **kwargs))
    # (200 is no int8: a sum of int8 widens to int32 for it, a wider one holds it)
    desired = (
        np.promote_types(ladder_dtype, np.int32) if fill_value == 200 and ladder_dtype == np.int8 else ladder_dtype
    )
    assert_result_dtype(impl, actual, desired)


_LABELS_OF_TWO_DIMENSIONS = np.array([[0] * 125 + [-1] * 5, [0] * 120 + [-1] * 5 + [0] * 5])
_LAST_TEN_SKIPPED = np.r_[np.zeros(60, int), -np.ones(10, int)]
_BEYOND_ONE_DIMENSION = [
    # a row of labels per dimension: a row is skipped where any of them is negative
    pytest.param(_LABELS_OF_TWO_DIMENSIONS, np.ones(130, bool), {"size": (1, 1)}, id="labels of two dimensions"),
    # along an axis: the skipped label skips its column of every row
    pytest.param(_LAST_TEN_SKIPPED, np.ones((2, 70), bool), {"axis": 1, "size": 1}, id="axis"),
]


@not_purepy("the pure python backend takes no labels of more dimensions and no axis")
@pytest.mark.parametrize(("group_idx", "values", "kwargs"), _BEYOND_ONE_DIMENSION)
def test_derived_dtype_counts_all_rows_of_the_call_beyond_one_dimension(impl, group_idx, values, kwargs):
    """All rows of the call count with labels of more dimensions and along an axis too."""
    kwargs = {"func": "sum", "skip_negative_idx": True, **kwargs}
    actual = impl.aggregate(group_idx, values, **kwargs)
    desired = npg_numpy.aggregate(group_idx, values, **kwargs)
    np.testing.assert_array_equal(actual, desired)
    assert actual.dtype == desired.dtype == np.int32
