"""The fill and dtype rules of ``docs/conventions.md``, measured against the group loop.

Every call sits in one list: refused (every backend refuses as the loop does, in its words) or
answered (every backend answers alike). Words of a refusal are pinned in ``test_validation``.
"""

from decimal import Decimal
from fractions import Fraction

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import (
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
)

GROUP_IDX = np.array([0, 0, 2])
INTS = np.array([1, 2, 3])
INTS8 = INTS.astype(np.int8)
UINTS8 = INTS.astype(np.uint8)
UINTS64 = INTS.astype(np.uint64)
BOOLS = np.array([True, False, True])
FLOATS = np.array([1.0, 2.0, 3.0])
FLOATS16 = FLOATS.astype(np.float16)
FLOATS32 = FLOATS.astype(np.float32)
COMPLEX = FLOATS.astype(np.complex128)
DATES = INTS.astype("M8[D]")
DURATIONS = INTS.astype("m8[s]")
STRINGS = np.array(["a", "bb", "c"])
NEGATIVE = np.array([0, -1, 2])
# exact in float64, with running means of halves float32 does not hold
MOMENTS_OF_HALVES = 2.0**23 + np.array([0.0, 1.0, 2.0, 9.0])
MOMENTS_OF_HALVES32 = MOMENTS_OF_HALVES.astype(np.float32)
# one group of their four rows
ROWS_4 = np.zeros(4, dtype=int)
# values float32 does not tell apart, with results exact in float64: a narrower float or complex dtype
# asked for is computed in the derived dtype and rounded once
NOT_IN_FLOAT32 = np.array([2.0**24 + 1, -(2.0**24), 3.0, 5.0])
SPREAD_NOT_IN_FLOAT32 = 2.0**24 + np.array([1.0, 3.0, 5.0, 7.0])
# integers beyond 2**53 that float32 rounds to another float through float64 than at once, a value and a sum of two
# (labels ``[0, 1, 1]``): an integer result asked for in a narrower float or complex dtype is rounded twice
ROUNDED_TWICE = np.array([2**60 + 2**36 + 1, 2**60, 2**36 + 1])
# and float16 does not tell apart
NOT_IN_FLOAT16 = np.array([2.0**11 + 1, -(2.0**11), 3.0, 5.0], dtype=np.float32)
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
# integers float64 does not tell apart, whose moments it would compute as those of equal values
CLOSE_BEYOND_2_53 = 2**62 + np.array([0, 1, 3, 7])
CLOSE_BEYOND_2_53_UNSIGNED = CLOSE_BEYOND_2_53.astype(np.uint64)
# one uint64 beyond 2**53, the limit itself in float64
JUST_BEYOND_2_53_UNSIGNED = np.array([2**53 + 1], dtype=np.uint64)
# the ends of int64 and of uint64: their deviations from one another int64 does not hold
SPAN_BEYOND_INT64 = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max])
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


def _calls(values, group_idx=GROUP_IDX, **common):
    """Calls of every set of keywords handed over, on the same labels and values."""

    def calls(*keywords):
        return [(group_idx, values, {**common, **kw}) for kw in keywords]

    return calls


def _call(values, func, group_idx=GROUP_IDX, **kwargs):
    """The row of the call ``aggregate(group_idx, values, func, **kwargs)``, with an id that reads like it."""
    words = [f"{_describe_function(func)} of {_describe_values(values)}"]
    if group_idx is not GROUP_IDX:
        words.append(f"labels={_describe_labels(group_idx)}")
    words += [f"{key}={_describe_keyword(value)}" for key, value in kwargs.items()]
    return pytest.param(group_idx, values, func, kwargs, id=", ".join(words))


def _describe_function(func):
    """A function in the id of a call: by its name, a callable of numpy or python by its module as well."""
    if isinstance(func, str):
        return func
    module = "np" if func.__module__ == "numpy" else func.__module__
    return f"{module}.{func.__name__}"


def _describe_values(values):
    """Values in the id of a call: a list by its length, an array by its dtype and shape."""
    if isinstance(values, list):
        return f"list[{len(values)}]"
    return f"{values.dtype}{list(values.shape)}"


def _describe_keyword(value):
    """A keyword in the id of a case; a date or a duration by its unit and its ticks, since the repr
    of a date of a unit with a count overflows near the ends of int64."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return f"{value.dtype}({value.view(np.int64)})"
    if isinstance(value, np.ndarray):
        return f"array({value.tolist()})"
    return getattr(value, "__name__", None) or repr(value)


def _describe_labels(group_idx):
    """Labels in the id of a call: a few of them as they are, more by their dtype and shape."""
    if group_idx.size <= 6:
        return str(group_idx.tolist())
    return _describe_values(group_idx)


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
    (GROUP_IDX, FLOATS, {"func": func, "fill_value": fill_value})
    for func in _POSITION_AND_COUNT_FUNCS
    for fill_value in _WHOLE_FILLS
]

# and of dates, whose positions and counts are integers as well
_WHOLE_POSITION_FILLS_OF_DATES = [
    (GROUP_IDX, DATES, {"func": func, "fill_value": fill_value})
    for func in _POSITION_AND_COUNT_FUNCS
    for fill_value in _WHOLE_FILLS
]

# a fill of a position or a count of numbers that is no whole number is refused
_NOT_WHOLE_POSITION_FILLS_OF_NUMBERS = [
    _call(FLOATS, func, fill_value=fill_value)
    for func in _POSITION_AND_COUNT_FUNCS_OF_EVERY_FILL
    for fill_value in _NOT_WHOLE_FILLS
]

# and of dates alike
_NOT_WHOLE_POSITION_FILLS_OF_DATES = [
    _call(DATES, func, fill_value=fill_value)
    for func in _POSITION_AND_COUNT_FUNCS_OF_EVERY_FILL
    for fill_value in _NOT_WHOLE_FILLS
]

# the other functions of a position or a count refuse a fraction as well
_NOT_WHOLE_POSITION_FILL_OF_THE_OTHER_FUNCS = [
    _call(FLOATS, func, fill_value=1.5) for func in _POSITION_AND_COUNT_FUNCS_OF_ONE_FILL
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
    (GROUP_IDX, values, {"func": func, "fill_value": np.datetime64("2000-01-01", "s")})
    for values in (INTS, FLOATS)
    for func in _FUNCS_OF_TEMPORAL_FILLS_OF_NUMBERS
]

# nor is a duration, which numpy casts into its ticks: five seconds into 5
_DURATION_FILLS_OF_NUMBERS = [
    (GROUP_IDX, values, {"func": func, "fill_value": np.timedelta64(5, "s")})
    for values in (INTS, FLOATS)
    for func in _FUNCS_OF_TEMPORAL_FILLS_OF_NUMBERS
]

# the sort and the array take no fill: a fill of them but their default and its placeholder is refused - a number
# among numbers, a longer string among strings, anything among strings, None
_FILLS_TAKEN_BY_NONE = [
    *_calls(INTS, NEGATIVE, skip_negative_idx=True)({"func": "sort", "fill_value": 1.5}),
    *_calls(STRINGS, NEGATIVE, skip_negative_idx=True)({"func": "sort", "fill_value": "long string"}),
    *_calls(STRINGS)({"func": "sort", "fill_value": 5}),
    *_calls(FLOATS)(*({"func": "array", "fill_value": fill_value} for fill_value in (None, -1, np.nan, [1.0]))),
]

# a sequence is no fill of a result of strings, an empty one neither, as of a result of numbers
_EMPTY_SEQUENCE_FILLS_OF_STRINGS = [
    (GROUP_IDX, ["a", "bb", "c"], {"func": func, "fill_value": fill}) for func in ("first", "mode") for fill in ([], ())
]

# a fill of another type than the dtype asked for or derived, or out of its range; a dtype in another spelling is
# named as numpy names it
_FILLS_OF_ANOTHER_TYPE_THAN_THE_DTYPE = [
    _call(INTS, "sum", fill_value=1.5, dtype=np.int64),
    _call(INTS, "sum", fill_value=1.5, dtype=int),
    _call(INTS, "sum", fill_value=300, dtype=np.int8),
    _call(INTS, "sum", fill_value=-1, dtype=np.uint8),
    _call(INTS, "nansum", fill_value=300, dtype=np.int8),
    _call(INTS, "sum", fill_value=300, dtype="i1"),
    _call(INTS, "sum", fill_value=1j, dtype="f4"),
    _call(FLOATS, "mean", fill_value=1j, dtype=np.float32),
    _call(FLOATS, "max", fill_value="x"),
    _call(FLOATS, "max", fill_value=b"1.5"),
    _call(FLOATS, "sum", fill_value=5 + 1j),
]

# None is the fill of no result
_NONE_AS_THE_FILL = [_call(INTS, func, fill_value=None) for func in ("sum", "mean", "all", "len", "argmax", "min")]

# a group holds one value, and a sequence names one per place; so does every empty place of a topk: no fill per
# column, none per cell, no fraction cut among integers
_SEQUENCES_AS_THE_FILL = [
    _call(INTS, "sum", fill_value=[1, 2]),
    _call(INTS, "topk", k=2, fill_value=[1, 2]),
    _call(INTS, "topk", k=2, fill_value=(7,)),
    _call(INTS, "topk", k=2, fill_value=np.array([[1, 2], [3, 4], [5, 6]])),
    _call(INTS, "topk", k=2, fill_value=[1.5, 2]),
    _call(INTS, "topk", k=5, fill_value=[1, 2]),
]

# a number is decided by its value: no whole number among integers asked for (nor as the fill of a position or a
# count: _REFUSED_POSITION_FILLS)
_FRACTIONS_AMONG_INTEGERS = [
    _call(INTS, "max", fill_value=3.5, dtype=np.int64),
    _call(INTS, "first", fill_value=3.5 + 0j, dtype=np.int8),
]

# a float answer takes no integer dtype: of float or complex values in any function
_FLOAT_RESULTS_IN_AN_INTEGER_DTYPE = [
    _call(FLOATS, "sum", dtype=np.int64),
    _call(FLOATS, "max", dtype=int),
    _call(FLOATS, "max", dtype=np.uint8),
    _call(FLOATS, "cumsum", dtype=np.int32),
    _call(FLOATS, "mean", dtype=np.int64),
    _call(COMPLEX, "prod", dtype=np.int64),
    _call(COMPLEX, "var", dtype=np.int64),
]

# a complex answer takes no real dtype, which would drop its imaginary part
_COMPLEX_RESULTS_IN_A_REAL_DTYPE = [_call(COMPLEX, "sum", dtype=float), _call(COMPLEX, "cumsum", dtype=np.float32)]

# the calls of the sweep the reference refuses - labels, values and keywords,
# nothing about the refusal: the reference says what it is
_REFUSED_CALLS_STAGE_1 = [
    *_FILLS_OF_ANOTHER_TYPE_THAN_THE_DTYPE,
    *_NONE_AS_THE_FILL,
    *_SEQUENCES_AS_THE_FILL,
    *_FRACTIONS_AMONG_INTEGERS,
    *_REFUSED_POSITION_FILLS,
    *_FLOAT_RESULTS_IN_AN_INTEGER_DTYPE,
    *_COMPLEX_RESULTS_IN_A_REAL_DTYPE,
    # a duration of the generic unit has no hash: a sequence of numbers asked
    # for in a narrower dtype is refused without the memo of the narrowing
    *_calls(INTS.tolist())({"func": "sum", "fill_value": INTS.astype("m8")[0], "dtype": np.int8}),
    *_calls(INTS)(
        {"func": "mean", "dtype": np.int64},
        {"func": "median", "dtype": int},
        {"func": "quantile", "q": 0.3, "method": "lower", "dtype": np.int64},
        {"func": "nanpercentile", "q": 30, "method": "nearest", "dtype": np.int64},
        {"func": "std", "dtype": np.uint8},
        {"func": "trapezoid", "dtype": np.int64},
        {"func": "skew", "dtype": np.int32},
    ),
    *_calls(BOOLS)({"func": "nanmean", "dtype": np.int8}, {"func": "var", "dtype": np.int64}),
    # an answer a narrower integer dtype cannot hold: computed in the
    # derived dtype, its range checked - never wrapped
    *_calls(INTS * 100)(
        {"func": "sum", "dtype": np.int8},
        {"func": "cumsum", "dtype": np.int8},
        {"func": "max", "dtype": np.int8, "fill_value": 7},
        {"func": "nanmax", "dtype": np.uint8},
        {"func": "prod", "dtype": np.int8},
    ),
    *_calls(-INTS)({"func": "sum", "dtype": np.uint8}, {"func": "min", "dtype": np.uint64}),
    *_calls(INTS.astype(np.int8) * -1)({"func": "last", "dtype": np.uint8}),
    *_calls(np.array([1, 2**63, 3], dtype=np.uint64))({"func": "max", "dtype": np.int64, "fill_value": -1}),
    *_calls(np.arange(300), ROWS_300)(
        {"func": "len", "dtype": np.int8},
        {"func": "argmax", "dtype": np.int8},
        {"func": "nannunique", "dtype": np.uint8},
        {"func": "sum", "dtype": np.int16},
    ),
    # (the positions and the counts of dates and durations alike)
    *_calls(np.arange(300).astype("M8[D]"), ROWS_300)(
        {"func": "len", "dtype": np.int8}, {"func": "nanargmax", "dtype": np.int8}
    ),
    # a finite fill beyond the range of a float dtype: the one of the caller
    # refuses it - beyond the widest float no dtype holds it
    *_calls(FLOATS)(
        {"func": "first", "fill_value": 1e300, "dtype": np.float32},
        {"func": "mean", "fill_value": -1e39, "dtype": "f4"},
        {"func": "max", "fill_value": 1e5, "dtype": np.float16},
        {"func": "sum", "fill_value": 1e300j, "dtype": np.complex64},
        {"func": "first", "fill_value": 2**1100},
        {"func": "mean", "fill_value": -65520.0, "dtype": np.float16},
    ),
    *_calls(INTS)({"func": "sum", "fill_value": 2**1100}, {"func": "mode", "fill_value": -(2**1100)}),
    # sort, topk and array take no dtype, the one of the values neither, object neither
    *_calls(INTS)(
        {"func": "sort", "dtype": np.float32},
        {"func": "sort", "dtype": np.int64},
        {"func": "topk", "k": 1, "dtype": np.float32},
        {"func": "topk", "dtype": np.int64, "fill_value": 1.5},
        {"func": "array", "dtype": np.float64},
        {"func": "array", "dtype": np.int64},
    ),
    *_calls(FLOATS)({"func": "sort", "dtype": object}, {"func": "array", "dtype": object}),
    *_calls(DATES)(
        {"func": "sort", "dtype": np.int64},
        {"func": "topk", "dtype": "M8[D]"},
        {"func": "array", "dtype": "M8[D]"},
        {"func": "topk", "dtype": "O"},
        {"func": "array", "dtype": "O"},
    ),
    *_calls(STRINGS)({"func": "sort", "dtype": "U5"}, {"func": "array", "dtype": "U5"}),
    # an object answer is a callable's alone
    *[
        (GROUP_IDX, values, {"func": func, "dtype": dtype})
        for func in ("sum", "max", "first", "mode", "mean", "argmax", "len", "any", "cumsum")
        for values in (INTS, FLOATS)
        for dtype in (object, "O")
    ],
    *_calls(DATES)({"func": "max", "dtype": object}, {"func": "nanlen", "dtype": object}),
    *_calls(STRINGS)({"func": "first", "dtype": object}),
    # the dtype against the kind of the answer
    *_calls(INTS)(
        {"func": "argmax", "dtype": np.uint8},
        {"func": "argmax", "dtype": np.float64},
        {"func": "nanargmin", "dtype": "m8[s]"},
        {"func": "len", "dtype": "m8[s]"},
        {"func": "nunique", "dtype": np.float64},
        {"func": "nanlen", "dtype": np.float32},
        {"func": "any", "dtype": np.int64},
        {"func": "nanany", "dtype": np.int8},
        {"func": "sum", "dtype": bool},
        {"func": "sum", "dtype": "U3"},
        {"func": "sum", "dtype": "M8[D]"},
    ),
    *_calls(FLOATS)({"func": "max", "dtype": "m8[s]"}),
    # bool holds flags handed out, not numbers handed out (also of a list, of no dtype before it is read), dates
    # handed out keep their dtype (of a list as well), and no result of flags that is no flag; sort, topk and array
    # take no dtype
    *_calls(INTS)({"func": "first", "dtype": bool}, {"func": "nancummax", "dtype": bool}),
    *_calls(FLOATS)({"func": "mode", "dtype": bool}),
    *_calls([1, 2, 3])({"func": "max", "dtype": bool}),
    *_calls(DATES)({"func": "max", "dtype": bool}),
    *_calls(list(DURATIONS))({"func": "first", "dtype": bool}),
    *_calls(BOOLS)(
        {"func": "cumsum", "dtype": bool},
        {"func": "mean", "dtype": bool},
        {"func": "argmax", "dtype": bool},
        {"func": "sort", "dtype": bool},
        {"func": "topk", "dtype": bool},
        {"func": "array", "dtype": bool},
    ),
    # the fill of a flag
    *_calls(INTS)(
        {"func": "any", "fill_value": 2.0},
        {"func": "allnan", "fill_value": 0.5},
        {"func": "any", "fill_value": -1},
        {"func": "nanall", "fill_value": 2},
        {"func": "all", "fill_value": 0.5, "dtype": bool},
    ),
    # dates and durations
    *_calls(DATES)(
        {"func": "argmax", "dtype": np.uint8},
        {"func": "len", "dtype": "M8[D]"},
        {"func": "max", "fill_value": 1.5, "dtype": np.int64},
        {"func": "max", "fill_value": np.timedelta64(5, "s")},
        {"func": "any", "fill_value": 2.0},
        # a date is no flag, and no sequence one value
        {"func": "anynan", "fill_value": np.datetime64(1, "s")},
        # an answer of dates keeps their dtype: no ticks, no other unit
        {"func": "last", "dtype": np.int64},
        {"func": "mean", "dtype": np.float64},
        {"func": "first", "fill_value": 7, "dtype": "M8[s]"},
    ),
    *_calls(DURATIONS)(
        {"func": "max", "dtype": "M8[s]"},
        {"func": "argmax", "fill_value": np.timedelta64(5, "s")},
        {"func": "max", "dtype": np.int64},
        # a fill the unit of the values holds no whole number of ticks of,
        # which their unit would cut
        {"func": "sum", "fill_value": np.timedelta64(1500, "ms")},
    ),
    *_calls(DATES)({"func": "max", "fill_value": np.datetime64(36, "h")}),
    # a date or a duration is no number
    *_DATE_FILLS_OF_NUMBERS,
    *_DURATION_FILLS_OF_NUMBERS,
    # a date or a duration is no complex number, and no position or count whatever the values
    *_calls(COMPLEX)(
        {"func": "sum", "fill_value": np.datetime64(7, "D")},
        {"func": "len", "fill_value": np.timedelta64(7, "s")},
    ),
    *_calls(STRINGS)(
        {"func": "len", "fill_value": np.datetime64(7, "D")},
        {"func": "nanargmax", "fill_value": np.timedelta64(7, "s")},
    ),
    # a fill whose tick in the unit of the values is beyond int64, refused
    # before numpy casts it: numpy before 2.5 wraps a duration silently, every
    # numpy a date of months
    *_calls(DURATIONS.astype("m8[ns]"))({"func": "max", "fill_value": np.timedelta64(2**62, "s")}),
    *_calls(DATES.astype("M8[ns]"))(
        {"func": "max", "fill_value": np.datetime64(2**40, "M")},
        {"func": "max", "fill_value": np.datetime64(-(2**40), "M")},
    ),
    # a fill near the lower end of int64, inside the range of the seconds but no whole second: lossy,
    # not out of range, where numpy's cast back overflows
    *_calls(DURATIONS)({"func": "max", "fill_value": np.timedelta64(-(2**63) + 1, "ms")}),
    # byte strings are no values: they are decoded into strings first
    *_calls(np.array([b"a", b"bb", b"c"]))({"func": "topk", "k": 2}, {"func": "first"}),
    # strings are counted, ordered and handed out, nothing is computed of them
    *_calls(STRINGS)({"func": "sum"}, {"func": "anynan"}),
    # a tick beyond int64, which the ticks of dates and durations widen for
    # no fill
    *_calls(DATES, NEGATIVE, skip_negative_idx=True)(
        {"func": "topk", "fill_value": -(2**70)},
        {"func": "max", "fill_value": 2**63},
        # and a position or a count beyond intp
        {"func": "argmax", "fill_value": 2**63},
    ),
    *_calls(DATES)({"func": "len", "fill_value": 2**63}),
    # strings: handed out in a dtype of strings as wide as they are
    *_calls(STRINGS)(
        {"func": "first", "fill_value": 0},
        {"func": "first", "dtype": "U1"},
        {"func": "first", "dtype": np.float64},
        {"func": "len", "dtype": "U5"},
    ),
    # a call wrong twice: the fill, the dtype and the arguments of the
    # function come before the input
    *_calls(FLOATS[:2])(
        {"func": "argmax", "fill_value": 2.5},
        {"func": "len", "fill_value": 2.5},
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
        {"func": "any", "dtype": np.int64},
        {"func": "quantile", "q": 2},
        {"func": "nanpercentile", "q": 200},
        {"func": "topk", "k": -1},
        {"func": "argmax", "fill_value": 2.5, "skip_negative_idx": True},
        {"func": np.ptp, "fill_value": 1.5, "dtype": np.int64},
        {"func": lambda values: values.max(), "fill_value": 1.5, "dtype": np.int64},
        {"func": "array", "fill_value": 1.5, "dtype": np.int64},
        # the input alone
        {"func": "sum"},
    ),
    *_calls(FLOATS, NEGATIVE)(
        {"func": "argmax", "fill_value": 2.5},
        {"func": "quantile", "method": "cubic"},
        {"func": "sum"},
    ),
    *_calls(INTS, NEGATIVE)(
        {"func": "sum", "fill_value": 300, "dtype": np.int8},
        {"func": lambda values: values.max(), "fill_value": 1.5, "dtype": np.int8, "skip_negative_idx": True},
    ),
    *_calls(FLOATS, np.array([0, 1, 5]))(
        {"func": "argmax", "fill_value": 2.5, "size": 3},
        {"func": "sum", "size": 3},
    ),
    *_calls(np.array([], dtype=float), np.array([], dtype=int))({"func": "argmax", "fill_value": 2.5}),
    *_calls(FLOATS, np.array([[0, -1, 1], [0, 0, 1]]))({"func": "argmax", "fill_value": 2.5, "size": (2, 2)}),
    # a list numpy reads as objects is read with the input, after the fill: a wrong fill is refused first; an
    # object array is refused by its dtype first
    *_calls([Decimal(1), 2.0, 3.0])({"func": "len", "fill_value": 2.5}, {"func": "argmax", "fill_value": 2.5}),
    *_calls(np.array([Decimal(1), 2.0, 3.0], dtype=object))({"func": "len", "fill_value": 2.5}),
    # a list of values has no dtype before its validation: the kind of a fill
    # is asked after its length
    *_calls([1.0, 2.0])(
        {"func": "argmax", "fill_value": 2.5},
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
    ),
    *_calls([1.0, 2.0, 3.0])(
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
        {"func": "argmax", "fill_value": np.datetime64(1, "D")},
    ),
    # a result of strings holds strings alone, of a named function and of a callable of the caller alike: none
    # cut to a narrower dtype of strings asked for, held as bytes or read as numbers, no number beside them, and no
    # date or duration as their fill
    *_calls(["a", "bb", "c"])(
        {"func": "first", "dtype": "U1"},
        {"func": "first", "fill_value": np.datetime64(1, "D")},
        {"func": "first", "fill_value": np.timedelta64(1, "s")},
        {"func": lambda values: values[-1], "dtype": "U1"},
        {"func": lambda values: values[-1], "dtype": "S2"},
        {"func": lambda values: str(len(values)), "dtype": int},
        {"func": lambda values: values[0], "fill_value": 0},
        {"func": lambda values: values[0] if len(values) > 1 else 1},
        {"func": lambda values: values[0] if len(values) > 1 else 1, "dtype": "U5"},
    ),
    *_EMPTY_SEQUENCE_FILLS_OF_STRINGS,
    *_FILLS_TAKEN_BY_NONE,
    # a result of dates or durations holds dates or durations of one unit alone, of a callable of the caller as of
    # first of them: a fill that names none, a fill of another unit it does not hold, a fill of the other kind; a
    # number (also in a dtype of dates asked for), a duration or a date of another unit beside dates, a number
    # beside durations
    *_calls(DATES)(
        {"func": lambda values: values[0], "fill_value": 1.5},
        {"func": lambda values: values[0], "fill_value": np.datetime64(36, "h")},
        {"func": lambda values: values[0] if len(values) > 1 else 1},
        {"func": lambda values: values[0] if len(values) > 1 else 1, "dtype": "M8[D]"},
        {"func": lambda values: values[0] if len(values) > 1 else np.timedelta64(1, "D")},
        {"func": lambda values: values[0] if len(values) > 1 else values[0].astype("M8[s]")},
    ),
    *_calls(DURATIONS)(
        {"func": lambda values: np.datetime64(0, "s") + values[0], "fill_value": np.timedelta64(1, "s")},
        # the results decide the kind of the fill, not the values: a duration fill of numbers made of durations
        {"func": lambda values: len(values), "fill_value": np.timedelta64(1, "s")},
        {"func": lambda values: values[0] if len(values) > 1 else 1},
    ),
    # a dtype asked for of a callable of the caller is one of the kind of its results, as of first of them: numbers
    # take no string, date or duration (of a function compiled with numba as well) and no bool, dates no number,
    # string, duration or date of another unit
    *_calls(INTS)(
        {"func": lambda values: len(values), "dtype": "U5"},
        {"func": nb.njit(lambda values: len(values)), "dtype": "U5"},
        {"func": lambda values: len(values), "dtype": "M8[D]"},
        {"func": lambda values: len(values), "dtype": bool},
    ),
    *_calls(DATES)(
        {"func": lambda values: values[-1], "dtype": float},
        {"func": lambda values: values[-1], "dtype": "U30"},
        {"func": lambda values: values[-1], "dtype": "m8[D]"},
        {"func": lambda values: values[-1], "dtype": "M8[s]"},
    ),
    # floats take no integer dtype, complex numbers no integer and no real one, and an integer dtype holds every
    # integer result (numba narrows int64 results into int8 after its loop, and hands uint64 to numpy)
    *_calls(FLOATS)({"func": lambda values: values[-1], "dtype": int}),
    *_calls(COMPLEX)(
        {"func": lambda values: values[-1], "dtype": int}, {"func": lambda values: values[-1], "dtype": float}
    ),
    *_calls(INTS * 100)({"func": lambda values: values[-1], "dtype": np.int8}),
    *_calls(-INTS)({"func": lambda values: values[-1], "dtype": np.uint64}),
    # an answer larger than the memory of the machine, refused before it is
    # allocated: of a label, of a size, of the rows of k of a topk, of a label
    # of uint64 beyond int64 (the compiled count of numba sees it before any cast)
    *_calls(FLOATS[:2], np.array([0, 2**50]))({"func": "sum"}, {"func": "mean"}),
    *_calls(FLOATS[:2], np.array([0, 1]))({"func": "sum", "size": 2**50}),
    *_calls(FLOATS[:2], np.array([0, 2**20]))({"func": "topk", "k": 2**30}),
    *_calls(FLOATS[:2], np.array([0, 2**63], dtype=np.uint64))({"func": "sum"}),
    # a label beyond a size that is beyond the memory: the label is the complaint
    *_calls(FLOATS[:2], np.array([0, 2**51]))({"func": "sum", "size": 2**50}),
    # of a callable of the caller, whose groups are collected before it answers
    *_calls(FLOATS[:2], np.array([0, 2**50]))({"func": lambda values: values.max()}),
    # a fill of the caller the answers of a callable do not hold, known after it has run: a complex fill of
    # integers, a nan among flags
    *_calls(INTS)(
        {"func": lambda values: values[0], "fill_value": 1j},
        {"func": lambda values: len(values) > 1, "fill_value": np.nan},
    ),
    # no group has a value and the callable refuses none: a float result holds no complex fill
    *_calls(FLOATS[:0], GROUP_IDX[:0])({"func": lambda values: values[0], "fill_value": 1j, "size": 2}),
    # of labels of two dimensions with no column, by their size
    *_calls(FLOATS[:0], np.empty((2, 0), dtype=int))({"func": "sum", "size": _SIZE_BEYOND_THE_MEMORY}),
    # labels of two dimensions with no row name no dimension of the result
    *_calls(FLOATS[:0], np.empty((0, 0), dtype=int))({"func": "sum", "size": ()}, {"func": "sum"}),
    *_calls(FLOATS, np.empty((0, 3), dtype=int))({"func": "sum"}),
    # a size counts groups, as a shape of numpy: a float is none, also a whole one, and neither is a flag
    *_calls(FLOATS, size=3.0)({"func": "sum"}, {"func": "cumsum"}, {"func": lambda values: values[0]}),
    *_calls(FLOATS)({"func": "sum", "size": np.float64(3)}, {"func": "sum", "size": np.array(3.0)}),
    *_calls(FLOATS)({"func": "sum", "size": True}),
    *_calls(DATES)({"func": "max", "size": 3.0}),
    # before the labels and before what the function asks of the values
    *_calls(FLOATS, GROUP_IDX.astype(float), size=3.0)({"func": "sum"}),
    *_calls(np.array([b"a", b"bb", b"c"]), size=3.0)({"func": "first"}),
    *_calls(STRINGS, size=3.0)({"func": "sum"}),
    *_calls(FLOATS[:2], np.array([[0, 1], [0, 1]]))(
        {"func": "sum", "size": (3.0, 2)},
        {"func": "sum", "size": (np.float32(3), 2)},
        {"func": "sum", "size": (2, True)},
    ),
    # the spreads of integers whose deviations int64 would not hold: the span of the values of the call, also where
    # those of every group are narrower
    *_calls(SPAN_BEYOND_INT64, np.array([0, 1]))({"func": "var"}, {"func": "nanstd"}),
    *_calls(SPAN_BEYOND_INT64_UNSIGNED, np.array([0, 1]))({"func": "std"}),
    # a dtype of a non-native byte order, of a named function and of a callable of the caller alike
    *_calls(INTS, dtype=">f8")({"func": "sum"}, {"func": lambda values: values[0]}),
    *_calls(INTS, dtype=np.dtype(">i4"))({"func": "argmax"}),
    *_calls(DATES, dtype=">M8[D]")({"func": "max"}),
    *_calls(STRINGS, dtype=">U5")({"func": "first"}),
]
# (stage 1 of the rebuild: the rows not rebuilt yet, as rows)
_REFUSED_CALLS = [
    row
    if hasattr(row, "marks")
    else _call(row[1], row[2]["func"], row[0], **{k: v for k, v in row[2].items() if k != "func"})
    for row in _REFUSED_CALLS_STAGE_1
]

# the calls of the sweep the reference answers
_ANSWERED_CALLS = [
    # a fill of the type of the dtype asked for, and in its range
    *_calls(INTS)(
        {"func": "sum", "fill_value": 100, "dtype": np.int8},
        {"func": "sum", "fill_value": 1, "dtype": np.float32},
        {"func": "max", "fill_value": -128, "dtype": np.int8},
    ),
    *_calls(FLOATS)({"func": "mean", "fill_value": 1.5, "dtype": np.complex128}),
    # a real result asked for in a complex dtype: its fill keeps the imaginary part
    *_calls(INTS)(
        {"func": "sumofsquares", "dtype": np.complex128, "fill_value": 1j},
        {"func": "nansumofsquares", "dtype": np.complex128, "fill_value": np.complex128(1j)},
    ),
    *_calls(FLOATS, dtype=np.complex128, fill_value=2 + 1j)(
        {"func": "var"}, {"func": "nanstd"}, {"func": "skew"}, {"func": "nankurt"}, {"func": "max"}
    ),
    *_calls(FLOATS, NEGATIVE, skip_negative_idx=True, dtype=np.complex128, fill_value=2 + 1j)({"func": "cummin"}),
    # (a nan among the values, and flags: each is cast into the complex dtype before the extreme)
    *_calls(np.array([1.0, np.nan, 3.0]), dtype=np.complex128, fill_value=2 + 1j)(
        {"func": "nanmin"}, {"func": "nancummax"}
    ),
    *_calls(BOOLS, dtype=np.complex128, fill_value=2 + 1j)({"func": "max"}, {"func": "min"}),
    # a real result of real values asked for in a complex dtype is computed in the complex dtype whose parts
    # hold them: float64 values that float32 does not tell apart are not rounded first, the result rounded once
    *_calls(np.array([2.0**24 + 1, 2.0**24 + 3, 5.0]), dtype=np.complex64)({"func": "var"}, {"func": "nanstd"}),
    # real values in python's complex, pure python's half of the products of real values in a complex dtype
    # (_CALLS_COMPUTED_IN_RESULT_DTYPE): real products, the imaginary part of a nan or an infinity 0
    *_calls(np.array([np.nan, 2.0, np.inf, 2.0]), np.array([0, 0, 1, 1]), dtype=complex)(
        {"func": "prod"}, {"func": "cumprod"}, {"func": "nanprod"}, {"func": "nancumprod"}
    ),
    # the default fill of the dtype asked for, a python type as the dtype
    *_calls(INTS)(
        {"func": "first", "dtype": np.int16},
        {"func": "max", "dtype": np.float64},
        {"func": "sum", "dtype": int},
        {"func": "max", "dtype": float},
        {"func": "sum", "dtype": complex},
    ),
    # a number is decided by its value: a whole float among integers
    # asked for, a complex number without an imaginary part among real
    # values
    *_calls(INTS)(
        {"func": "sum", "fill_value": 3.0, "dtype": np.int64},
        {"func": "max", "fill_value": np.float32(-128.0), "dtype": np.int8},
        {"func": "max", "fill_value": 3 + 0j},
        {"func": "max", "fill_value": 3.5 + 0j},
        {"func": "allnan", "fill_value": 1.0},
    ),
    # (of a skipped row of a result per row, the dtype asked for as a scalar type)
    *_calls(BOOLS, NEGATIVE, skip_negative_idx=True)({"func": "cumsum", "fill_value": 1 + 0j, "dtype": np.int64}),
    # and as the fill of a position or a count, of numbers and of dates alike
    *_WHOLE_POSITION_FILLS_OF_NUMBERS,
    *_WHOLE_POSITION_FILLS_OF_DATES,
    *_calls(FLOATS)(
        {"func": "sum", "fill_value": 5 + 0j}, {"func": "first", "fill_value": 5 - 0j, "dtype": np.float32}
    ),
    # a narrower integer dtype holds the answer: computed in the
    # derived dtype, its range checked, cast - a fill it holds as well
    *_calls(INTS)(
        {"func": "sum", "dtype": np.int8},
        {"func": "cumsum", "dtype": np.uint8},
        {"func": "max", "dtype": np.int8, "fill_value": -128},
        {"func": "prod", "dtype": np.uint16},
        {"func": "sumofsquares", "dtype": np.int8},
    ),
    *_calls(INTS * 40)({"func": "max", "dtype": np.int8}, {"func": "nancumsum", "dtype": np.int16}),
    *_calls(INTS.astype(np.int8))({"func": "max", "dtype": np.uint8, "fill_value": 200}),
    *_calls(UINTS64)({"func": "max", "dtype": np.int64, "fill_value": -1}, {"func": "first", "dtype": np.int8}),
    *_calls(BOOLS)({"func": "sum", "dtype": np.uint8}, {"func": "nancumsum", "dtype": np.int8}),
    *_calls(np.arange(300) % 100, ROWS_300)(
        {"func": "argmax", "dtype": np.int8},
        {"func": "nunique", "dtype": np.int8},
        {"func": "max", "dtype": np.int8},
    ),
    *_calls(np.ones(300, dtype=np.int8), ROWS_300)({"func": "sum", "dtype": np.int16}),
    # the default fill of an absent group in the derived dtype, not in the type of the default
    *_calls(FLOATS)({"func": "sum"}),
    *_calls(BOOLS)({"func": "first"}),
    # flags handed out in bool, the dtype they have without one, with its default fill and one of the caller
    *[
        (group_idx, BOOLS, {"func": func, "dtype": bool, **fill, **kwargs})
        for func, group_idx, kwargs in _FILLING
        if func not in _COMPUTING and func not in ("sort", "topk")
        for fill in ({}, {"fill_value": True})
    ],
    *_calls([True, False, True])({"func": "last", "dtype": bool}),
    # the moments of floats in their dtype, as their variance; the squares of unsigned integers in uint64, as
    # their sum, which holds the largest fill of uint64
    *_calls(FLOATS32)({"func": "skew"}),
    *_calls(FLOATS16)({"func": "nankurt"}),
    *_calls(FLOATS.astype(np.longdouble))({"func": "kurt"}),
    # the moments are computed in float64 and rounded once: their running means are halves float32 does not hold
    *_calls(MOMENTS_OF_HALVES, ROWS_4)(
        {"func": "skew", "dtype": np.float32},
        {"func": "nankurt", "dtype": np.float32},
        {"func": "kurt", "dtype": np.complex64},
    ),
    *_calls(MOMENTS_OF_HALVES32, ROWS_4)({"func": "kurt"}, {"func": "nanskew"}),
    *_calls(NOT_IN_FLOAT32, ROWS_4, dtype=np.float32)(
        *[{"func": func} for func in ("sum", "nanprod", "mean", "nantrapezoid", "sumofsquares", "cumsum", "nancumprod")]
    ),
    *_calls(NOT_IN_FLOAT32.astype(np.int64), ROWS_4, dtype=np.float32)(
        {"func": "sum"}, {"func": "mean"}, {"func": "cumsum"}
    ),
    *_calls(ROUNDED_TWICE, np.array([0, 1, 1]), dtype=np.float32)({"func": "sum"}, {"func": "max"}),
    *_calls(ROUNDED_TWICE, np.array([0, 1, 1]), dtype=np.complex64)({"func": "sum"}, {"func": "max"}),
    *_calls(SQUARES_BEYOND_INT64)({"func": "sumofsquares", "dtype": np.float32}),
    *_calls(SQUARES_BEYOND_INT64.astype(np.uint64))({"func": "nansumofsquares", "dtype": np.complex64}),
    *_calls(NOT_IN_FLOAT32 * (1 + 1j), ROWS_4, dtype=np.complex64)(
        {"func": "sum"}, {"func": "mean"}, {"func": "cumsum"}, {"func": "sumofsquares"}
    ),
    # real values asked for in complex64: computed in complex128 and rounded once
    *_calls(NOT_IN_FLOAT32, ROWS_4, dtype=np.complex64)(
        {"func": "sum"}, {"func": "mean"}, {"func": "nantrapezoid"}, {"func": "nancumprod"}, {"func": "sumofsquares"}
    ),
    *_calls(NOT_IN_FLOAT32.astype(np.int64), ROWS_4, dtype=np.complex64)({"func": "nansum"}, {"func": "cumsum"}),
    # float32 values asked for in float16, and float16 values, which numba widens to float32 (it has no
    # float16): computed in float32 and rounded once
    *_calls(NOT_IN_FLOAT16, ROWS_4, dtype=np.float16)({"func": "sum"}, {"func": "mean"}),
    *_calls(NOT_IN_FLOAT16.astype(np.float16), ROWS_4, dtype=np.float16)({"func": "max"}, {"func": "trapezoid"}),
    *_calls(SPREAD_OF_SQUARES_BEYOND_FLOAT16, ROWS_4, dtype=np.float16)({"func": "var"}, {"func": "nanstd"}),
    # and in their own dtype; pure python computes on python floats, which hold the squares
    *_calls(SPREAD_OF_SQUARES_BEYOND_FLOAT16, ROWS_4)({"func": "var"}, {"func": "std"}),
    # a running function in float16 as well, from values of every float dtype and integers, its fill in a skipped
    # row; a derived dtype float16 holds (an extreme of int8 values or of flags) is computed in float32
    *[
        call
        for values_dtype in (np.float64, np.float32, np.float16, np.int64)
        for call in _calls(
            np.append(NOT_IN_FLOAT16, 7).astype(values_dtype),
            np.array([0, 0, 0, 0, -1]),
            skip_negative_idx=True,
            dtype=np.float16,
        )({"func": "cumsum"})
    ],
    *_calls(np.append(NOT_IN_FLOAT16, 7), np.array([0, 0, 0, 0, -1]), skip_negative_idx=True, dtype=np.float16)(
        {"func": "nancummin"}
    ),
    *_calls(INTS8, NEGATIVE, skip_negative_idx=True, dtype=np.float16)({"func": "cummax", "fill_value": np.nan}),
    *_calls(BOOLS, dtype=np.float16)({"func": "max"}),
    *_calls(SPREAD_NOT_IN_FLOAT32, ROWS_4, dtype=np.float32)({"func": "var"}, {"func": "nanstd"}),
    *_calls(SPREAD_NOT_IN_FLOAT32 * (1 + 1j), ROWS_4, dtype=np.complex64)({"func": "var"}, {"func": "nanstd"}),
    *_calls(np.append(NOT_IN_FLOAT32, 7.0), np.array([0, 0, 0, 0, -1]), skip_negative_idx=True, dtype=np.float32)(
        {"func": "nansum"}, {"func": "cumprod"}
    ),
    # a dtype of the native byte order spelled out, of no byte order
    *_calls(INTS, dtype="=f8")({"func": "sum"}),
    *_calls(INTS, dtype="|b1")({"func": "any"}),
    *_calls(UINTS8)({"func": "sumofsquares"}),
    *_calls(UINTS64)({"func": "nansumofsquares", "fill_value": 2**64 - 1}),
    # the derived dtype: a nan and a fraction take the integers to floats, in
    # every function - a fill is never cut
    *_calls(INTS)({"func": "sum", "fill_value": np.nan}, {"func": "mode", "fill_value": np.inf}),
    *[
        (group_idx, values, {"func": func, "fill_value": fill_value, **kwargs})
        for func, group_idx, kwargs in _FILLING
        for values in (INTS, INTS8)
        for fill_value in (1.5, 0.1)
    ],
    # (an answer per row holds the fill where it fills no row, too)
    *_calls(INTS)({"func": "cumsum", "fill_value": 1.5}),
    # a finite fill beyond the range of a float dtype: a derived one widens,
    # and a fill that rounds is held
    *[
        (group_idx, FLOATS32, {"func": func, "fill_value": 1e300, **kwargs})
        for func, group_idx, kwargs in _FILLING
        if func in ("first", "max", "sum", "mode", "topk", "cumsum")
    ],
    *_calls(FLOATS32)({"func": "mean", "fill_value": -1e300}, {"func": "var", "fill_value": 1e39}),
    *_calls(FLOATS.astype(np.complex64))({"func": "first", "fill_value": 1e300j}),
    # an extreme of float32 values asked for in float64, a nan among them: computed in float32 where it holds
    # the fill (the default, 0.5), in float64 where it does not (0.1 rounds, 1e300 is beyond it)
    *[
        (
            group_idx,
            np.array([np.nan, 1.5, 3.0], dtype=np.float32),
            {"func": func, **fill, **kwargs, "dtype": np.float64},
        )
        for func, group_idx, kwargs in _FILLING
        if func.removeprefix("nan").removeprefix("cum") in ("min", "max")
        for fill in ({}, {"fill_value": 0.5}, {"fill_value": 0.1}, {"fill_value": 1e300})
    ],
    *_calls(FLOATS)(
        {"func": "max", "fill_value": 0.1, "dtype": np.float32},
        {"func": "first", "fill_value": 3.4028235e38, "dtype": np.float32},
        {"func": "min", "fill_value": np.inf, "dtype": np.float32},
    ),
    # a whole number out of the range of integers handed out: wider integers -
    # a 0-d array is the scalar it holds
    *_calls(INTS8)(
        {"func": "max", "fill_value": 300},
        {"func": "topk", "k": 2, "fill_value": -200},
        {"func": "max", "fill_value": np.array(300)},
    ),
    *_calls(UINTS8)({"func": "first", "fill_value": -1}, {"func": "mode", "fill_value": 300}),
    *_calls(FLOATS16)({"func": "nanmax", "fill_value": 1e30}, {"func": "first", "fill_value": 65519.0}),
    # a python integer beyond 64 bits fills floats as the float it is
    *[(GROUP_IDX, FLOATS, {"func": func, "fill_value": 2**70}) for func in ("mean", "median", "var", "sum", "max")],
    # the dtype of the kind of the answer, and the default of a position
    *_calls(INTS)(
        {"func": "argmax", "dtype": np.int32},
        {"func": "argmin", "fill_value": 255, "dtype": np.uint8},
        {"func": "len", "fill_value": True, "dtype": np.int16},
    ),
    # the fill of a flag, a flag in every backend
    *_calls(INTS)(
        {"func": "any", "fill_value": 1},
        {"func": "all", "fill_value": np.True_, "dtype": bool},
        {"func": "anynan", "fill_value": False},
    ),
    # dates and durations
    *_calls(DATES)(
        {"func": "max", "fill_value": np.datetime64(5, "D")},
        {"func": "argmax", "dtype": np.int32},
        {"func": "len", "dtype": np.int16},
    ),
    *_calls(DURATIONS)({"func": "sum", "fill_value": np.timedelta64(5, "s")}),
    # the last whole second the nanoseconds of int64 hold
    *_calls(DURATIONS.astype("m8[ns]"))({"func": "max", "fill_value": np.timedelta64(9223372036, "s")}),
    # fills of another unit the unit of the values holds exactly, near the lower end of int64 or of a
    # unit with a count, read exactly where numpy's casts overflow
    *_calls(DURATIONS.astype("m8[ns]"))({"func": "max", "fill_value": np.timedelta64(-9223372036, "s")}),
    *_calls(DATES.astype("M8[ns]"))({"func": "max", "fill_value": np.datetime64("1677-09-22", "D")}),
    *_calls(DURATIONS.astype("m8[7s]"))({"func": "max", "fill_value": np.timedelta64(7 * 2**60, "2s")}),
    # dates of a unit with a count that numpy neither hashes nor prints (an OverflowError): the last
    # tick of int64, and 2**47 whole days in ticks of two seconds as a fill of days
    *_calls(DATES.astype("M8[2s]"))({"func": "max", "fill_value": np.datetime64(2**63 - 1, "2s")}),
    *_calls(DATES)({"func": "max", "fill_value": np.datetime64(43200 * 2**47, "2s")}),
    # the fill and the dtype of dates the sweep along an axis does not ask
    # (``test_temporal_axis``): a fill in another unit, and the dtype of the
    # values, the one an answer of them takes
    *_calls(DATES)(
        {"func": "max", "fill_value": np.datetime64(48, "h")},
        {"func": "mean", "dtype": "M8[D]"},
    ),
    # the skipped rows of a running answer hold a fill of a finer unit, read
    # in the unit of the values
    *_calls(DURATIONS, NEGATIVE, skip_negative_idx=True)({"func": "cumsum", "fill_value": np.timedelta64(7000, "ms")}),
    *_calls(DATES, NEGATIVE, skip_negative_idx=True)({"func": "nancummin", "fill_value": np.datetime64(48, "h")}),
    # the mean of ticks float64 does not hold: exact, cut towards zero
    *_calls((2**62 + np.array([1, 2, 4])).view("M8[ns]"))({"func": "mean"}),
    # a duration of another unit among durations of numpy's generic unit: its
    # ticks
    *_calls(INTS.astype("m8"))({"func": "max", "fill_value": np.timedelta64(5, "s")}),
    # strings: handed out in a dtype of strings as wide as they are, ordered,
    # and widened for a longer fill
    *_calls(STRINGS)(
        {"func": "first", "dtype": "U5", "fill_value": "zz"},
        {"func": "max", "fill_value": "long string"},
        {"func": "nanmin"},
        {"func": "topk", "k": 2, "fill_value": "long string"},
    ),
    # a group of the array without values holds the empty array, its default given in either spelling
    *_calls(FLOATS)({"func": "array"}, {"func": "array", "fill_value": []}),
    # a skipped row of the sort keeps its own value, its default given in either spelling
    *_calls(STRINGS, NEGATIVE, skip_negative_idx=True)({"func": "sort"}, {"func": "sort", "fill_value": []}),
    *_calls(INTS8, NEGATIVE, skip_negative_idx=True)({"func": "sort", "reverse": True}),
    *_calls(DATES, NEGATIVE, skip_negative_idx=True)({"func": "sort"}),
    # the running product of flags is one of integers, like numpy's
    *_calls(BOOLS)({"func": "nancumprod"}),
    # a result per row has no cell per group: a label far beyond the rows of the call asks for no memory
    *_calls(FLOATS, SPARSE_LABELS)({"func": "cumsum"}, {"func": "sort"}),
    # a size of an integer of numpy counts groups as a python int does
    *_calls(FLOATS)({"func": "sum", "size": np.uint8(4)}),
    # the moments of integers float64 does not tell apart: those of their exact deviations from the mean
    *_calls(CLOSE_BEYOND_2_53, ROWS_4)({"func": "skew"}, {"func": "kurt"}, {"func": "nanskew"}, {"func": "nankurt"}),
    *_calls(CLOSE_BEYOND_2_53_UNSIGNED, ROWS_4)({"func": "kurt"}),
    *_calls(JUST_BEYOND_2_53_UNSIGNED, np.array([0]))({"func": "skew"}),
    # and a skipped row is in no sum and widens no span: the smallest int64 beside them
    *_calls(np.append(np.iinfo(np.int64).min, CLOSE_BEYOND_2_53), np.array([-1, 0, 0, 0, 0]), skip_negative_idx=True)(
        {"func": "skew"}, {"func": "nankurt"}
    ),
    # the spreads of integers float64 does not tell apart: those of their exact deviations from the first value of
    # the group, also in a wider dtype asked for
    *_calls(CLOSE_BEYOND_2_53, ROWS_4)(
        {"func": "var"}, {"func": "std"}, {"func": "nanvar", "ddof": 1}, {"func": "nanstd"}
    ),
    *_calls(CLOSE_BEYOND_2_53_UNSIGNED, ROWS_4)({"func": "var"}),
    *_calls(CLOSE_BEYOND_2_53, ROWS_4, dtype=np.longdouble)({"func": "var"}),
    # and their span counts no skipped row
    *_calls(SPAN_BEYOND_INT64, np.array([0, -1]), skip_negative_idx=True)({"func": "var"}),
]

# the calls along an axis, measured against the loop of the slices: the
# refused ones and the ones that answer
_REFUSED_CALLS_ALONG_AXIS = [
    (GROUP_IDX, np.ones((2, 4)), {"func": "argmax", "fill_value": 2.5, "axis": 1}),
    (np.zeros(200, dtype=int), np.ones((2, 200), int), {"func": "len", "dtype": np.int8, "axis": 1}),
    (GROUP_IDX, np.ones((4, 2)), {"func": "len", "dtype": np.float64, "axis": 0}),
    (GROUP_IDX, np.ones((2, 3), int), {"func": "sort", "dtype": np.int64, "axis": 1}),
    # a duration names no position and no count, along an axis of two dimensions as well
    *[
        (
            GROUP_IDX,
            np.array([[10, 20, 30]] * 2, dtype="m8[s]"),
            {"func": func, "fill_value": np.timedelta64(5, "s"), "axis": 1},
        )
        for func in ("argmin", "argmax", "nanargmin", "nanargmax", "len", "nunique")
    ],
    # the topk answers a matrix with a row per group: an axis of a value of more dimensions makes labels of more
    # dimensions, refused before anything else
    (np.array([0, 1, 0]), np.zeros((3, 4)), {"func": "topk", "k": 1, "axis": 0}),
    (np.array([0, 1, 0, 0]), np.zeros((3, 4)), {"func": "topk", "k": 1, "axis": -1}),
    # a position of dates beyond intp, which a mark stands in for along an axis
    (GROUP_IDX, np.ones((2, 3), int).astype("M8[D]"), {"func": "argmax", "fill_value": 2**63, "axis": 1}),
    # an answer larger than the memory: the groups along the axis in every cell across it
    (np.array([0, 2**50]), np.ones((3, 2)), {"func": "sum", "axis": 1}),
    # (along an axis that is not the last one, cells beyond int64; a label of uint64 beyond int64)
    (np.array([0, 2**62, 1]), np.ones((3, 2)), {"func": "sum", "axis": 0}),
    (np.array([0, 2**63, 1], dtype=np.uint64), np.ones((2, 3)), {"func": "sum", "axis": 1}),
    (GROUP_IDX, np.ones((2, 3)), {"func": "sum", "dtype": ">f8", "axis": 1}),
    (GROUP_IDX, np.ones((2, 3)), {"func": "sum", "size": 3.0, "axis": 1}),
    # and the spreads of integers the span of every slice
    (np.array([0, 1]), np.array([[SPAN_BEYOND_INT64[0], 0], [0, SPAN_BEYOND_INT64[1]]]), {"func": "var", "axis": 1}),
    # a list numpy reads as objects is read with the input, after the fill
    (GROUP_IDX, [[Decimal(1), 2.0, 3.0], [1.0, 2.0, 3.0]], {"func": "len", "fill_value": 2.5, "axis": 1}),
    # two things wrong: an argument the function does not take before the labels, the memory and the values
    (GROUP_IDX, np.ones((2, 3)), {"func": "sum", "size": 2, "ddof": 1, "axis": 1}),
    (np.array([0, 2**50]), np.ones((3, 2)), {"func": "sum", "ddof": 1, "axis": 1}),
]
_ANSWERED_CALLS_ALONG_AXIS = [
    (GROUP_IDX, np.ones((2, 3)), {"func": "sum", "fill_value": 1.5, "axis": 1}),
    (GROUP_IDX, np.ones((2, 3), int), {"func": "mode", "fill_value": 1.5, "axis": 1}),
    (GROUP_IDX, np.ones((3, 2), int), {"func": "sumofsquares", "fill_value": 0.5, "axis": 0}),
    (NEGATIVE, np.ones((2, 3), int), {"func": "cummax", "fill_value": 1.5, "axis": 1, "skip_negative_idx": True}),
    (GROUP_IDX, np.ones((2, 3), np.float32), {"func": "max", "fill_value": 1e300, "axis": 1}),
    # positions along an axis in a narrower dtype: the ones along the axis,
    # not the ones in the raveled values
    (np.zeros(100, dtype=int), np.arange(200).reshape(2, 100), {"func": "argmax", "dtype": np.int8, "axis": 1}),
    (
        np.zeros(100, dtype=int),
        np.arange(200).reshape(2, 100).astype("M8[D]"),
        {"func": "nanargmin", "dtype": np.int8, "axis": 1},
    ),
    (GROUP_IDX, np.ones((2, 3), int), {"func": "sum", "dtype": np.int8, "fill_value": 3.0, "axis": 1}),
    # labels of two dimensions with no column and no size: no group along the axis
    (np.empty((2, 0), dtype=int), np.ones((2, 0)), {"func": "sum", "axis": 1}),
    (SPARSE_LABELS_ALONG_AXIS, np.ones((3, 2)), {"func": "cumsum", "axis": 0}),
    # an empty dimension beside the axis: no value of the moments of integers
    (GROUP_IDX, np.ones((0, 3), int), {"func": "skew", "axis": 1}),
    # the moments of the integers of every slice from their exact deviations from the mean
    (ROWS_4, np.stack([CLOSE_BEYOND_2_53, -CLOSE_BEYOND_2_53]), {"func": "skew", "axis": 1}),
    # a narrower float dtype: computed in the derived dtype and rounded once
    *[
        (
            ROWS_4,
            np.stack([NOT_IN_FLOAT32, -NOT_IN_FLOAT32]),
            {"func": func, "dtype": np.float32, "axis": 1},
        )
        for func in ("mean", "nancumsum")
    ],
]


def _named(value):
    """The id of a parameter: values by their dtype, a function by its name."""
    if isinstance(value, np.ndarray):
        return f"{value.dtype}{list(value.shape)}"
    return str(getattr(value, "__name__", value))


def _call_id(call):
    group_idx, values, kwargs = call
    words = [f"{key}={_describe_keyword(value)}" for key, value in kwargs.items()]
    values_word = f"list{len(values)}" if isinstance(values, list) else f"{values.dtype}{values.shape}"
    return f"{values_word}-{np.shape(group_idx)}-" + ",".join(words)


def _is_numba_sparse_call(impl, call):
    """Whether numba is asked for a result per row of labels whose groups the memory does not hold: its kernels
    keep a state with a cell per group, and refuse it."""
    return is_numba(impl) and (call[0] is SPARSE_LABELS or call[0] is SPARSE_LABELS_ALONG_AXIS)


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


def _is_purepy_call_of_temporal_values(impl, call):
    """Whether pure python is asked for dates or durations, which it does not know."""
    return is_purepy(impl) and np.asarray(call[1]).dtype.kind in "mM"


def _is_purepy_of_temporal_values(impl, values):
    """Whether pure python is asked for dates or durations, which it does not know."""
    return is_purepy(impl) and np.asarray(values).dtype.kind in "mM"


def _is_refused_position_fill(kwargs):
    """Whether the call is refused for a fill of a position or a count that is no whole number, which pure python
    refuses before it looks at the values: its keywords are those of a row of the list."""
    return any(kwargs is row.values[3] for row in _REFUSED_POSITION_FILLS)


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


@pytest.mark.parametrize("call", _ANSWERED_CALLS, ids=_call_id)
@deselect_when(
    lambda impl, call: (
        is_numpy_dtype_for_purepy(impl, call[2].get("dtype"))
        or _is_purepy_call_of_temporal_values(impl, call)
        or _is_numba_sparse_call(impl, call)
    ),
    reason="pure python takes python number types alone and knows no dates or durations; the numba kernels keep a "
    "cell per group for a result per row",
)
def test_backend_matches_the_reference(impl, call):
    """Every backend answers what the group loop answers, in the same dtype."""
    group_idx, values, kwargs = call
    _assert_same_result_and_dtype(
        impl,
        impl.aggregate(group_idx, values, **kwargs),
        aggregate_ref(group_idx, values, **kwargs),
    )


@not_purepy("pure python takes no axis")
@pytest.mark.parametrize("call", _REFUSED_CALLS_ALONG_AXIS, ids=_call_id)
def test_backend_along_an_axis_refuses_what_the_reference_refuses(impl, call):
    """The same refusals along an axis, against the loop of the slices."""
    group_idx, values, kwargs = call
    assert_refuses_alike(
        lambda: impl.aggregate(group_idx, values, **kwargs),
        lambda: aggregate_ref_along_axis(group_idx, values, **kwargs),
    )


@not_purepy("pure python takes no axis")
@pytest.mark.parametrize("call", _ANSWERED_CALLS_ALONG_AXIS, ids=_call_id)
@deselect_when(_is_numba_sparse_call, reason="the numba kernels keep a cell per group for a result per row")
def test_backend_along_an_axis_matches_the_reference(impl, call):
    """The same answers along an axis, against the loop of the slices."""
    group_idx, values, kwargs = call
    _assert_same_result_and_dtype(
        impl, impl.aggregate(group_idx, values, **kwargs), aggregate_ref_along_axis(group_idx, values, **kwargs)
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
_CALLS_COMPUTED_IN_RESULT_DTYPE = [
    *[
        (np.array([0, 0, 1, 0]), values, {"func": func, "dtype": dtype})
        for values in _REAL_VALUES_IN_A_COMPLEX_DTYPE
        for func in ("prod", "cumprod", "nanprod", "nancumprod")
        for dtype in (np.complex64, np.complex128)
    ],
    *[
        (np.array([0, 0, 1, 0]), _NAN_AMONG_REALS, {"func": func, "dtype": dtype, **kwargs})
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
    # an infinity at an end of a group, and a group of one value
    *_calls(np.array([np.inf, 2.0, 3.0]), np.array([0, 0, 1]), dtype=np.complex128)(
        {"func": "mean"},
        {"func": "median"},
        {"func": "quantile", "q": 0.75},
        {"func": "percentile", "q": 50},
        {"func": "trapezoid"},
        {"func": "nantrapezoid"},
    ),
    # a complex fill of a real product: the groups and rows without a value take it
    *_calls(_NAN_AMONG_REALS, np.array([0, 0, 2, -1]), dtype=np.complex128, fill_value=1 + 2j, skip_negative_idx=True)(
        {"func": "prod"}, {"func": "cumprod"}
    ),
    *_calls(BEYOND_2_53, np.array([0, 0, 0, 2]))(
        {"func": "sum", "fill_value": 1.5},
        {"func": "nansum", "fill_value": 0.5},
        {"func": "prod", "fill_value": 1.5},
        {"func": "sum", "dtype": np.float64},
    ),
    *_calls(BEYOND_2_53, np.array([0, 0, 0, -1]), skip_negative_idx=True)(
        {"func": "cumsum", "fill_value": 1.5}, {"func": "cumprod", "fill_value": 1.5}
    ),
    # narrower values folded into the answer by ``ufunc.at``, cast to its
    # dtype once before (a product int8 does not hold)
    *_calls(np.array([100, -3, 5, 7], dtype=np.int8), np.array([0, 0, 0, 2]))(
        {"func": "prod", "dtype": np.int64},
        {"func": "max", "dtype": np.int64},
        {"func": "nanmin", "dtype": np.float64},
    ),
    *_calls(FLOATS32)({"func": "max", "dtype": np.float64}),
    *_calls(MOMENTS_OF_HALVES32, ROWS_4)(
        {"func": "skew", "dtype": np.float64}, {"func": "nankurt", "dtype": np.float64}
    ),
    *_calls(SQUARES16, np.array([0, 1, 2]))(
        {"func": "sumofsquares", "dtype": np.float32},
        {"func": "sumofsquares", "dtype": np.float64},
        {"func": "nansumofsquares", "dtype": np.float64},
        {"func": "sumofsquares", "dtype": np.complex128},
        {"func": "nansumofsquares", "dtype": np.complex128},
    ),
    *_calls(SQUARES_COMPLEX64, np.array([0, 1, 2]))(
        {"func": "sumofsquares", "dtype": np.float64},
        {"func": "nansumofsquares", "dtype": np.float64},
        {"func": "sumofsquares", "dtype": np.complex128},
        {"func": "nansumofsquares", "dtype": np.complex128},
    ),
    *_calls(SQUARES32, np.array([0, 1, 2]))(
        {"func": "sumofsquares", "dtype": np.float64},
        {"func": "nansumofsquares", "dtype": np.float64},
        {"func": "sumofsquares", "dtype": np.complex128},
        {"func": "nansumofsquares", "dtype": np.complex128},
    ),
]
# a longdouble wider than float64 (not on every platform): the sums, the means and the squares of it
# are computed in it, not in the float64 of ``np.bincount``; numba hands these calls to numpy
LONGDOUBLES = np.array([2**53 + 1, -(2**53), 3], dtype=np.longdouble)
if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize:
    _CALLS_COMPUTED_IN_RESULT_DTYPE += [
        # the first group sums to one more than float64 holds
        *_calls(np.array([2.0**53, 1.0, 3.0]), dtype=np.longdouble)({"func": "sum"}, {"func": "mean"}, {"func": "max"}),
        *_calls(LONGDOUBLES)(
            {"func": "sum"},
            {"func": "sum", "dtype": np.float64},
            {"func": "nanprod", "dtype": np.float64},
            {"func": "trapezoid", "dtype": np.float64},
            {"func": "cumsum", "dtype": np.float64},
            {"func": "mean"},
            {"func": "max"},
            {"func": "var"},
            {"func": "std"},
            {"func": "sumofsquares"},
            {"func": "len"},
            {"func": "argmax"},
        ),
        *_calls(LONGDOUBLES * (1 + 1j))({"func": "sum"}, {"func": "mean"}, {"func": "var"}, {"func": "first"}),
        *_calls(LONGDOUBLES.astype(np.float64), dtype=np.clongdouble)({"func": "sum"}, {"func": "mean"}),
        # squares beyond float64 and below it
        *_calls(np.array([2.0**600, 3.0, 2.0**-600]), np.array([0, 1, 2]))(
            {"func": "sumofsquares", "dtype": np.longdouble},
            {"func": "nansumofsquares", "dtype": np.clongdouble},
        ),
        *_calls(1j * np.array([2.0**600, 3.0, 2.0**-600]), np.array([0, 1, 2]))(
            {"func": "nansumofsquares", "dtype": np.longdouble}
        ),
    ]


@not_purepy("pure python computes in the kind of the dtype, not in its width")
@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("call", _CALLS_COMPUTED_IN_RESULT_DTYPE, ids=_call_id)
def test_wider_result_is_computed_in_its_dtype(impl, call):
    """An answer wider than the values is computed in its dtype, asked for or
    widened for the fill; real and imaginary parts compared apart.
    Pure python computes in the kind of the dtype, not its width."""
    group_idx, values, kwargs = call
    actual = impl.aggregate(group_idx, values, **kwargs)
    desired = aggregate_ref(group_idx, values, **kwargs)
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
    (np.bool_, 127, 0, np.int8),
    (np.bool_, 117, 10, np.int8),
    (np.bool_, 118, 10, np.int32),
    # a sum of 130 rows of flags widens past int8
    (np.bool_, 120, 10, np.int32),
    (np.bool_, 128, 0, np.int32),
    # a sum of one flag and of none counts them as well
    (np.bool_, 1, 0, np.int8),
    (np.bool_, 0, 1, np.int8),
    (np.int8, 1, 0, np.int8),
    (np.int8, 1, 1, np.int32),
    # the negative end of int8 decides: int32 holds the sum of 2**24 rows of -128, not of one row more
    (np.int8, 2**24, 0, np.int32),
    (np.int8, 2**24, 1, np.int64),
    # unsigned values widen to the unsigned dtype of 32 bits
    (np.uint8, 3, 0, np.uint32),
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
    ids=[f"{np.dtype(dtype)}-{rows}+{skipped}" for dtype, rows, skipped, _ in _LADDER_EDGES],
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


@not_purepy("the pure python backend takes no labels of more dimensions and no axis")
@pytest.mark.parametrize(
    ("group_idx", "values", "kwargs"),
    [
        # a row of labels per dimension: a row is skipped where any of them is negative
        (
            np.array([[0] * 125 + [-1] * 5, [0] * 120 + [-1] * 5 + [0] * 5]),
            np.ones(130, bool),
            {"size": (1, 1)},
        ),
        # along an axis: the skipped label skips its column of every row
        (np.r_[np.zeros(60, int), -np.ones(10, int)], np.ones((2, 70), bool), {"axis": 1, "size": 1}),
    ],
    ids=["labels of two dimensions", "axis"],
)
def test_derived_dtype_counts_all_rows_of_the_call_beyond_one_dimension(impl, group_idx, values, kwargs):
    """All rows of the call count with labels of more dimensions and along an axis too."""
    kwargs = {"func": "sum", "skip_negative_idx": True, **kwargs}
    actual = impl.aggregate(group_idx, values, **kwargs)
    desired = npg_numpy.aggregate(group_idx, values, **kwargs)
    np.testing.assert_array_equal(actual, desired)
    assert actual.dtype == desired.dtype == np.int32
