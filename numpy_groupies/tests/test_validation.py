"""The rule book of the package, ``numpy_groupies.validation``, on its own.

The checks of a call and their words, asked directly - no backend, no group
loop, nothing compiled.  The backends and the reference share these checks,
and are measured against each other elsewhere; the words of a refusal are
pinned here, and nowhere else.
"""

import ast
import os
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import validation
from numpy_groupies.tests.helpers import compose_import_blocker
from numpy_groupies.validation import (
    CALLABLE_RESULTS_SUBJECT,
    DEFAULT_FILL_VALUE,
    LossyConversionError,
    OutOfRangeError,
    byte_order_refusal,
    check_callable_results_are_strings,
    check_callable_results_are_temporal,
    check_complex_dtype,
    check_fill_is_one_value,
    check_fill_kind,
    check_filling_with_none,
    check_function_arguments,
    check_group_idx_rows,
    check_integers_fit_dtype,
    check_labels_fit_dimensions,
    check_position_or_count_fill,
    check_quantile_arguments,
    check_requested_dtype,
    check_result_fits_memory,
    check_scalar_input,
    check_size_fits_memory,
    check_size_is_integer,
    check_string_function,
    check_temporal_dtype,
    check_topk_input,
    count_groups,
    fill_kind_refusal,
    fill_unit_refusal,
    name_dtype,
    name_numpy_dtype,
    object_column_refusal,
    position_or_count_refusal,
    resolve_dtype_kind,
    resolve_fill_kind,
    resolve_fill_number,
    resolve_integer_range,
    resolve_python_number_type,
    resolve_result_fill_number,
    resolve_topk_count,
    string_width,
    tick_range_refusal,
)


def _named(value):
    """The id of a parameter: a function or a type by its name, anything else
    as it prints - the same in every worker of a parallel run."""
    return str(getattr(value, "__name__", value))


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        (np.dtype("int8"), "i"),
        (np.uint16, "u"),
        ("float32", "f"),
        ("m8[s]", "m"),
        ("M8[D]", "M"),
        ("U3", "U"),
        (bool, "b"),
        (int, "i"),
        (float, "f"),
        (complex, "c"),
        (str, "U"),
        (bytes, "S"),
        (object, "O"),
    ],
    ids=_named,
)
def test_resolve_dtype_kind(dtype, kind):
    assert resolve_dtype_kind(dtype) == kind


@pytest.mark.parametrize("dtype", [None, bool, int, float, complex], ids=_named)
def test_resolve_python_number_type_takes(dtype):
    assert resolve_python_number_type(dtype) is dtype


@pytest.mark.parametrize(
    ("dtype", "name"),
    [
        # (a numpy dtype equal to a python type, and a subclass of one: refused all the same)
        (np.dtype("f8"), "dtype('float64')"),
        (np.float64, "<class 'numpy.float64'>"),
        (np.float32, "<class 'numpy.float32'>"),
        ("float", "'float'"),
        ("int64", "'int64'"),
        (np.bool_, "<class 'numpy.bool'>"),
        (str, "<class 'str'>"),
        (object, "<class 'object'>"),
    ],
    ids=_named,
)
def test_resolve_python_number_type_refuses(dtype, name):
    """The pure python implementation takes the python number types as dtype alone, no dtype of numpy."""
    with pytest.raises(TypeError) as raised:
        resolve_python_number_type(dtype)
    assert str(raised.value) == (
        f"the pure python implementation answers python numbers: dtype takes int, float, bool or complex, not {name}"
    )


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (True, "b"),
        (np.True_, "b"),
        (3, "i"),
        (np.uint8(3), "u"),
        (1.5, "f"),
        (np.float32(1.5), "f"),
        (1j, "c"),
        (np.complex64(1j), "c"),
        ("x", "U"),
        (b"x", "S"),
        (np.datetime64(1, "D"), "M"),
        (np.timedelta64(1, "s"), "m"),
        ([1, 2], None),
        (np.array(5), None),
        (None, None),
        (Fraction(1, 3), None),
    ],
    ids=_named,
)
def test_resolve_fill_kind(value, kind):
    assert resolve_fill_kind(value) == kind


@pytest.mark.parametrize(
    ("dtype", "name", "numpy_name"),
    [
        (np.dtype("int8"), "int8", "int8"),
        (np.float32, "float32", "float32"),
        ("U3", "U3", "<U3"),
        ("m8[s]", "m8[s]", "timedelta64[s]"),
        (bool, "bool", "bool"),
    ],
    ids=_named,
)
def test_names_of_a_dtype(dtype, name, numpy_name):
    """A dtype is named as the caller wrote it, or as numpy names it."""
    assert name_dtype(dtype) == name
    assert name_numpy_dtype(dtype) == numpy_name


@pytest.mark.parametrize(
    ("dtype", "bounds"),
    [(np.int8, (-128, 127)), ("uint8", (0, 255)), (bool, (0, 1)), (np.dtype("int64"), (-(2**63), 2**63 - 1))],
    ids=_named,
)
def test_resolve_integer_range(dtype, bounds):
    assert resolve_integer_range(dtype) == bounds


def test_string_width():
    assert string_width("U3") == 3
    assert string_width(np.dtype("<U11")) == 11


@pytest.mark.parametrize(
    ("fill", "dtype", "requested"),
    [
        (100, np.int8, True),
        (-128, "int8", True),
        (True, np.int64, True),
        (np.uint8(7), np.int16, True),
        (1, np.float32, True),
        (2**70, np.float64, True),
        (1.5, np.complex128, True),
        (True, bool, True),
        (0, bool, True),
        (np.True_, np.dtype(bool), True),
        # a float rounds, a nan and an infinity are floats of every width
        (0.1, np.float16, True),
        (65504.0, "float16", True),
        (np.nan, np.float16, True),
        (-np.inf, np.float32, True),
        (2**70, np.float32, True),
        (np.float64(1e300), np.float64, False),
        (1e38 + 1e38j, np.complex64, True),
        # the largest float as numpy writes it, and a number that rounds to it
        (3.4028235e38, np.float32, True),
        (-65519.0, np.float16, True),
        (65519, "float16", True),
        # a float among integers no caller asked for: the derivation widened
        # them for one that is no whole number of their range
        (1.5, np.int64, False),
        (2.0, np.int8, False),
        # a number is decided by its value: a whole float among
        # integers and flags, a complex number without an imaginary part
        # among real values
        (3.0, np.int64, True),
        (np.float32(-128.0), "int8", True),
        (1.0, bool, False),
        (0.0, bool, True),
        (5 + 0j, np.float64, False),
        (3 - 0j, np.int8, True),
        # dates, durations, sequences and results of other kinds have rules of their own
        (np.datetime64(1, "D"), np.int64, True),
        ([], np.int64, True),
        (5, "U3", True),
        (5, object, True),
    ],
    ids=_named,
)
def test_resolve_result_fill_number_takes(fill, dtype, requested):
    resolve_result_fill_number(fill, dtype, requested)


@pytest.mark.parametrize(
    ("fill", "dtype", "requested", "error", "message"),
    [
        (
            1.5,
            np.int64,
            True,
            LossyConversionError,
            "fill_value 1.5 is no whole number, which a result of int64 does not hold",
        ),
        (
            np.nan,
            "uint8",
            True,
            LossyConversionError,
            "fill_value nan is no whole number, which a result of uint8 does not hold",
        ),
        (
            3.5 + 0j,
            np.int64,
            True,
            LossyConversionError,
            "fill_value (3.5+0j) is no whole number, which a result of int64 does not hold",
        ),
        (
            5 + 1j,
            np.float64,
            False,
            TypeError,
            "fill_value (5+1j) is a complex number, which a result of float64 does not hold",
        ),
        (1j, "float32", True, TypeError, "fill_value 1j is a complex number, which a result of float32 does not hold"),
        (1j, np.int8, True, TypeError, "fill_value 1j is a complex number, which a result of int8 does not hold"),
        (2.0, bool, True, OutOfRangeError, "fill_value 2.0 is out of the range of bool, 0 to 1"),
        (
            0.5,
            bool,
            False,
            LossyConversionError,
            "fill_value 0.5 is no whole number, which a result of bool does not hold",
        ),
        # an infinity is beyond every integer
        (np.inf, np.int8, True, OutOfRangeError, "fill_value inf is out of the range of int8, -128 to 127"),
        (-np.inf, bool, True, OutOfRangeError, "fill_value -inf is out of the range of bool, 0 to 1"),
        (300.0, np.int8, True, OutOfRangeError, "fill_value 300.0 is out of the range of int8, -128 to 127"),
        ("x", np.float64, False, TypeError, "fill_value 'x' is a string, which a result of float64 does not hold"),
        (b"1", np.int8, True, TypeError, "fill_value b'1' is a byte string, which a result of int8 does not hold"),
        (300, np.int8, True, OutOfRangeError, "fill_value 300 is out of the range of int8, -128 to 127"),
        (300, "i1", True, OutOfRangeError, "fill_value 300 is out of the range of int8, -128 to 127"),
        (1j, "f4", True, TypeError, "fill_value 1j is a complex number, which a result of float32 does not hold"),
        (300, np.int8, False, OutOfRangeError, "fill_value 300 is out of the range of int8, -128 to 127"),
        (-1, "uint8", True, OutOfRangeError, "fill_value -1 is out of the range of uint8, 0 to 255"),
        (2, bool, True, OutOfRangeError, "fill_value 2 is out of the range of bool, 0 to 1"),
        (-1, np.dtype(bool), False, OutOfRangeError, "fill_value -1 is out of the range of bool, 0 to 1"),
        # a finite float beyond the largest one of the dtype would be an
        # infinity - beyond the widest float, the derivation widens no further
        (
            1e300,
            np.float32,
            True,
            OutOfRangeError,
            "fill_value 1e+300 is out of the range of float32, -3.4028235e+38 to 3.4028235e+38",
        ),
        (
            -1e10,
            "float16",
            True,
            OutOfRangeError,
            "fill_value -10000000000.0 is out of the range of float16, -6.55e+04 to 6.55e+04",
        ),
        (
            70000,
            np.float16,
            True,
            OutOfRangeError,
            "fill_value 70000 is out of the range of float16, -6.55e+04 to 6.55e+04",
        ),
        # half the spacing beyond the largest float16 rounds to an infinity
        (
            65520.0,
            np.float16,
            True,
            OutOfRangeError,
            "fill_value 65520.0 is out of the range of float16, -6.55e+04 to 6.55e+04",
        ),
        (
            2**1100,
            np.float64,
            False,
            OutOfRangeError,
            f"fill_value {2**1100} is out of the range of float64, -1.7976931348623157e+308 to 1.7976931348623157e+308",
        ),
        (
            1e300j,
            np.complex64,
            True,
            OutOfRangeError,
            "fill_value 1e+300j is out of the range of complex64, -3.4028235e+38 to 3.4028235e+38",
        ),
    ],
    ids=_named,
)
def test_resolve_result_fill_number_refuses(fill, dtype, requested, error, message):
    """A fill of another type than the result is a ``TypeError``, a number
    out of the range of an integer, a flag or a float an ``OutOfRangeError``,
    and one inside it that is no whole number among integers and flags a
    ``LossyConversionError``."""
    with pytest.raises(error) as raised:
        resolve_result_fill_number(fill, dtype, requested)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("fill", "values"),
    [
        (5, np.dtype("float64")),
        (np.datetime64(1, "D"), np.dtype("M8[s]")),
        (np.timedelta64(1, "s"), np.dtype("m8[ms]")),
        (np.datetime64(1, "D"), np.dtype(object)),
        (np.datetime64(1, "D"), np.dtype("U3")),
    ],
    ids=_named,
)
def test_check_fill_kind_takes(fill, values):
    check_fill_kind(fill, values)


@pytest.mark.parametrize(
    ("fill", "values", "words"),
    [
        (
            np.datetime64(1, "D"),
            np.dtype("float64"),
            "is a date, the values are numbers (float64) - a date is no number",
        ),
        (
            np.timedelta64(5, "s"),
            np.dtype("M8[D]"),
            "is a duration, the values are dates (datetime64[D]) - a duration is no date",
        ),
        (np.datetime64(1, "D"), float, "is a date, the values are numbers (float) - a date is no number"),
        (
            np.timedelta64(5, "s"),
            np.dtype("complex128"),
            "is a duration, the values are numbers (complex128) - a duration is no number",
        ),
    ],
    ids=_named,
)
def test_check_fill_kind_refuses(fill, values, words):
    """A date and a duration are no value of numbers, and the one no value of
    the other (the fill is named as numpy prints it)."""
    with pytest.raises(TypeError) as raised:
        check_fill_kind(fill, values)
    assert str(raised.value) == f"fill_value {fill!r} {words}"


@pytest.mark.parametrize(
    ("build", "arguments", "error", "message"),
    [
        # a date or a duration of another unit that the unit of the values
        # holds no whole number of ticks of
        (
            fill_unit_refusal,
            (np.timedelta64(-1500, "ms"), np.dtype("m8[s]")),
            LossyConversionError,
            (
                "fill_value np.timedelta64(-1500,'ms') is no whole number of the ticks of timedelta64[s], "
                "the unit of the values - read in it, the fill would be cut"
            ),
        ),
        # the same of the results of a callable of the caller, and a fill of another kind than they are
        (
            fill_unit_refusal,
            (np.datetime64(36, "h"), np.dtype("M8[D]"), CALLABLE_RESULTS_SUBJECT),
            LossyConversionError,
            (
                "fill_value np.datetime64('1970-01-02T12','h') is no whole number of the ticks of datetime64[D], "
                "the unit of the results of the callable - read in it, the fill would be cut"
            ),
        ),
        (
            fill_kind_refusal,
            ("fill_value np.timedelta64(1,'s')", "m", np.dtype("M8[s]"), None, CALLABLE_RESULTS_SUBJECT),
            TypeError,
            (
                "fill_value np.timedelta64(1,'s') is a duration, the results of the callable are dates "
                "(datetime64[s]) - a duration is no date"
            ),
        ),
        # an object column of values holding no string
        (
            object_column_refusal,
            (None,),
            TypeError,
            (
                "an object column of values is taken as a column of strings only, and this one holds a value of "
                "type NoneType - cast numbers into a numeric dtype and replace a missing value by a string before "
                "the call"
            ),
        ),
        # a dtype asked for of a non-native byte order
        (
            byte_order_refusal,
            (np.dtype(">f8"),),
            ValueError,
            (
                "dtype >f8 is of a non-native byte order, in which no result is computed - ask for float64 and cast "
                "the result: result.astype('>f8')"
            ),
        ),
        # a tick beyond the int64 of the ticks
        (
            tick_range_refusal,
            (np.timedelta64(2**62, "s"),),
            OutOfRangeError,
            (
                "fill_value np.timedelta64(4611686018427387904,'s') is out of the range of int64, "
                "-9223372036854775808 to 9223372036854775807"
            ),
        ),
    ],
    ids=_named,
)
def test_refusal_builders(build, arguments, error, message):
    """The exceptions and the words of the complaints the backends raise
    where the check is theirs - the rule book builds them."""
    refusal = build(*arguments)
    assert type(refusal) is error
    assert str(refusal) == message


@pytest.mark.parametrize(
    ("func", "fill"),
    [
        ("argmax", 5),
        ("nanargmin", np.int32(-1)),
        ("len", True),
        ("nunique", np.uint8(0)),
        ("argmax", DEFAULT_FILL_VALUE),
        ("argmax", None),
        ("sum", 1.5),
        (np.ptp, 1.5),
        # a number is decided by its value
        ("argmax", 5.0),
        ("nanlen", np.float32(2.0)),
        ("argmin", 3 + 0j),
    ],
    ids=_named,
)
def test_check_position_or_count_fill_takes(func, fill):
    check_position_or_count_fill(func, fill)


@pytest.mark.parametrize(
    ("func", "fill", "is_kernel", "error", "message"),
    [
        (
            "argmax",
            5.5,
            False,
            LossyConversionError,
            "argmax answers the position of a row - fill_value must be an integer, not 5.5",
        ),
        (
            "nanargmin",
            np.nan,
            False,
            LossyConversionError,
            "nanargmin answers the position of a row - fill_value must be an integer, not nan",
        ),
        (
            "argmax",
            -np.inf,
            False,
            OutOfRangeError,
            "argmax answers the position of a row - fill_value must be an integer, not -inf",
        ),
        (
            "len",
            1.5 + 0j,
            False,
            LossyConversionError,
            "len answers a count of rows - fill_value must be an integer, not (1.5+0j)",
        ),
        (
            "nanargmax",
            "x",
            False,
            TypeError,
            "nanargmax answers the position of a row - fill_value must be an integer, not 'x'",
        ),
        ("len", 1 + 1j, False, TypeError, "len answers a count of rows - fill_value must be an integer, not (1+1j)"),
        (
            "nannunique",
            [1],
            False,
            TypeError,
            "nannunique answers a count of rows - fill_value must be an integer, not [1]",
        ),
        (
            "argmin",
            np.timedelta64(5, "s"),
            True,
            TypeError,
            f"argmin answers the position of a row - fill_value must be an integer, not {np.timedelta64(5, 's')!r}",
        ),
        # a date or a duration whatever the values, in the words of the temporal operation
        (
            "argmax",
            np.timedelta64(5, "s"),
            False,
            TypeError,
            (
                "aggregate 'argmax' answers the position of every group, not a temporal value - "
                f"fill_value {np.timedelta64(5, 's')!r} is a duration, which names no position"
            ),
        ),
        (
            "nanlen",
            np.datetime64(7, "D"),
            False,
            TypeError,
            (
                "aggregate 'nanlen' answers the count of every group, not a temporal value - "
                f"fill_value {np.datetime64(7, 'D')!r} is a date, which names no count"
            ),
        ),
    ],
    ids=_named,
)
def test_check_position_or_count_fill_refuses(func, fill, is_kernel, error, message):
    """The fill of a position and of a count is a whole number: a fill that is
    no number is a ``TypeError``, a number that is no whole one a
    ``LossyConversionError``."""
    assert position_or_count_refusal(func) is not None
    with pytest.raises(error) as raised:
        check_position_or_count_fill(func, fill, is_kernel)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "fill", "dtype"),
    [
        ("sum", 5, np.int64),
        ("sum", np.array(5), np.int64),
        ("anynan", False, bool),
        ("max", np.datetime64(1, "s"), "M8[s]"),
        # the sort, the topk, the collection and a callable have rules of their own
        ("sort", [], np.int64),
        ("topk", [1, 2], np.int64),
        ("array", [1, 2], object),
        (np.ptp, [1, 2], np.int64),
        ("first", ["a"], "U3"),
    ],
    ids=_named,
)
def test_check_fill_is_one_value_takes(func, fill, dtype):
    check_fill_is_one_value(func, fill, dtype)


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "message"),
    [
        ("sum", [1, 2], np.int64, "fill_value [1, 2] is a sequence, which a result of int64 does not hold"),
        ("cumsum", (1,), "f4", "fill_value (1,) is a sequence, which a result of float32 does not hold"),
        (
            "any",
            np.array([True]),
            bool,
            "fill_value array([ True]) is a sequence, which a result of bool does not hold",
        ),
        (
            "anynan",
            np.datetime64(1, "s"),
            bool,
            "fill_value np.datetime64('1970-01-01T00:00:01') is a date, which a result of bool does not hold",
        ),
        (
            "nanall",
            np.timedelta64(5, "s"),
            np.int64,
            "fill_value np.timedelta64(5,'s') is a duration, which a result of bool does not hold",
        ),
    ],
    ids=_named,
)
def test_check_fill_is_one_value_refuses(func, fill, dtype, message):
    """A result of numbers or flags holds one value per group: no sequence,
    and a flag no date and no duration."""
    with pytest.raises(TypeError) as raised:
        check_fill_is_one_value(func, fill, dtype)
    assert str(raised.value) == message


def test_check_filling_with_none():
    """``None`` fills the object answer of the collecting function alone."""
    check_filling_with_none("array")
    with pytest.raises(TypeError) as raised:
        check_filling_with_none("sum")
    assert str(raised.value).startswith("fill_value=None fills an object result, which is what func='array' returns")


@pytest.mark.parametrize(
    ("func", "dtype", "values"),
    [
        ("sum", None, np.dtype("int64")),
        ("argmax", np.int32, np.dtype("float64")),
        ("nanlen", "uint8", None),
        ("any", bool, np.dtype("int64")),
        ("max", np.float32, np.dtype("int64")),
        ("max", "M8[D]", np.dtype("M8[D]")),
        ("sum", "timedelta64[s]", np.dtype("m8[s]")),
        ("argmax", np.int32, np.dtype("M8[D]")),
        ("nanlen", np.uint8, np.dtype("m8[s]")),
        ("array", np.int64, np.dtype("m8[s]")),
        (np.ptp, np.int64, np.dtype("m8[s]")),
        ("first", "U5", np.dtype("U3")),
        ("first", "U3", np.dtype("U3")),
        ("first", np.float64, np.dtype(object)),
        ("sum", "U3", None),
        ("array", np.int64, np.dtype("float64")),
        ("array", object, np.dtype("float64")),
        (np.ptp, np.int8, np.dtype("float64")),
        (np.ptp, object, np.dtype("float64")),
        ("sort", None, np.dtype("int64")),
        # flags handed out are flags, also where the values have no dtype yet
        ("cummax", bool, np.dtype(bool)),
        ("first", bool, None),
        # an integer answer takes an integer dtype - a narrower one too, which
        # is checked on the answer - and a float one of integers a float dtype
        ("max", np.int8, np.dtype("int64")),
        ("sumofsquares", np.uint8, np.dtype("int64")),
        ("nancumsum", "int16", bool),
        ("mean", np.float32, np.dtype("int64")),
        ("mean", np.int64, None),
    ],
    ids=_named,
)
def test_check_requested_dtype_takes(func, dtype, values):
    """A dtype of the kind of the answer, a callable of the caller's own with
    any dtype, and the values' rules only where the values are known - an
    answer of dates or durations in their own dtype alone."""
    check_requested_dtype(func, dtype, values)
    check_temporal_dtype(func, dtype, values)


@pytest.mark.parametrize(
    ("func", "dtype", "values", "message"),
    [
        (
            "argmax",
            np.float64,
            None,
            "argmax answers the position of a row - dtype must be an integer dtype, not float64",
        ),
        (
            "nanargmin",
            "m8[s]",
            None,
            "nanargmin answers the position of a row - dtype must be an integer dtype, not m8[s]",
        ),
        ("len", "M8[D]", None, "len answers a count of rows - dtype must be an integer dtype, not M8[D]"),
        ("nunique", bool, None, "nunique answers a count of rows - dtype must be an integer dtype, not bool"),
        ("any", np.int64, None, "any answers a flag - dtype must be bool, not int64"),
        ("nanall", "float32", None, "nanall answers a flag - dtype must be bool, not float32"),
        ("sum", bool, None, "function sum requires a more complex datatype than bool"),
        ("first", bool, np.dtype("int64"), "function first requires a more complex datatype than bool"),
        (
            "sum",
            "M8[D]",
            np.dtype("int64"),
            (
                "sum of int64 values answers no date - dtype M8[D] is the dtype of a function "
                "that answers a value of temporal values of its kind"
            ),
        ),
        (
            "max",
            "M8[s]",
            np.dtype("m8[s]"),
            (
                "max of timedelta64[s] values answers no date - dtype M8[s] is the dtype of a function "
                "that answers a value of temporal values of its kind"
            ),
        ),
        (
            "sum",
            "U3",
            np.dtype("float64"),
            "sum of float64 values answers no string - dtype U3 is the dtype of a function that hands out strings",
        ),
        ("first", np.float64, np.dtype("U3"), "the dtype of a result of strings is one of strings, not float64"),
        ("last", float, str, "the dtype of a result of strings is one of strings, not float64"),
        (
            "first",
            "U1",
            np.dtype("U3"),
            "the dtype <U1 is narrower than the strings of the values (3 characters)",
        ),
        # the sort and the topk take no dtype, the one of the values neither
        (
            "sort",
            np.float32,
            np.dtype("int64"),
            "sort answers in the dtype of the values and takes no dtype, not float32 - cast or view the answer instead",
        ),
        (
            "topk",
            "int64",
            np.dtype("int64"),
            "topk answers in the dtype of the values and takes no dtype, not int64 - cast or view the answer instead",
        ),
        (
            "sort",
            np.int64,
            np.dtype("M8[s]"),
            "sort answers in the dtype of the values and takes no dtype, not int64 - cast or view the answer instead",
        ),
        # an answer of dates or durations keeps their dtype
        (
            "mean",
            np.float64,
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - mean takes no dtype float64: "
                "cast the answer for their ticks or another unit"
            ),
        ),
        (
            "max",
            "M8[s]",
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - max takes no dtype datetime64[s]: "
                "cast the answer for their ticks or another unit"
            ),
        ),
        (
            "nancumsum",
            "i8",
            np.dtype("m8[s]"),
            (
                "an answer of timedelta64[s] values keeps their dtype - nancumsum takes no dtype int64: "
                "cast the answer for their ticks or another unit"
            ),
        ),
        # an object answer is the collection's and the one of a callable of the caller's own
        (
            "max",
            object,
            np.dtype("M8[s]"),
            "max answers no objects - dtype object is the dtype of func='array' and of a callable of the caller's own",
        ),
        (
            "nanargmax",
            "O",
            None,
            "nanargmax answers no objects - dtype O is the dtype of func='array' and of a callable of the caller's own",
        ),
        (
            "first",
            np.object_,
            np.dtype(object),
            "first answers no objects - dtype object_ is the dtype of func='array' and of a callable of the caller's own",
        ),
        # a float answer takes no integer dtype, nor a complex one: of
        # float or complex values, and of a function that answers a float of
        # integers
        (
            "sum",
            np.int64,
            np.dtype("float32"),
            (
                "sum of float32 values answers a float - dtype int64 is an integer dtype, which holds no fraction, "
                "no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        (
            "nanmax",
            "uint8",
            np.dtype("complex128"),
            (
                "nanmax of complex128 values answers a complex number - dtype uint8 is an integer dtype, which "
                "holds no fraction, no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        (
            "mean",
            int,
            np.dtype("int64"),
            (
                "mean of int64 values answers a float - dtype int is an integer dtype, which holds no fraction, "
                "no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
    ],
    ids=_named,
)
def test_check_requested_dtype_refuses(func, dtype, values, message):
    """A dtype of another kind than the answer is refused with a ``TypeError``,
    and so is one of an answer of dates or durations that is not theirs."""
    with pytest.raises(TypeError) as raised:
        check_requested_dtype(func, dtype, values)
        # (reached by the rows of an answer of dates or durations alone)
        check_temporal_dtype(func, dtype, values)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "a_dtype", "dtype"),
    [("sum", np.complex128, np.float64), ("mean", "complex64", "float32")],
)
def test_check_complex_dtype_refuses(func, a_dtype, dtype):
    with pytest.raises(TypeError, match="cannot aggregate complex values into the non-complex dtype"):
        check_complex_dtype(a_dtype, dtype, func)
    # the squared magnitudes are real, and a complex dtype keeps the imaginary part
    check_complex_dtype(a_dtype, dtype, "var")
    check_complex_dtype(a_dtype, np.complex128, func)


@pytest.mark.parametrize(
    ("values", "dtype", "message"),
    [
        # the first answer beyond the range, whichever end it passes
        (
            (6, 300, -200),
            np.int8,
            "the answer 300 is out of the range of int8, -128 to 127 - ask for a wider dtype or for none",
        ),
        (
            (6, -3, 300),
            "uint8",
            "the answer -3 is out of the range of uint8, 0 to 255 - ask for a wider dtype or for none",
        ),
        (
            (np.uint64(0), np.uint64(2**63)),
            np.int64,
            (
                "the answer 9223372036854775808 is out of the range of int64, -9223372036854775808 to "
                "9223372036854775807 - ask for a wider dtype or for none"
            ),
        ),
    ],
    ids=_named,
)
def test_check_integers_fit_dtype_refuses(values, dtype, message):
    """The first integer answer, in the order of the rows, that a narrower integer dtype cannot hold
    is refused with an ``OutOfRangeError``, not wrapped."""
    with pytest.raises(OutOfRangeError) as raised:
        check_integers_fit_dtype(values, dtype)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("error", "bases"),
    [
        (npg.DtypeValueError, (ValueError,)),
        (npg.OutOfRangeError, (npg.DtypeValueError, OverflowError)),
        (npg.LossyConversionError, (npg.DtypeValueError,)),
    ],
    ids=_named,
)
def test_dtype_value_errors_are_one_public_family(error, bases):
    """A value a dtype does not hold is a ``DtypeValueError``, a ``ValueError``: out of its range an
    ``OutOfRangeError``, also an ``OverflowError``, inside it but held only with a loss a
    ``LossyConversionError`` - the classes of the rule book, public from the package."""
    assert error.__bases__ == bases
    assert getattr(validation, error.__name__) is error


@pytest.mark.parametrize(
    ("fill", "kind", "number"),
    [
        (3.0, "i", 3),
        (np.float32(-2.0), "u", -2),
        (1.0, "b", 1),
        (3 + 0j, "f", 3.0),
        (3 - 0j, "i", 3),
        # a long double holds integers no float64 holds
        (np.longdouble(2**60) + 1, "i", 2**60 + 1),
        # what the answer does not hold stays what it is, and is refused after
        (3.5, "i", 3.5),
        (3 + 1j, "f", 3 + 1j),
        (3.0, "f", 3.0),
        (3 + 0j, "c", 3 + 0j),
        ("x", "i", "x"),
    ],
    ids=_named,
)
def test_resolve_fill_number(fill, kind, number):
    """A number is decided by its value: a whole float among integers
    and flags is the python integer, a complex number without an imaginary
    part among real values the real one."""
    resolved = resolve_fill_number(fill, kind)
    assert resolved == number
    assert type(resolved) is type(number)


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        ("quantile", {}),
        ("quantile", {"q": 0.0, "method": "nearest"}),
        ("nanpercentile", {"q": 100}),
        ("topk", {"k": 0}),
        ("topk", {"k": np.int64(3)}),
        ("nanvar", {"ddof": 1}),
        (np.ptp, {}),
    ],
    ids=_named,
)
def test_check_function_arguments_takes(func, kwargs):
    check_function_arguments(func, kwargs)


@pytest.mark.parametrize(
    ("func", "kwargs", "error", "message"),
    [
        ("quantile", {"q": 2}, ValueError, "Quantiles must be in the range [0, 1]"),
        ("nanquantile", {"q": -0.1}, ValueError, "Quantiles must be in the range [0, 1]"),
        ("percentile", {"q": 200}, ValueError, "Percentiles must be in the range [0, 100]"),
        (
            "quantile",
            {"method": "cubic"},
            ValueError,
            "unknown interpolation method 'cubic' - use one of ['higher', 'linear', 'lower', 'midpoint', 'nearest']",
        ),
        ("topk", {"k": -1}, ValueError, "k must not be negative, got -1"),
        ("topk", {"k": 1.5}, TypeError, "k must be a whole number of values, got 1.5"),
        ("topk", {"k": True}, TypeError, "k must be a whole number of values, got True"),
        ("sum", {"fill_valeu": -1}, TypeError, "sum takes no argument 'fill_valeu'"),
        ("nanquantile", {"q": 0.5, "ddof": 1}, TypeError, "nanquantile takes no argument 'ddof'"),
        (
            np.ptp,
            {"ddof": 1},
            TypeError,
            "the callable ptp takes no argument 'ddof': it is called with the values of a group alone",
        ),
    ],
    ids=_named,
)
def test_check_function_arguments_refuses(func, kwargs, error, message):
    with pytest.raises(error) as raised:
        check_function_arguments(func, kwargs)
    assert str(raised.value) == message


def test_check_quantile_arguments_checks_the_range_first():
    """A call wrong in the quantile and in the method is refused for the quantile."""
    with pytest.raises(ValueError) as raised:
        check_quantile_arguments("percentile", 101, "cubic")
    assert str(raised.value) == "Percentiles must be in the range [0, 100]"


def test_check_group_idx_rows():
    check_group_idx_rows((2, 0))
    check_group_idx_rows((0,))
    with pytest.raises(ValueError) as raised:
        check_group_idx_rows((0, 3))
    assert str(raised.value) == "group_idx of two dimensions needs one row of labels per output dimension, it has none"


def test_check_labels_fit_dimensions():
    """Every row of labels against its own dimension of the size; a row of no label names no group."""
    check_labels_fit_dimensions(np.array([[0, 2], [0, 1]]), (3, 2))
    check_labels_fit_dimensions(np.zeros((2, 0), dtype=int), (0, 0))
    with pytest.raises(ValueError) as raised:
        check_labels_fit_dimensions(np.array([[0, 2], [0, 2**63]], dtype=np.uint64), (3, 2))
    assert str(raised.value) == "one or more indices are too large for size 2 of dimension 1"


@pytest.mark.parametrize("size", [None, 3, np.uint8(3), np.array(3), (3, np.int64(2)), np.array([3, 2]), ()], ids=repr)
def test_check_size_is_integer_takes(size):
    check_size_is_integer(size)


@pytest.mark.parametrize(
    ("size", "words"),
    [
        (3.0, "3.0"),
        (np.float64(3), "np.float64(3.0)"),
        (np.array(3.0), "array(3.)"),
        ((3.0, 2), "(3.0, 2)"),
        (np.array([3.0, 2.0]), "array([3., 2.])"),
        (True, "True"),
        (np.True_, "np.True_"),
        ((2, True), "(2, True)"),
        ("3", "'3'"),
    ],
    ids=repr,
)
def test_check_size_is_integer_refuses(size, words):
    """A size counts groups, as a shape of numpy does: a float is none, also a whole one, and neither is a flag."""
    with pytest.raises(TypeError) as raised:
        check_size_is_integer(size)
    assert str(raised.value) == (
        f"size must be an integer, or a sequence of integers for labels of two dimensions, not {words}"
    )


def test_resolve_topk_count_returns_whole_number():
    assert resolve_topk_count(np.int8(4)) == 4


def test_check_topk_input():
    check_topk_input(1)
    with pytest.raises(ValueError) as raised:
        check_topk_input(2)
    assert str(raised.value) == "the topk needs a flat group index, because its answer is a matrix with a row per group"


def test_count_groups_returns_a_python_int():
    """One past the largest label, also beyond int64; without the bytes of a group nothing is refused."""
    assert count_groups(np.array([0, 2**63], dtype=np.uint64)) == 2**63 + 1
    assert count_groups([0, 2**64]) == 2**64 + 1
    assert count_groups(np.array([-1, -2])) == 0
    assert count_groups(np.array([0, 2**20]), 8) == 2**20 + 1


@pytest.mark.parametrize(
    "call",
    [
        lambda: count_groups(np.array([0, 2**50]), 8),
        lambda: count_groups(np.array([0, 2**64 - 1], dtype=np.uint64), 8),
        lambda: check_size_fits_memory(np.array([0, 1]), 2**50, 1),
        # a row of k values a group (a topk)
        lambda: check_size_fits_memory(np.array([0, 1]), 2**20, 8 * 2**30),
        # the result of a callable of the caller, in the dtype its results decided
        lambda: check_result_fits_memory(2**50, 8),
    ],
    ids=["label", "label of uint64", "size", "size of rows of k", "groups"],
)
def test_result_beyond_memory_is_refused_in_words(call):
    with pytest.raises(OutOfRangeError) as raised:
        call()
    assert str(raised.value) == (
        "the requested result would not fit the memory of this machine. Use npg.to_labels(group_idx) to compact "
        "sparse labels."
    )


def test_check_scalar_input():
    for func in ("sum", "prod", "len"):
        check_scalar_input(func)
    with pytest.raises(ValueError) as raised:
        check_scalar_input("mean")
    assert str(raised.value) == "scalar inputs are supported only for 'sum', 'prod' and 'len'"


def test_check_string_function():
    check_string_function("first")
    check_string_function(np.ptp)
    with pytest.raises(TypeError) as raised:
        check_string_function("sum")
    assert str(raised.value).startswith(
        "sum is not defined for strings - they are counted, ordered and handed out, by: "
    )


@pytest.mark.parametrize(
    ("check", "taken", "refused", "message"),
    [
        pytest.param(
            check_callable_results_are_strings,
            ["a", np.str_("bb")],
            ["a", 1],
            "the callable len answers strings, and a result of strings holds strings alone, not 1",
            id="strings",
        ),
        pytest.param(
            check_callable_results_are_temporal,
            [np.datetime64(1, "s"), np.datetime64("NaT", "s")],
            [np.datetime64(1, "s"), np.datetime64(1, "ms")],
            "the callable len answers dates of datetime64[s], and a result of dates holds dates of datetime64[s] "
            "alone, not np.datetime64('1970-01-01T00:00:00.001')",
            id="dates",
        ),
    ],
)
def test_check_callable_results_are_of_one_kind(check, taken, refused, message):
    check(len, taken)
    with pytest.raises(TypeError) as raised:
        check(len, refused)
    assert str(raised.value) == message


def test_rule_book_imports_neither_numpy_nor_numba_nor_a_backend():
    """The rule book and what it imports load without numpy, numba and every
    backend: a process imports it with numpy and numba blocked, past the
    package's own ``__init__`` (which loads the backends there are), and
    refuses a call by the rules that need no numpy."""
    package = Path(__file__).parents[1]
    script = compose_import_blocker("numpy", "numba") + textwrap.dedent(
        f"""
        import types

        # the package without its __init__, which loads the backends
        package = types.ModuleType("numpy_groupies")
        package.__path__ = [{str(package)!r}]
        sys.modules["numpy_groupies"] = package

        from numpy_groupies import validation

        try:
            validation.check_requested_dtype("argmax", float, int)
        except TypeError as err:
            assert "dtype must be an integer dtype" in str(err)
        else:
            raise AssertionError("a float dtype of a position should have been refused")
        validation.resolve_result_fill_number(1.5, float, True)
        print(sorted(name for name in sys.modules if name.startswith(("numpy", "numba"))))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,  # the returncode is asserted below, with stderr in the message
        env={**os.environ, "PYTHONPATH": ""},
    )
    assert result.returncode == 0, result.stderr
    loaded = ast.literal_eval(result.stdout.strip())
    assert "numpy_groupies.validation" in loaded
    # nothing of numpy, numba or a backend - the modules of the rules alone
    assert not [name for name in loaded if name.startswith(("numpy.", "numba")) or name == "numpy"]
    assert not [name for name in loaded if name.startswith("numpy_groupies.npg_")]
