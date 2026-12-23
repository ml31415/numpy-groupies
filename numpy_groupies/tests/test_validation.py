"""The rule book of the package, ``numpy_groupies.validation``, on its own.

The checks of a call and their words, asked directly - no backend, no group
loop, nothing compiled: those of ``validation``, and those of ``fills`` and
``dtypes`` that state a rule of a call.  The backends and the reference share
these checks, and are measured against each other elsewhere; the words of a
refusal are pinned here, and nowhere else.  A dtype of a byte order is written
for a little-endian machine.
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
from numpy_groupies.dtypes import resolve_callable_dtype_and_fill
from numpy_groupies.fills import (
    check_boolean,
    check_requested_fill,
    check_result_fill_value,
    resolve_call_fill_value,
    resolve_fill_value,
)
from numpy_groupies.tests.helpers import compose_import_blocker
from numpy_groupies.validation import (
    CALLABLE_RESULTS_SUBJECT,
    DEFAULT_FILL_VALUE,
    RESULT_BYTES_LIMIT,
    VALUES_SUBJECT,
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
    check_integer_mean_overflow,
    check_integer_variance_span_overflow,
    check_integers_fit_dtype,
    check_labels_fit_dimensions,
    check_position_or_count_fill,
    check_quantile_arguments,
    check_requested_byte_order,
    check_requested_dtype,
    check_requested_dtype_of_callable_results,
    check_requested_dtype_of_result_kinds,
    check_requested_string_dtype,
    check_result_fits_memory,
    check_scalar_input,
    check_size_fits_memory,
    check_size_is_integer,
    check_string_function,
    check_temporal_dtype,
    check_topk_input,
    check_topk_shape,
    count_groups,
    count_groups_fitting_memory,
    fill_kind_refusal,
    fill_unit_refusal,
    name_dtype,
    name_numpy_dtype,
    object_column_refusal,
    position_or_count_refusal,
    resolve_dtype_kind,
    resolve_fill_kind,
    resolve_fill_number,
    resolve_float_range,
    resolve_integer_range,
    resolve_position_or_count_fill,
    resolve_python_number_type,
    resolve_result_fill_number,
    resolve_result_kind,
    resolve_topk_count,
    string_width,
    tick_range_refusal,
)


def _named(value):
    """The id of a parameter: a function or a type by its name, anything else
    as it prints - the same in every worker of a parallel run."""
    return str(getattr(value, "__name__", value))


def last_value(values):
    """A callable of the caller, named like no function of the package: the last value of a group."""
    return values[-1]


def assert_same_value(actual, desired):
    """``actual`` is ``desired`` and of its type: a resolved fill or number (a nan and a NaT equal themselves)."""
    np.testing.assert_equal(actual, desired)
    assert type(actual) is type(desired)


# the python type of values of no number kind (``str``, ``object``) read as the kind '', which ``KNOWN_KINDS``
# holds: a date or a duration among them is refused where it is taken among their numpy dtype
xfail_python_type_of_no_kind = pytest.mark.xfail(
    strict=True, reason="check_fill_kind reads str and object as the kind '', and '' in KNOWN_KINDS is True"
)
# a dtype named in a refusal by its ``str()``, not by ``name_dtype`` as in the other refusals of a dtype
xfail_dtype_named_by_str = pytest.mark.xfail(
    strict=True,
    reason="DTYPE_COMPLEX_NOT_HELD formats the dtype as given (<class 'float'>), the other dtype refusals name_dtype",
)


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        (np.dtype("int8"), "i"),
        (np.uint16, "u"),
        ("float32", "f"),
        ("m8[s]", "m"),
        ("M8[D]", "M"),
        ("U3", "U"),
        ("S3", "S"),
        ("M8[2s]", "M"),
        (np.bool_, "b"),
        (np.str_, "U"),
        (np.object_, "O"),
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
        (np.int64, "<class 'numpy.int64'>"),
        (np.dtype(bool), "dtype('bool')"),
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
        (np.str_("x"), "U"),
        (np.bytes_(b"x"), "S"),
        (np.longdouble(1.5), "f"),
        (np.datetime64(1, "D"), "M"),
        (np.datetime64("NaT", "s"), "M"),
        (np.timedelta64(1, "s"), "m"),
        ([1, 2], None),
        ((1, 2), None),
        (np.array(5), None),
        (np.array([5]), None),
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
    ("dtype", "desired"),
    [
        (np.int8, (-128, 127)),
        ("uint8", (0, 255)),
        (bool, (0, 1)),
        (np.bool_, (0, 1)),
        (np.dtype("int64"), (-(2**63), 2**63 - 1)),
        (int, (-(2**63), 2**63 - 1)),
        (np.uint64, (0, 2**64 - 1)),
    ],
    ids=_named,
)
def test_resolve_integer_range(dtype, desired):
    actual = resolve_integer_range(dtype)
    assert actual == desired
    assert [type(bound) for bound in actual] == [int, int]


@pytest.mark.parametrize(
    ("dtype", "desired"),
    [
        (np.float16, (np.float16(-65504), np.float16(65504))),
        ("float32", (np.finfo(np.float32).min, np.finfo(np.float32).max)),
        (float, (np.finfo(np.float64).min, np.finfo(np.float64).max)),
        # of each part of a complex dtype
        (np.complex64, (np.finfo(np.float32).min, np.finfo(np.float32).max)),
        (np.dtype("c16"), (np.finfo(np.float64).min, np.finfo(np.float64).max)),
    ],
    ids=_named,
)
def test_resolve_float_range(dtype, desired):
    actual = resolve_float_range(dtype)
    assert actual == desired
    assert [type(bound) for bound in actual] == [type(bound) for bound in desired]


def test_string_width():
    assert string_width("U3") == 3
    assert string_width(np.dtype("<U11")) == 11


@pytest.mark.parametrize(
    ("fill", "dtype", "requested", "desired"),
    [
        (100, np.int8, True, 100),
        (-128, "int8", True, -128),
        (255, "uint8", True, 255),
        (-(2**63), np.int64, True, -(2**63)),
        (2**64 - 1, np.uint64, True, 2**64 - 1),
        (True, np.int64, True, True),
        (np.uint8(7), np.int16, True, np.uint8(7)),
        (1, np.float32, True, 1),
        (2**70, np.float64, True, 2**70),
        (1.5, np.complex128, True, 1.5),
        (True, bool, True, True),
        (0, bool, True, 0),
        (np.True_, np.dtype(bool), True, np.True_),
        (True, np.float64, True, True),
        # a float rounds, a nan and an infinity are floats of every width
        (0.1, np.float16, True, 0.1),
        (65504.0, "float16", True, 65504.0),
        (np.nan, np.float16, True, np.nan),
        (-np.inf, np.float32, True, -np.inf),
        (2**70, np.float32, True, 2**70),
        (np.float64(1e300), np.float64, False, np.float64(1e300)),
        (1e38 + 1e38j, np.complex64, True, 1e38 + 1e38j),
        # the largest float as numpy writes it, and a number that rounds to it
        (3.4028235e38, np.float32, True, 3.4028235e38),
        (-65519.0, np.float16, True, -65519.0),
        (65519, "float16", True, 65519),
        # a float among integers no caller asked for: the derivation widened
        # them for one that is no whole number of their range
        (1.5, np.int64, False, 1.5),
        (2.0, np.int8, False, 2),
        # a number is decided by its value: a whole float among
        # integers and flags, a complex number without an imaginary part
        # among real values
        (3.0, np.int64, True, 3),
        (np.float32(-128.0), "int8", True, -128),
        (1.0, bool, False, 1),
        (0.0, bool, True, 0),
        (5 + 0j, np.float64, False, 5.0),
        (3 - 0j, np.int8, True, 3),
        # dates, durations, sequences, None and results of other kinds have rules of their own
        (np.datetime64(1, "D"), np.int64, True, np.datetime64(1, "D")),
        ([], np.int64, True, []),
        (None, np.float64, True, None),
        (5, "U3", True, 5),
        (5, object, True, 5),
    ],
    ids=_named,
)
def test_resolve_result_fill_number_takes(fill, dtype, requested, desired):
    """The fill as the number the result holds, of the type it is decided to be."""
    assert_same_value(resolve_result_fill_number(fill, dtype, requested), desired)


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
        (256, "uint8", True, OutOfRangeError, "fill_value 256 is out of the range of uint8, 0 to 255"),
        (
            2**64,
            np.uint64,
            True,
            OutOfRangeError,
            "fill_value 18446744073709551616 is out of the range of uint64, 0 to 18446744073709551615",
        ),
        (
            -(2**63) - 1,
            np.int64,
            False,
            OutOfRangeError,
            (
                "fill_value -9223372036854775809 is out of the range of int64, -9223372036854775808 to "
                "9223372036854775807"
            ),
        ),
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
        (np.datetime64(1, "D"), np.dtype("S3")),
        (None, np.dtype("float64")),
        # the python types of values that hold no number, as their numpy dtypes
        pytest.param(
            np.datetime64(1, "D"),
            str,
            marks=xfail_python_type_of_no_kind,
        ),
        pytest.param(
            np.timedelta64(1, "s"),
            object,
            marks=xfail_python_type_of_no_kind,
        ),
    ],
    ids=_named,
)
def test_check_fill_kind_takes(fill, values):
    check_fill_kind(fill, values)


@pytest.mark.parametrize(
    ("fill", "values", "subject", "words"),
    [
        (
            np.datetime64(1, "D"),
            np.dtype("float64"),
            VALUES_SUBJECT,
            "is a date, the values are numbers (float64) - a date is no number",
        ),
        (
            np.timedelta64(5, "s"),
            np.dtype("M8[D]"),
            VALUES_SUBJECT,
            "is a duration, the values are dates (datetime64[D]) - a duration is no date",
        ),
        (
            np.datetime64(1, "D"),
            float,
            VALUES_SUBJECT,
            "is a date, the values are numbers (float) - a date is no number",
        ),
        (np.datetime64(1, "D"), int, VALUES_SUBJECT, "is a date, the values are numbers (int) - a date is no number"),
        (
            np.datetime64(1, "D"),
            np.dtype(bool),
            VALUES_SUBJECT,
            "is a date, the values are numbers (bool) - a date is no number",
        ),
        (
            np.timedelta64(5, "s"),
            np.dtype("complex128"),
            VALUES_SUBJECT,
            "is a duration, the values are numbers (complex128) - a duration is no number",
        ),
        # the fill of a callable of the caller, asked of its results
        (
            np.datetime64(1, "D"),
            np.dtype("int64"),
            CALLABLE_RESULTS_SUBJECT,
            "is a date, the results of the callable are numbers (int64) - a date is no number",
        ),
    ],
    ids=_named,
)
def test_check_fill_kind_refuses(fill, values, subject, words):
    """A date and a duration are no value of numbers, and the one no value of
    the other (the fill is named as numpy prints it)."""
    with pytest.raises(TypeError) as raised:
        check_fill_kind(fill, values, subject)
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
        # the range is the one of the dtype of the result, asked of it
        ("argmax", 2**70),
    ],
    ids=_named,
)
def test_check_position_or_count_fill_takes(func, fill):
    check_position_or_count_fill(func, fill)


@pytest.mark.parametrize(
    ("func", "fill", "desired"),
    [
        ("argmax", 5.0, 5),
        ("nanlen", np.float32(2.0), 2),
        ("argmin", 3 + 0j, 3),
        ("argmax", np.int8(3), np.int8(3)),
        ("nunique", True, True),
        ("argmax", DEFAULT_FILL_VALUE, DEFAULT_FILL_VALUE),
        # a fill that is no whole number stays, refused by check_position_or_count_fill
        ("argmax", 5.5, 5.5),
        # the fill of another function as it is
        ("sum", 5.0, 5.0),
        (last_value, 5.0, 5.0),
    ],
    ids=_named,
)
def test_resolve_position_or_count_fill(func, fill, desired):
    """The fill of a position or a count as the integer it is decided to be."""
    assert_same_value(resolve_position_or_count_fill(func, fill), desired)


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
        ("len", b"1", False, TypeError, "len answers a count of rows - fill_value must be an integer, not b'1'"),
        (
            "nunique",
            np.inf,
            False,
            OutOfRangeError,
            "nunique answers a count of rows - fill_value must be an integer, not inf",
        ),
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
        # a string is one value, and a date one of a number: refused by the rules of their kinds
        ("sum", "ab", np.int64),
        ("sum", np.datetime64(1, "D"), np.int64),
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
        ("nanmean", [1.0], float, "fill_value [1.0] is a sequence, which a result of float64 does not hold"),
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


def test_check_filling_with_none_takes():
    """``None`` fills the object answer of the collecting function alone."""
    check_filling_with_none("array")


@pytest.mark.parametrize("key", ["sum", "first", "argmax", "sort", "last_value"])
def test_check_filling_with_none_refuses(key):
    with pytest.raises(TypeError) as raised:
        check_filling_with_none(key)
    assert str(raised.value) == (
        "fill_value=None fills an object result, which is what func='array' returns and no other function does "
        "(the default of a function is asked for with DEFAULT_FILL_VALUE)"
    )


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
        # flags handed out in bool: asked again where the values have no dtype yet
        ("first", bool, None),
        # an integer answer takes an integer dtype - a narrower one too, which
        # is checked on the answer - and a float one of integers a float dtype
        ("max", np.int8, np.dtype("int64")),
        ("sumofsquares", np.uint8, np.dtype("int64")),
        ("nancumsum", "int16", bool),
        ("mean", np.float32, np.dtype("int64")),
        ("mean", np.int64, None),
        # python types beside numpy's
        ("mean", float, np.dtype("int64")),
        ("argmax", int, None),
        ("any", np.bool_, None),
        ("first", bool, np.dtype(bool)),
        ("nunique", np.int8, np.dtype("U3")),
        # python strings have no width
        ("last", "U1", str),
        # the squared magnitudes of complex values are real; a real dtype of complex values is refused where they
        # are computed in (check_complex_dtype)
        ("var", np.float32, np.dtype("complex128")),
        ("max", np.float32, np.dtype("complex128")),
    ],
    ids=_named,
)
def test_check_requested_dtype_takes(func, dtype, values):
    """A dtype of the kind of the answer, a callable of the caller's own with
    any dtype, and the values' rules only where the values are known - an
    answer of dates or durations in their own dtype alone."""
    check_requested_dtype(func, dtype, values)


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
        ("argmax", float, None, "argmax answers the position of a row - dtype must be an integer dtype, not float"),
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
        (
            "sum",
            "S3",
            np.dtype("float64"),
            "sum of float64 values answers no string - dtype S3 is the dtype of a function that hands out strings",
        ),
        ("first", np.float64, np.dtype("U3"), "the dtype of a result of strings is one of strings, not float64"),
        ("first", "S3", np.dtype("U3"), "the dtype of a result of strings is one of strings, not |S3"),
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
        # flags handed out are flags, dates handed out dates
        (
            "first",
            bool,
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - first takes no dtype bool: "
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
        (
            "sum",
            int,
            np.dtype("float64"),
            (
                "sum of float64 values answers a float - dtype int is an integer dtype, which holds no fraction, "
                "no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        (
            "var",
            np.int64,
            np.dtype("complex128"),
            (
                "var of complex128 values answers a float - dtype int64 is an integer dtype, which holds no "
                "fraction, no nan and no infinity: cast the values before the call or the answer after it"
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
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "dtype", "values"),
    [
        ("mean", None, np.dtype("M8[D]")),
        ("mean", float, None),
        ("mean", float, np.dtype("float64")),
        ("max", "M8[D]", np.dtype("M8[D]")),
        ("nancumsum", np.dtype("m8[s]"), "m8[s]"),
        # a position, a count, a flag and the collection answer a type of their own, a callable of the caller its own
        ("argmax", "int64", np.dtype("M8[D]")),
        ("len", np.int8, np.dtype("m8[s]")),
        ("any", bool, np.dtype("M8[D]")),
        ("array", object, np.dtype("M8[D]")),
        (last_value, float, np.dtype("M8[D]")),
    ],
    ids=_named,
)
def test_check_temporal_dtype_takes(func, dtype, values):
    check_temporal_dtype(func, dtype, values)


@pytest.mark.parametrize(
    ("func", "dtype", "values", "message"),
    [
        (
            "mean",
            float,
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
            "first",
            "m8[D]",
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - first takes no dtype timedelta64[D]: "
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
    ],
    ids=_named,
)
def test_check_temporal_dtype_refuses(func, dtype, values, message):
    """An answer of dates or durations keeps their dtype, of their kind and unit: a ``TypeError`` for any other."""
    with pytest.raises(TypeError) as raised:
        check_temporal_dtype(func, dtype, values)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "a_dtype", "dtype"),
    [
        ("sum", np.complex128, None),
        ("sum", np.float64, np.float32),
        ("mean", "complex64", np.complex128),
        # a narrower complex dtype keeps the imaginary part too
        ("sum", np.dtype("complex128"), "complex64"),
        # the squared magnitudes are real
        ("var", np.complex128, np.float64),
        ("nanstd", "complex64", "float32"),
        ("sumofsquares", np.complex128, np.float32),
    ],
    ids=_named,
)
def test_check_complex_dtype_takes(func, a_dtype, dtype):
    check_complex_dtype(a_dtype, dtype, func)


@pytest.mark.parametrize(
    ("func", "a_dtype", "dtype", "dtype_name"),
    [
        ("sum", np.complex128, np.dtype("float64"), "float64"),
        ("mean", "complex64", "float32", "float32"),
        # every dtype that is not complex, whatever its kind
        ("max", "complex64", "int64", "int64"),
        ("first", np.complex128, np.dtype(bool), "bool"),
        ("first", np.complex128, "U3", "U3"),
        pytest.param("sum", np.complex128, np.float64, "float64", marks=xfail_dtype_named_by_str),
        pytest.param("sum", np.complex128, float, "float", marks=xfail_dtype_named_by_str),
    ],
    ids=_named,
)
def test_check_complex_dtype_refuses(func, a_dtype, dtype, dtype_name):
    """A complex answer is refused a dtype that is not complex, with a ``TypeError``."""
    with pytest.raises(TypeError) as raised:
        check_complex_dtype(a_dtype, dtype, func)
    assert str(raised.value) == (
        f"function {_named(func)} cannot aggregate complex values into the non-complex dtype {dtype_name} - pass a "
        "complex dtype to keep the imaginary part"
    )


@pytest.mark.parametrize(
    ("func", "values_kind", "result_kind"),
    [
        # a float of integers and flags where the function answers one
        ("mean", "i", "f"),
        ("nanmedian", "u", "f"),
        ("var", "b", "f"),
        # a float of float values, in any function
        ("sum", "f", "f"),
        ("max", "f", "f"),
        # the squared magnitudes of complex numbers are floats, any other answer of them complex
        ("var", "c", "f"),
        ("nansumofsquares", "c", "f"),
        ("max", "c", "c"),
        ("mean", "c", "c"),
        # an integer of flags where the function computes with them
        ("sum", "b", "i"),
        ("cumprod", "b", "i"),
        # flags and integers handed out are what they are
        ("max", "b", "b"),
        ("first", "b", "b"),
        ("sum", "i", "i"),
        ("min", "u", "u"),
    ],
    ids=_named,
)
def test_resolve_result_kind(func, values_kind, result_kind):
    assert resolve_result_kind(func, values_kind) == result_kind


# the kinds of the results written as a string, asked as a set (a set prints in no fixed order)
@pytest.mark.parametrize(
    ("dtype", "result_kinds", "values"),
    [
        # x.all() in int, len(x) and x.mean() in float32
        (int, "b", np.dtype(bool)),
        (np.float32, "i", np.dtype("int64")),
        (np.float32, "f", np.dtype("int64")),
        (bool, "b", np.dtype(bool)),
        ("uint8", "i", np.dtype("int64")),
        (float, "bfi", np.dtype("float64")),
        (np.complex64, "cf", np.dtype("complex128")),
    ],
    ids=_named,
)
def test_check_requested_dtype_of_result_kinds_takes(dtype, result_kinds, values):
    """A dtype of numbers takes flags and integers, wider or narrower; a float or complex dtype floats."""
    check_requested_dtype_of_result_kinds(last_value, dtype, set(result_kinds), values)


# the kinds of the results written as a string, asked as a set (a set prints in no fixed order)
@pytest.mark.parametrize(
    ("dtype", "result_kinds", "values", "message"),
    [
        # len(x) in bool
        (bool, "i", np.dtype("int64"), "function last_value requires a more complex datatype than bool"),
        (np.bool_, "bi", np.dtype("int64"), "function last_value requires a more complex datatype than bool"),
        # x.mean() in int8
        (
            np.int8,
            "f",
            np.dtype("int64"),
            (
                "last_value of int64 values answers a float - dtype int8 is an integer dtype, which holds no "
                "fraction, no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        (
            int,
            "cf",
            np.dtype("complex128"),
            (
                "last_value of complex128 values answers a complex number - dtype int is an integer dtype, which "
                "holds no fraction, no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        # x[-1] of complex numbers in float
        (
            np.dtype("float32"),
            "c",
            np.dtype("complex128"),
            (
                "function last_value cannot aggregate complex values into the non-complex dtype float32 - pass a "
                "complex dtype to keep the imaginary part"
            ),
        ),
        pytest.param(
            float,
            "c",
            np.dtype("complex128"),
            (
                "function last_value cannot aggregate complex values into the non-complex dtype float - pass a "
                "complex dtype to keep the imaginary part"
            ),
            marks=xfail_dtype_named_by_str,
        ),
    ],
    ids=_named,
)
def test_check_requested_dtype_of_result_kinds_refuses(dtype, result_kinds, values, message):
    """``bool`` holds flags alone, an integer dtype no float or complex number, a real dtype no complex number."""
    with pytest.raises(TypeError) as raised:
        check_requested_dtype_of_result_kinds(last_value, dtype, set(result_kinds), values)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("dtype", "width"),
    [("U3", 3), ("U5", 3), (np.dtype("<U1"), None), (str, None), (np.str_, None)],
    ids=_named,
)
def test_check_requested_string_dtype_takes(dtype, width):
    check_requested_string_dtype(dtype, width)


@pytest.mark.parametrize(
    ("dtype", "width", "message"),
    [
        ("S3", 3, "the dtype of a result of strings is one of strings, not |S3"),
        (float, None, "the dtype of a result of strings is one of strings, not float64"),
        (object, None, "the dtype of a result of strings is one of strings, not object"),
        ("M8[D]", None, "the dtype of a result of strings is one of strings, not datetime64[D]"),
        # a string is never cut
        ("U2", 3, "the dtype <U2 is narrower than the strings of the values (3 characters)"),
    ],
    ids=_named,
)
def test_check_requested_string_dtype_refuses(dtype, width, message):
    with pytest.raises(TypeError) as raised:
        check_requested_string_dtype(dtype, width)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("dtype", "results", "values"),
    [
        # len(x) in float, x[-1] of strings in "U5" or object
        (float, [1, 2], np.dtype("int64")),
        ("U5", ["a", "bb"], np.dtype("U3")),
        (object, ["a", "bb"], np.dtype("U3")),
        (object, [1, "a"], np.dtype("U3")),
        (int, [True, False], np.dtype(bool)),
        (np.complex64, [1j, 2.0], np.dtype("complex128")),
        ("M8[D]", [np.datetime64(1, "D"), np.datetime64("NaT", "D")], np.dtype("M8[D]")),
        # results of no such kind are not asked, and no result neither
        (int, [None, np.array([1.5])], np.dtype("float64")),
        (int, [], np.dtype("float64")),
    ],
    ids=_named,
)
def test_check_requested_dtype_of_callable_results_takes(dtype, results, values):
    check_requested_dtype_of_callable_results(last_value, dtype, results, values)


@pytest.mark.parametrize(
    ("dtype", "results", "values", "message"),
    [
        # str(len(x)) in int
        (int, ["1", "22"], np.dtype("int64"), "the dtype of a result of strings is one of strings, not int64"),
        ("U1", ["a", "bb"], np.dtype("U3"), "the dtype <U1 is narrower than the strings of the values (2 characters)"),
        (
            "U3",
            ["a", 1],
            np.dtype("U3"),
            "the callable last_value answers strings, and a result of strings holds strings alone, not 1",
        ),
        # len(x) in "U5" or bool, x.mean() in int
        (
            "U5",
            [1, 2],
            np.dtype("int64"),
            "last_value of int64 values answers no string - dtype U5 is the dtype of a function that hands out strings",
        ),
        (bool, [1, 2], np.dtype("int64"), "function last_value requires a more complex datatype than bool"),
        (
            int,
            [1.5, 2.0],
            np.dtype("int64"),
            (
                "last_value of int64 values answers a float - dtype int is an integer dtype, which holds no "
                "fraction, no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        pytest.param(
            float,
            [1j],
            np.dtype("complex128"),
            (
                "function last_value cannot aggregate complex values into the non-complex dtype float - pass a "
                "complex dtype to keep the imaginary part"
            ),
            marks=xfail_dtype_named_by_str,
        ),
        # x[-1] of dates in float or in another unit, of durations in a dtype of dates
        (
            float,
            [np.datetime64(1, "D")],
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - last_value takes no dtype float64: "
                "cast the answer for their ticks or another unit"
            ),
        ),
        (
            "M8[s]",
            [np.datetime64(1, "D")],
            np.dtype("M8[D]"),
            (
                "an answer of datetime64[D] values keeps their dtype - last_value takes no dtype datetime64[s]: "
                "cast the answer for their ticks or another unit"
            ),
        ),
        (
            "M8[D]",
            [np.timedelta64(1, "D")],
            np.dtype("m8[D]"),
            (
                "last_value of timedelta64[D] values answers no date - dtype M8[D] is the dtype of a function "
                "that answers a value of temporal values of its kind"
            ),
        ),
        (
            "M8[D]",
            [np.datetime64(1, "D"), 5],
            np.dtype("M8[D]"),
            (
                "the callable last_value answers dates of datetime64[D], and a result of dates holds dates of "
                "datetime64[D] alone, not 5"
            ),
        ),
    ],
    ids=_named,
)
def test_check_requested_dtype_of_callable_results_refuses(dtype, results, values, message):
    """A dtype asked for of a callable of the caller follows the rules of ``first`` of values of the kind of its
    results, once it has run: a ``TypeError`` for any other."""
    with pytest.raises(TypeError) as raised:
        check_requested_dtype_of_callable_results(last_value, dtype, results, values)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    "dtype", [None, "=f8", "<f8", "f8", np.float64, int, "|b1", np.dtype("<U3"), "nonsense"], ids=_named
)
def test_check_requested_byte_order_takes(dtype):
    """The native byte order in any spelling, a dtype of no byte order; a dtype numpy does not read is left to the
    other checks."""
    check_requested_byte_order(dtype)


@pytest.mark.parametrize(
    ("dtype", "native"),
    [(">f8", "float64"), (">i2", "int16"), (">M8[s]", "datetime64[s]"), (">U3", "<U3")],
    ids=_named,
)
def test_check_requested_byte_order_refuses(dtype, native):
    with pytest.raises(ValueError) as raised:
        check_requested_byte_order(dtype)
    assert raised.type is ValueError
    assert str(raised.value) == (
        f"dtype {dtype} is of a non-native byte order, in which no result is computed - ask for {native} and cast "
        f"the result: result.astype('{dtype}')"
    )


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ((6, 127, -128), np.int8),
        ((0, 255), "uint8"),
        ((np.uint64(2**64 - 1),), np.uint64),
        ((0, 1, True), bool),
        ((), np.int8),
    ],
    ids=_named,
)
def test_check_integers_fit_dtype_takes(values, dtype):
    check_integers_fit_dtype(values, dtype)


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
        ((1, 2), bool, "the answer 2 is out of the range of bool, 0 to 1 - ask for a wider dtype or for none"),
        ((128,), "i1", "the answer 128 is out of the range of int8, -128 to 127 - ask for a wider dtype or for none"),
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
    ("check", "arguments"),
    [
        # the sums of the mean reach 2**53, which float64 holds exactly
        (check_integer_mean_overflow, (2**20, 2**33)),
        (check_integer_mean_overflow, (1, 2**53)),
        (check_integer_mean_overflow, (0, 2**63)),
        # the values of the variance span 2**63 - 1, the deviation int64 holds
        (check_integer_variance_span_overflow, (-(2**62), 2**62 - 1)),
        (check_integer_variance_span_overflow, (0, 2**63 - 1)),
        (check_integer_variance_span_overflow, (-5, 5)),
    ],
    ids=_named,
)
def test_check_integer_moments_take(check, arguments):
    check(*arguments)


@pytest.mark.parametrize(
    ("check", "arguments", "message"),
    [
        (
            check_integer_mean_overflow,
            (3, 2**52),
            (
                "cannot compute an exact mean of 3 integer values with magnitude up to 4503599627370496: their sums "
                "can exceed +/-9007199254740992, the range float64 represents exactly - cast the input to a float "
                "dtype to accept rounding, or use sum and len"
            ),
        ),
        (
            check_integer_mean_overflow,
            (2**53 + 1, 1),
            (
                "cannot compute an exact mean of 9007199254740993 integer values with magnitude up to 1: their sums "
                "can exceed +/-9007199254740992, the range float64 represents exactly - cast the input to a float "
                "dtype to accept rounding, or use sum and len"
            ),
        ),
        (
            check_integer_variance_span_overflow,
            (-(2**63), 0),
            (
                "cannot compute an exact variance: the integer values span [-9223372036854775808, 0], wider than "
                "+/-9223372036854775807, so centering each group on its first value would overflow the signed "
                "64-bit deviation - cast the input to a float dtype first"
            ),
        ),
        (
            check_integer_variance_span_overflow,
            (0, 2**64 - 1),
            (
                "cannot compute an exact variance: the integer values span [0, 18446744073709551615], wider than "
                "+/-9223372036854775807, so centering each group on its first value would overflow the signed "
                "64-bit deviation - cast the input to a float dtype first"
            ),
        ),
    ],
    ids=_named,
)
def test_check_integer_moments_refuse(check, arguments, message):
    """An integer mean float64 would round, and an integer variance whose centering int64 would overflow, are
    refused with a plain ``OverflowError``: a limit of the exact computation, not a value a dtype does not hold."""
    with pytest.raises(OverflowError) as raised:
        check(*arguments)
    assert raised.type is OverflowError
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
        (np.inf, "i", np.inf),
        (True, "f", True),
        # a complex number without an imaginary part among flags, and the float of its own width
        (5 + 0j, "b", 5),
        (np.complex64(3), "f", np.float32(3)),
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
        ("percentile", {"q": 50}),
        ("sum", {}),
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
        ("topk", {"k": "3"}, TypeError, "k must be a whole number of values, got '3'"),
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


@pytest.mark.parametrize(
    ("func", "q", "method"),
    [
        ("quantile", 0, "linear"),
        ("quantile", 1.0, "nearest"),
        ("nanquantile", np.float32(0.5), "higher"),
        ("percentile", 100, "midpoint"),
        ("nanpercentile", 0.5, "lower"),
    ],
    ids=_named,
)
def test_check_quantile_arguments_takes(func, q, method):
    check_quantile_arguments(func, q, method)


@pytest.mark.parametrize(
    ("func", "q", "method", "message"),
    [
        # a call wrong in the quantile and in the method is refused for the quantile
        ("percentile", 101, "cubic", "Percentiles must be in the range [0, 100]"),
        ("nanpercentile", -1, "linear", "Percentiles must be in the range [0, 100]"),
        ("quantile", 1.000001, "linear", "Quantiles must be in the range [0, 1]"),
        ("quantile", np.nan, "linear", "Quantiles must be in the range [0, 1]"),
        (
            "nanquantile",
            0.5,
            "Linear",
            "unknown interpolation method 'Linear' - use one of ['higher', 'linear', 'lower', 'midpoint', 'nearest']",
        ),
    ],
    ids=_named,
)
def test_check_quantile_arguments_refuses(func, q, method, message):
    with pytest.raises(ValueError) as raised:
        check_quantile_arguments(func, q, method)
    assert str(raised.value) == message


@pytest.mark.parametrize("idx_shape", [(2, 0), (0,), (3,), (2, 3)], ids=str)
def test_check_group_idx_rows_takes(idx_shape):
    check_group_idx_rows(idx_shape)


@pytest.mark.parametrize("idx_shape", [(0, 3), (0, 0)], ids=str)
def test_check_group_idx_rows_refuses(idx_shape):
    with pytest.raises(ValueError) as raised:
        check_group_idx_rows(idx_shape)
    assert str(raised.value) == "group_idx of two dimensions needs one row of labels per output dimension, it has none"


@pytest.mark.parametrize(
    ("group_idx", "size"),
    [
        (np.array([[0, 2], [0, 1]]), (3, 2)),
        # a row of no label, and of negative labels alone, names no group
        (np.zeros((2, 0), dtype=int), (0, 0)),
        (np.array([[0, 0], [-1, -1]]), (1, 0)),
    ],
    ids=["within", "no label", "negative labels"],
)
def test_check_labels_fit_dimensions_takes(group_idx, size):
    """Every row of labels against its own dimension of the size."""
    check_labels_fit_dimensions(group_idx, size)


@pytest.mark.parametrize(
    ("group_idx", "size", "message"),
    [
        (
            np.array([[0, 2], [0, 2**63]], dtype=np.uint64),
            (3, 2),
            "one or more indices are too large for size 2 of dimension 1",
        ),
        # the label the dimension counts to
        (np.array([[0, 3], [0, 1]]), (3, 2), "one or more indices are too large for size 3 of dimension 0"),
    ],
    ids=["beyond int64", "at the size"],
)
def test_check_labels_fit_dimensions_refuses(group_idx, size, message):
    with pytest.raises(ValueError) as raised:
        check_labels_fit_dimensions(group_idx, size)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    "size", [None, 3, 2**70, np.uint8(3), np.array(3), (3, np.int64(2)), [3, 2], np.array([3, 2]), ()], ids=repr
)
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
        (Fraction(3), "Fraction(3, 1)"),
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


@pytest.mark.parametrize(
    ("k", "desired"),
    [(0, 0), (3, 3), (np.int8(4), 4), (np.uint64(2**63), 2**63), (np.array(2), 2), (2**70, 2**70)],
    ids=repr,
)
def test_resolve_topk_count_takes(k, desired):
    """``k`` as the python int it is."""
    assert_same_value(resolve_topk_count(k), desired)


@pytest.mark.parametrize(
    ("k", "error", "message"),
    [
        (-1, ValueError, "k must not be negative, got -1"),
        (np.int64(-2), ValueError, "k must not be negative, got -2"),
        # a float is no count, also a whole one, and neither is a flag
        (2.0, TypeError, "k must be a whole number of values, got 2.0"),
        (np.True_, TypeError, "k must be a whole number of values, got np.True_"),
        (None, TypeError, "k must be a whole number of values, got None"),
    ],
    ids=repr,
)
def test_resolve_topk_count_refuses(k, error, message):
    with pytest.raises(error) as raised:
        resolve_topk_count(k)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize("ndim_idx", [1])
def test_check_topk_input_takes(ndim_idx):
    check_topk_input(ndim_idx)


@pytest.mark.parametrize("ndim_idx", [2, 3])
def test_check_topk_input_refuses(ndim_idx):
    with pytest.raises(ValueError) as raised:
        check_topk_input(ndim_idx)
    assert str(raised.value) == "the topk needs a flat group index, because its answer is a matrix with a row per group"


@pytest.mark.parametrize(("shape", "size", "k"), [((3, 2), 3, 2), ((0, 2), 0, 2), ((3, 0), 3, 0)], ids=str)
def test_check_topk_shape_takes(shape, size, k):
    check_topk_shape(np.zeros(shape), size, k)


@pytest.mark.parametrize(
    ("shape", "size", "k", "message"),
    [
        ((3, 1), 3, 2, "the topk of 3 groups with k=2 has the shape (3, 1)"),
        ((6,), 3, 2, "the topk of 3 groups with k=2 has the shape (6,)"),
    ],
    ids=str,
)
def test_check_topk_shape_refuses(shape, size, k, message):
    """A topk answers a row per group and ``k`` columns."""
    with pytest.raises(ValueError) as raised:
        check_topk_shape(np.zeros(shape), size, k)
    assert str(raised.value) == message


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
        lambda: check_result_fits_memory(count_groups_fitting_memory(8) + 1, 8),
    ],
    ids=["label", "label of uint64", "size", "size of rows of k", "groups", "one group beyond"],
)
def test_result_beyond_memory_is_refused_in_words(call):
    with pytest.raises(OutOfRangeError) as raised:
        call()
    assert str(raised.value) == (
        "the requested result would not fit the memory of this machine. Use npg.to_labels(group_idx) to compact "
        "sparse labels."
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: check_size_fits_memory(np.array([0, 2]), 3, 8),
        lambda: check_size_fits_memory(np.array([0, 1]), count_groups_fitting_memory(8), 8),
        lambda: check_result_fits_memory(0, 8),
        lambda: check_result_fits_memory(count_groups_fitting_memory(8), 8),
        # a group of no byte counts as one
        lambda: check_result_fits_memory(RESULT_BYTES_LIMIT, 0),
    ],
    ids=["size", "size at the limit", "no group", "groups at the limit", "groups of no byte"],
)
def test_result_within_memory_is_taken(call):
    call()


@pytest.mark.parametrize(
    ("group_idx", "size"),
    [(np.array([0, 2**51]), 2**50), ([0, 2**50], 2**50)],
    ids=["beyond the size", "at the size"],
)
def test_check_size_fits_memory_refuses_a_label_beyond_the_size(group_idx, size):
    """A label beyond a size that is beyond the memory is refused as a label beyond the size."""
    with pytest.raises(ValueError) as raised:
        check_size_fits_memory(group_idx, size, 8)
    assert raised.type is ValueError
    assert str(raised.value) == f"one or more indices are too large for size {size}"


@pytest.mark.parametrize("func", ["sum", "prod", "len"])
def test_check_scalar_input_takes(func):
    check_scalar_input(func)


@pytest.mark.parametrize("func", ["mean", "nansum", "max", "array"])
def test_check_scalar_input_refuses(func):
    """A single value stands for the values of a function that needs no more than the number of rows alone."""
    with pytest.raises(ValueError) as raised:
        check_scalar_input(func)
    assert str(raised.value) == "scalar inputs are supported only for 'sum', 'prod' and 'len'"


@pytest.mark.parametrize(
    "func",
    ["first", "nanlast", "len", "nunique", "max", "argmin", "sort", "array", "topk", "mode", last_value],
    ids=_named,
)
def test_check_string_function_takes(func):
    """The functions that count, order and hand out strings, and a callable of the caller."""
    check_string_function(func)


@pytest.mark.parametrize("func", ["sum", "nansum", "mean", "cumsum", "var", "median", "any"])
def test_check_string_function_refuses(func):
    with pytest.raises(TypeError) as raised:
        check_string_function(func)
    assert str(raised.value) == (
        f"{func} is not defined for strings - they are counted, ordered and handed out, by: first, last, len, "
        "nunique, max, min, argmax, argmin, sort, array, topk, mode"
    )


@pytest.mark.parametrize(
    ("check", "results"),
    [
        (check_callable_results_are_strings, ["a", np.str_("bb")]),
        (check_callable_results_are_strings, []),
        (check_callable_results_are_temporal, [np.datetime64(1, "s"), np.datetime64("NaT", "s")]),
        (check_callable_results_are_temporal, [np.timedelta64(1, "s"), np.timedelta64("NaT", "s")]),
        # results without a date or a duration are not asked
        (check_callable_results_are_temporal, [1, 2.0]),
        (check_callable_results_are_temporal, []),
    ],
    ids=_named,
)
def test_check_callable_results_are_of_one_kind_takes(check, results):
    check(last_value, results)


@pytest.mark.parametrize(
    ("check", "results", "message"),
    [
        (
            check_callable_results_are_strings,
            ["a", 1],
            "the callable last_value answers strings, and a result of strings holds strings alone, not 1",
        ),
        (
            check_callable_results_are_strings,
            ["a", b"b"],
            "the callable last_value answers strings, and a result of strings holds strings alone, not b'b'",
        ),
        (
            check_callable_results_are_strings,
            ["a", None],
            "the callable last_value answers strings, and a result of strings holds strings alone, not None",
        ),
        # a date of another unit, NaT too, a duration among dates, a number among durations
        (
            check_callable_results_are_temporal,
            [np.datetime64(1, "s"), np.datetime64(1, "ms")],
            (
                "the callable last_value answers dates of datetime64[s], and a result of dates holds dates of "
                "datetime64[s] alone, not np.datetime64('1970-01-01T00:00:00.001')"
            ),
        ),
        (
            check_callable_results_are_temporal,
            [np.datetime64(1, "s"), np.datetime64("NaT", "ms")],
            (
                "the callable last_value answers dates of datetime64[s], and a result of dates holds dates of "
                "datetime64[s] alone, not np.datetime64('NaT','ms')"
            ),
        ),
        (
            check_callable_results_are_temporal,
            [np.datetime64(1, "s"), np.timedelta64(1, "s")],
            (
                "the callable last_value answers dates of datetime64[s], and a result of dates holds dates of "
                "datetime64[s] alone, not np.timedelta64(1,'s')"
            ),
        ),
        (
            check_callable_results_are_temporal,
            [np.timedelta64(1, "s"), 5],
            (
                "the callable last_value answers durations of timedelta64[s], and a result of durations holds "
                "durations of timedelta64[s] alone, not 5"
            ),
        ),
    ],
    ids=_named,
)
def test_check_callable_results_are_of_one_kind_refuses(check, results, message):
    """A callable of the caller answers strings for every group or for none, and dates or durations of one dtype."""
    with pytest.raises(TypeError) as raised:
        check(last_value, results)
    assert str(raised.value) == message


# ---------------------------------------------------------------------------
# the fill and the dtype of a call, in ``fills`` and ``dtypes``


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "desired"),
    [
        # the default of the function against the dtype of the result: 0 where a nan default does not fit
        ("sum", DEFAULT_FILL_VALUE, np.int64, 0),
        ("mean", DEFAULT_FILL_VALUE, np.float64, np.nan),
        ("mean", DEFAULT_FILL_VALUE, None, np.nan),
        ("mean", DEFAULT_FILL_VALUE, np.int64, 0),
        ("max", DEFAULT_FILL_VALUE, np.float32, np.nan),
        ("any", DEFAULT_FILL_VALUE, bool, False),
        ("argmax", DEFAULT_FILL_VALUE, np.int64, -1),
        ("sort", DEFAULT_FILL_VALUE, np.int64, []),
        # a nan of a complex result in both parts, the squared magnitudes real
        ("mean", DEFAULT_FILL_VALUE, np.complex128, complex(np.nan, np.nan)),
        ("var", DEFAULT_FILL_VALUE, np.complex128, np.nan),
        # the empty string among strings
        ("first", DEFAULT_FILL_VALUE, "U3", ""),
        # a callable of the caller: the default of the dtype of its result
        (last_value, DEFAULT_FILL_VALUE, np.float64, np.nan),
        (last_value, DEFAULT_FILL_VALUE, np.int64, 0),
        (last_value, DEFAULT_FILL_VALUE, "U3", ""),
        (last_value, DEFAULT_FILL_VALUE, np.dtype("M8[s]"), np.datetime64("NaT", "s")),
        # a fill of the caller as it is, None of the collection too
        ("sum", 5, np.int8, 5),
        ("array", None, object, None),
    ],
    ids=_named,
)
def test_resolve_fill_value_takes(func, fill, dtype, desired):
    assert_same_value(resolve_fill_value(func, fill, dtype), desired)


@pytest.mark.parametrize(
    ("func", "dtype"), [("sum", np.int64), ("sort", np.int64), (last_value, np.float64)], ids=_named
)
def test_resolve_fill_value_refuses(func, dtype):
    """``None`` fills the object answer of the collecting function alone."""
    with pytest.raises(TypeError) as raised:
        resolve_fill_value(func, None, dtype)
    assert str(raised.value) == (
        "fill_value=None fills an object result, which is what func='array' returns and no other function does "
        "(the default of a function is asked for with DEFAULT_FILL_VALUE)"
    )


@pytest.mark.parametrize("fill", [0, 1, True, False, np.True_, 1.0], ids=repr)
def test_check_boolean_takes(fill):
    check_boolean(fill)


@pytest.mark.parametrize("fill", [2, -1, 0.5, None, "x"], ids=repr)
def test_check_boolean_refuses(fill):
    with pytest.raises(ValueError) as raised:
        check_boolean(fill)
    assert str(raised.value) == "Value not boolean"


@pytest.mark.parametrize(
    ("func", "fill", "dtype"),
    [
        ("sum", 5, np.int8),
        ("max", np.nan, np.float32),
        ("argmax", DEFAULT_FILL_VALUE, np.int8),
        (last_value, 2.0, np.int64),
        # without a dtype asked for, the result widens for the fill; a flag's fill is held to bool
        ("sum", 300, None),
        ("sum", DEFAULT_FILL_VALUE, None),
        ("any", DEFAULT_FILL_VALUE, None),
        ("any", 1.0, None),
    ],
    ids=_named,
)
def test_check_requested_fill_takes(func, fill, dtype):
    check_requested_fill(func, fill, dtype)


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "error", "message"),
    [
        ("sum", 300, np.int8, OutOfRangeError, "fill_value 300 is out of the range of int8, -128 to 127"),
        ("sum", "x", np.float64, TypeError, "fill_value 'x' is a string, which a result of float64 does not hold"),
        (
            last_value,
            1.5,
            np.int64,
            LossyConversionError,
            "fill_value 1.5 is no whole number, which a result of int64 does not hold",
        ),
        # the default of the function, too
        (
            "argmax",
            DEFAULT_FILL_VALUE,
            np.uint8,
            OutOfRangeError,
            "fill_value -1 is out of the range of uint8, 0 to 255",
        ),
        # a flag's fill against bool, without a dtype asked for
        ("any", 2, None, OutOfRangeError, "fill_value 2 is out of the range of bool, 0 to 1"),
        (
            "nanall",
            0.5,
            None,
            LossyConversionError,
            "fill_value 0.5 is no whole number, which a result of bool does not hold",
        ),
        (
            "sum",
            None,
            np.int64,
            TypeError,
            (
                "fill_value=None fills an object result, which is what func='array' returns and no other function "
                "does (the default of a function is asked for with DEFAULT_FILL_VALUE)"
            ),
        ),
    ],
    ids=_named,
)
def test_check_requested_fill_refuses(func, fill, dtype, error, message):
    """The fill of a dtype asked for, and the one of a flag, is refused before the input is read."""
    with pytest.raises(error) as raised:
        check_requested_fill(func, fill, dtype)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "values", "desired"),
    [
        ("sum", 5, None, np.dtype("int64"), 5),
        ("sum", 5, np.int8, None, 5),
        ("max", np.datetime64(1, "D"), None, np.dtype("M8[s]"), np.datetime64(1, "D")),
        ("array", None, None, np.dtype("float64"), None),
        ("any", DEFAULT_FILL_VALUE, None, np.dtype("float64"), DEFAULT_FILL_VALUE),
        # a position or a count as the integer it is
        ("argmax", 5.0, None, np.dtype("float64"), 5),
        ("len", np.float32(2.0), np.int8, np.dtype("float64"), 2),
        # a callable of the caller decides the kind of its results: its fill is asked of them once it has run
        (last_value, np.datetime64(1, "D"), None, np.dtype("float64"), np.datetime64(1, "D")),
    ],
    ids=_named,
)
def test_resolve_call_fill_value_takes(func, fill, dtype, values, desired):
    assert_same_value(resolve_call_fill_value(func, fill, dtype, values), desired)


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "values", "error", "message"),
    [
        (
            "sum",
            None,
            np.float64,
            np.dtype("float64"),
            TypeError,
            (
                "fill_value=None fills an object result, which is what func='array' returns and no other function "
                "does (the default of a function is asked for with DEFAULT_FILL_VALUE)"
            ),
        ),
        # the fill before the dtype asked for: of another kind than the values, of a position, of a flag
        (
            "sum",
            np.datetime64(1, "D"),
            "M8[D]",
            np.dtype("float64"),
            TypeError,
            "fill_value np.datetime64('1970-01-02') is a date, the values are numbers (float64) - a date is no number",
        ),
        (
            "argmax",
            1.5,
            np.float64,
            np.dtype("float64"),
            LossyConversionError,
            "argmax answers the position of a row - fill_value must be an integer, not 1.5",
        ),
        (
            "argmax",
            np.datetime64(1, "D"),
            None,
            np.dtype("M8[D]"),
            TypeError,
            (
                "aggregate 'argmax' answers the position of every group, not a temporal value - "
                "fill_value np.datetime64('1970-01-02') is a date, which names no position"
            ),
        ),
        (
            "any",
            [1],
            np.float64,
            np.dtype("float64"),
            TypeError,
            "fill_value [1] is a sequence, which a result of bool does not hold",
        ),
        # the dtype asked for, then the fill against it
        (
            "mean",
            0,
            np.int64,
            np.dtype("int64"),
            TypeError,
            (
                "mean of int64 values answers a float - dtype int64 is an integer dtype, which holds no fraction, "
                "no nan and no infinity: cast the values before the call or the answer after it"
            ),
        ),
        (
            "sum",
            300,
            np.int8,
            np.dtype("int64"),
            OutOfRangeError,
            "fill_value 300 is out of the range of int8, -128 to 127",
        ),
    ],
    ids=_named,
)
def test_resolve_call_fill_value_refuses(func, fill, dtype, values, error, message):
    """The checks that need no input, in their order: ``None``, the kind of the fill against the values, the fill of
    a position or a count, a flag's fill of one value, the dtype asked for, the fill against it."""
    with pytest.raises(error) as raised:
        resolve_call_fill_value(func, fill, dtype, values)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "requested"),
    [
        ("sum", 5, np.int64, True),
        ("max", np.nan, np.float32, True),
        ("first", "ab", "U3", False),
        ("sort", [], np.int64, False),
        ("sort", [], "U3", False),
        ("any", 1, np.int64, True),
        ("array", None, object, False),
        ("array", "x", object, False),
    ],
    ids=_named,
)
def test_check_result_fill_value_takes(func, fill, dtype, requested):
    check_result_fill_value(fill, dtype, func, requested=requested)


@pytest.mark.parametrize(
    ("func", "fill", "dtype", "requested", "error", "message"),
    [
        (
            "sum",
            "x",
            np.float64,
            False,
            TypeError,
            "fill_value 'x' is a string, which a result of float64 does not hold",
        ),
        (
            "sum",
            [1],
            np.int64,
            False,
            TypeError,
            "fill_value [1] is a sequence, which a result of int64 does not hold",
        ),
        # a flag's fill against bool, whatever the dtype
        ("any", 2, np.int64, False, OutOfRangeError, "fill_value 2 is out of the range of bool, 0 to 1"),
        # among strings a string no longer than they are
        (
            "first",
            "abcd",
            "U3",
            False,
            LossyConversionError,
            "the fill value 'abcd' is longer than the strings of the result (3 characters)",
        ),
        ("first", 5, "U3", False, ValueError, "the fill value of a result of strings is a string, not 5"),
        ("first", np.nan, "U3", False, ValueError, "the fill value of a result of strings is a string, not nan"),
        ("sort", ["a"], "U3", False, ValueError, "the fill value of a result of strings is a string, not ['a']"),
        # in any other dtype a fill numpy converts into it
        ("array", None, bool, False, ValueError, "Value not boolean"),
        ("array", None, np.int64, False, ValueError, "fill_value must be convertible into int64"),
    ],
    ids=_named,
)
def test_check_result_fill_value_refuses(func, fill, dtype, requested, error, message):
    with pytest.raises(error) as raised:
        check_result_fill_value(fill, dtype, func, requested=requested)
    assert raised.type is error
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("dtype", "result_dtype", "values", "fill", "desired_dtype", "desired_fill"),
    [
        # the dtype of the results, filled with its default
        (None, "i8", "i8", DEFAULT_FILL_VALUE, "i8", 0),
        # (the 0 of a result of flags is its False)
        (None, "?", "i8", DEFAULT_FILL_VALUE, "?", 0),
        (None, "U3", "U3", DEFAULT_FILL_VALUE, "U3", ""),
        (None, "M8[D]", "M8[D]", DEFAULT_FILL_VALUE, "M8[D]", np.datetime64("NaT", "D")),
        # no result of a number, a string, a date or a duration: the dtype of float and complex values, else float64
        (None, None, "i8", DEFAULT_FILL_VALUE, "f8", np.nan),
        (None, "O", "i8", DEFAULT_FILL_VALUE, "f8", np.nan),
        (None, None, "c8", DEFAULT_FILL_VALUE, "c8", complex(np.nan, np.nan)),
        # widened for a fill of the caller
        (None, "i8", "i8", np.nan, "f8", np.nan),
        (None, "i1", "i1", 300, "i4", 300),
        (None, "U3", "U3", "longer", "U6", "longer"),
        # a date or a duration is left to be read in the unit of the results
        (None, "M8[D]", "M8[D]", np.datetime64(36, "h"), "M8[D]", np.datetime64(36, "h")),
        # the dtype asked for
        ("f4", "i8", "i8", 1.5, "f4", 1.5),
        ("U5", "U3", "U3", DEFAULT_FILL_VALUE, "U5", ""),
    ],
    ids=_named,
)
def test_resolve_callable_dtype_and_fill_takes(dtype, result_dtype, values, fill, desired_dtype, desired_fill):
    """The dtype of the result of a callable of the caller and its fill, as of a named function whose default fill
    is a nan."""
    actual_dtype, actual_fill = resolve_callable_dtype_and_fill(
        last_value, dtype, None if result_dtype is None else np.dtype(result_dtype), np.dtype(values), fill
    )
    assert actual_dtype == np.dtype(desired_dtype)
    assert_same_value(actual_fill, desired_fill)


@pytest.mark.parametrize(
    ("dtype", "result_dtype", "fill", "error", "message"),
    [
        (
            "i8",
            "i8",
            1.5,
            LossyConversionError,
            "fill_value 1.5 is no whole number, which a result of int64 does not hold",
        ),
        ("i1", "i8", 300, OutOfRangeError, "fill_value 300 is out of the range of int8, -128 to 127"),
        # a complex fill of real results, a nan among flags
        (None, "f8", 1j, TypeError, "fill_value 1j is a complex number, which a result of float64 does not hold"),
        (
            None,
            "?",
            np.nan,
            LossyConversionError,
            "fill_value nan is no whole number, which a result of bool does not hold",
        ),
        (
            None,
            "f8",
            np.datetime64(1, "D"),
            TypeError,
            (
                "fill_value np.datetime64('1970-01-02') is a date, the results of the callable are numbers (float64) "
                "- a date is no number"
            ),
        ),
        (None, "U3", 5, ValueError, "the fill value of a result of strings is a string, not 5"),
    ],
    ids=_named,
)
def test_resolve_callable_dtype_and_fill_refuses(dtype, result_dtype, fill, error, message):
    """A fill of the caller the result of a callable does not hold is refused as for the named functions."""
    with pytest.raises(error) as raised:
        resolve_callable_dtype_and_fill(last_value, dtype, np.dtype(result_dtype), np.dtype(result_dtype), fill)
    assert raised.type is error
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
