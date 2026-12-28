"""``to_labels`` of every backend that labels, against ``to_labels_ref`` and, for big
columns, the properties of a labeling, below and above the thread floor of numba.
"""

from __future__ import annotations

import collections
import datetime
import enum
import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.npg_numpy.labeling import Labeling, argsort_values
from numpy_groupies.tests.helpers import deselect_when
from numpy_groupies.tests.labeling.helpers import (
    COLUMN_SCALES,
    COLUMN_SHAPES,
    MISSING_ARGUMENTS,
    SMALL_COLUMN_NAMES,
    UNSORTABLE_MISSING,
    WITH_MISSING,
    assert_same_labeling,
    assert_valid_labeling,
    shaped_key_columns,
)
from numpy_groupies.validation import (
    LABEL_OF_MISSING_NOT_UNSIGNED,
    LABELS_DO_NOT_FIT,
    LABELS_DTYPE_NOT_INTEGER,
    VALUES_CONVERTED,
    VALUES_MASKED,
    VALUES_NOT_1D,
    VALUES_NOT_ORDERED,
    VALUES_OF_COLUMN_CONVERTED,
    byte_order_refusal,
)

both_sort_orders = pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
# the missing objects among strings do not compare: their sort is refused (``test_to_labels_refuses``) unless the
# default takes them all out
no_sort_of_missing_objects = deselect_when(
    lambda column, sort, missing: column in UNSORTABLE_MISSING and sort and missing != "default",
    reason="the sort of missing objects among strings is refused",
)


def _missing_kwargs(missing):
    """The keywords of ``to_labels`` for a name of ``MISSING_ARGUMENTS``: none for the default."""
    return {} if missing == "default" else {"missing": MISSING_ARGUMENTS[missing]}


# every column with the default (the missing values of numpy and python) and with missing=() (every value labeled)
_EVERY_COLUMN = [
    pytest.param(column, missing, id=f"{column}-{missing}") for missing in ("default", "nothing") for column in SMALL_COLUMN_NAMES
]
# a missing= of the caller replaces the default, asked of a column where its values occur
_NAMED_BY_THE_CALLER = [
    pytest.param("objects with missing", "None", id="objects with missing-None"),
    pytest.param("float64", "None", id="float64-None"),
    pytest.param("int64", "-1", id="int64--1"),
    pytest.param("int64", "-1 and 0", id="int64--1 and 0"),
    pytest.param("int64", "-1 and 0 of a range", id="int64--1 and 0 of a range"),
    pytest.param("float zeros and nans", "nan alone", id="float zeros and nans-nan alone"),
    pytest.param("objects with missing", "nan and NaT", id="objects with missing-nan and NaT"),
    pytest.param("datetime64[D]", "nan and NaT", id="datetime64[D]-nan and NaT"),
    pytest.param("unicode with empty", "empty string", id="unicode with empty-empty string"),
    pytest.param("unicode with empty", "strings and nan", id="unicode with empty-strings and nan"),
    pytest.param("datetime64[D]", "a date", id="datetime64[D]-a date"),
    # a value that cannot occur in the dtype is none of its values
    pytest.param("float64", "empty string", id="float64-empty string"),
]


def _import_pandas():
    """pandas, imported by the rows that need it: without pandas these rows alone are skipped."""
    return pytest.importorskip("pandas")


def _import_polars():
    """polars, as ``_import_pandas``."""
    return pytest.importorskip("polars")


# a date or a duration of python or pandas in missing= is the one of numpy, the NaT of pandas a NaT, the NA of pandas
# what None is (None and the NA); the desired labels by hand, as the reference compares numpy's scalars alone
_DATES = np.array(["2021-01-02", "NaT", "2021-01-03"], dtype="M8[D]")
_DURATIONS = np.array([5, "NaT", 7], dtype="m8[s]")
_MISSING_OF_PYTHON_AND_PANDAS = [
    pytest.param(lambda: _DATES, lambda: _import_pandas().NaT, [0, -1, 1], id="NaT of pandas"),
    pytest.param(lambda: _DATES, lambda: _import_pandas().Timestamp("2021-01-03"), [0, 1, -1], id="Timestamp"),
    pytest.param(lambda: _DATES, lambda: datetime.datetime(2021, 1, 3), [0, 1, -1], id="datetime"),
    pytest.param(lambda: _DATES, lambda: datetime.date(2021, 1, 2), [-1, 0, 1], id="date"),
    pytest.param(
        lambda: _DATES,
        lambda: _import_pandas().Series(_import_pandas().to_datetime(["2021-01-02", None])),
        [-1, -1, 0],
        id="column of dates",
    ),
    pytest.param(lambda: _DURATIONS, lambda: _import_pandas().NaT, [0, -1, 1], id="NaT of pandas among durations"),
    pytest.param(lambda: _DURATIONS, lambda: _import_pandas().Timedelta(7, "s"), [0, 1, -1], id="Timedelta"),
    pytest.param(lambda: _DURATIONS, lambda: datetime.timedelta(seconds=5), [-1, 0, 1], id="timedelta"),
    pytest.param(
        lambda: np.array(["b", _import_pandas().NA, None, "a"], dtype=object),
        lambda: _import_pandas().NA,
        [0, -1, -1, 1],
        id="NA of pandas",
    ),
    pytest.param(lambda: np.array(["b", None, "a", np.nan], dtype=object), lambda: None, [0, -1, 1, 2], id="None alone"),
]


@pytest.mark.parametrize(("make_values", "make_missing", "desired"), _MISSING_OF_PYTHON_AND_PANDAS)
def test_to_labels_missing_of_python_and_pandas(impl, make_values, make_missing, desired):
    actual = impl.to_labels(make_values(), missing=make_missing())
    assert actual.tolist() == desired


# the labels in int64 of the other byte order than the machine's
_NON_NATIVE_INT64 = np.dtype(np.int64).newbyteorder()
_NON_NATIVE_WORDS = re.escape(str(byte_order_refusal(_NON_NATIVE_INT64)))


@no_sort_of_missing_objects
@both_sort_orders
@pytest.mark.parametrize(
    ("column", "missing"),
    [*_EVERY_COLUMN, *_NAMED_BY_THE_CALLER],
)
def test_to_labels_matches_reference(impl, small_columns, small_column_labels, column, sort, missing):
    """Every dtype, with the values that are awkward in it: the labels and the values of the labels
    (``return_uniques=True``), the values ``missing`` names in no group (-1)."""
    actual = impl.to_labels(small_columns[column], sort=sort, return_uniques=True, **_missing_kwargs(missing))
    assert_same_labeling(actual, small_column_labels(column, sort, missing, return_uniques=True))


@both_sort_orders
@pytest.mark.parametrize("scale", COLUMN_SCALES)
@pytest.mark.parametrize("shape", COLUMN_SHAPES)
def test_to_labels_key_columns(impl, rng, shape, scale, sort):
    """The sizes a backend decides about: the threads it takes, and the growth of what it keeps the values in.

    Every shape is asked below the floor of the threads and at it or above -
    the sequential pass and the parallel one answer the same questions.
    """
    for values in shaped_key_columns(rng, shape, scale).values():
        assert_valid_labeling(values, impl.to_labels(values, sort=sort, return_uniques=True), sort)


# all distinct, in a random order
_IDS = np.random.default_rng(0).permutation(5000)
# numpy's default argsort and that of the ticks of the dates order distinct values as the stable sort does, the nan
# and the NaT last
_DISTINCT_VALUES = [
    pytest.param(_IDS * 7 - 1000, id="int64"),
    pytest.param(_IDS.astype(np.uint64) + np.uint64(2**63 - 5), id="uint64 beyond int64"),
    pytest.param(np.where(_IDS == 17, np.nan, _IDS * 0.25 - 3.0), id="float64"),
    pytest.param(np.where(_IDS == 17, np.nan, _IDS * 0.25 - 3.0).astype(np.float32), id="float32"),
    pytest.param(np.where(_IDS == 17, np.datetime64("NaT", "s"), (_IDS * 86_400).astype("M8[s]")), id="datetime64"),
    pytest.param(np.where(_IDS == 17, np.timedelta64("NaT", "s"), (_IDS * 86_400).astype("m8[s]")), id="timedelta64"),
    pytest.param(_IDS.astype("U4"), id="str"),
]


@pytest.mark.parametrize("values", _DISTINCT_VALUES)
def test_argsort_values_of_distinct_values(values):
    assert argsort_values(values).tolist() == np.argsort(values, kind="stable").tolist()


# the labels by default, the labeling of the labels and the uniques with return_uniques=True
_FORMS_OF_A_LIST = [
    pytest.param(lambda: ["b", "a", "b", "c"], {}, [0, 1, 0, 2], id="first appearance"),
    pytest.param(lambda: ["b", "a", "b", "c"], {"sort": True}, [1, 0, 1, 2], id="sorted"),
    pytest.param(
        lambda: ["b", "a", "b", "c"],
        {"return_uniques": True},
        ([0, 1, 0, 2], ["b", "a", "c"]),
        id="first appearance with uniques",
    ),
    pytest.param(
        lambda: ["b", "a", "b", "c"],
        {"sort": True, "return_uniques": True},
        ([1, 0, 1, 2], ["a", "b", "c"]),
        id="sorted with uniques",
    ),
]


class _Color(str, enum.Enum):
    """Strings that ``str()`` writes as the names of the members ("_Color.RED")."""

    RED = "r"
    GREEN = "g"


_SORTED = {"sort": True, "return_uniques": True}
_BIG = 2**53
# what numpy would read as other values is read as the items; the values of a list and of a column of pandas or polars
_VALUES_AS_THEY_ARE = [
    pytest.param(lambda: ["b", np.nan, "a", np.nan], _SORTED, ([1, -1, 0, -1], ["a", "b"]), id="nan among strings"),
    pytest.param(lambda: ["a\0", "a", "a\0"], _SORTED, ([1, 0, 1], np.array(["a", "a\0"], dtype=object)), id="null character"),
    pytest.param(
        lambda: [_Color.RED, _Color.GREEN, "r"],
        _SORTED,
        ([1, 0, 1], np.array([_Color.GREEN, _Color.RED], dtype=object)),
        id="enum of strings",
    ),
    pytest.param(lambda: [1.0, 1e300, 1, np.nan], _SORTED, ([0, 1, 0, -1], [1.0, 1e300]), id="large floats"),
    pytest.param(
        lambda: np.array([_BIG, _BIG + 1, np.nan], dtype=object),
        _SORTED,
        ([0, 1, -1], [_BIG, _BIG + 1]),
        id="large integers as objects",
    ),
    pytest.param(
        lambda: [*np.array(["2021", "2020"], dtype="M8[ns]"), np.datetime64("NaT", "D")],
        _SORTED,
        ([1, 0, -1], np.array(["2020", "2021"], dtype="M8[ns]")),
        id="nanoseconds",
    ),
    # (one second and one nanosecond before 1970 are the tick -1 of their units)
    pytest.param(
        lambda: [np.datetime64(-1, "s"), np.datetime64(-1, "ns")],
        _SORTED,
        ([0, 1], np.array([-(10**9), -1], dtype="M8[ns]")),
        id="dates of two units",
    ),
    # (the ticks of 1970 and of a NaT are the same in every unit)
    *(
        pytest.param(
            lambda dates=dates: dates, _SORTED, ([0, 0, -1], np.array(["1970"], dtype="M8[ns]")), id=f"1970 in two units, {name}"
        )
        for name, dates in [
            ("days first", [np.datetime64(0, "D"), np.datetime64(0, "ns"), np.datetime64("NaT", "D")]),
            ("nanoseconds first", [np.datetime64(0, "ns"), np.datetime64(0, "D"), np.datetime64("NaT", "D")]),
            ("nanoseconds of a NaT", [np.datetime64(0, "D"), np.datetime64(0, "D"), np.datetime64("NaT", "ns")]),
        ]
    ),
    pytest.param(
        lambda: [np.array("2021", dtype="M8[D]"), np.datetime64("2020-01-01", "D"), np.array("2021", dtype=">M8[D]")],
        _SORTED,
        ([1, 0, 1], np.array(["2020-01-01", "2021-01-01"], dtype="M8[D]")),
        id="dates as arrays without a dimension",
    ),
    pytest.param(
        lambda: _import_pandas().Series([_BIG, _BIG + 1], dtype="Int64"), _SORTED, ([0, 1], [_BIG, _BIG + 1]), id="Int64"
    ),
    pytest.param(lambda: _import_pandas().Series([1.5, None], dtype="Float64"), _SORTED, ([0, -1], [1.5]), id="Float64 with NA"),
    # by their values, not in the order of the categories
    pytest.param(
        lambda: _import_pandas().Categorical(["b", "a"], categories=["b", "a"]), _SORTED, ([1, 0], ["a", "b"]), id="Categorical"
    ),
    pytest.param(lambda: _import_polars().Series(["b", None, "a"]), _SORTED, ([1, -1, 0], ["a", "b"]), id="polars strings"),
    pytest.param(lambda: _import_polars().Series([2, 1, 2]), _SORTED, ([1, 0, 1], [1, 2]), id="polars integers"),
]


@pytest.mark.parametrize(("make_values", "kwargs", "desired"), [*_FORMS_OF_A_LIST, *_VALUES_AS_THEY_ARE])
def test_to_labels_of_list_or_column(impl, make_values, kwargs, desired):
    actual = impl.to_labels(make_values(), **kwargs)
    assert isinstance(actual, Labeling) is kwargs.get("return_uniques", False)
    np.testing.assert_equal(actual, desired)
    if isinstance(actual, Labeling) and isinstance(desired[1], np.ndarray):
        # (dates of different units are equal)
        assert actual.uniques.dtype == desired[1].dtype


@pytest.mark.parametrize(
    ("missing", "has_na"),
    # pandas takes the missing values for one, where with missing=() each object is the one it is
    [("default", True), ("nothing", False)],
)
def test_to_labels_matches_pandas(impl, missing, has_na):
    """The missing values of pandas - ``None``, the nan and its NA - get the label -1 of pandas' sentinel."""
    pd = pytest.importorskip("pandas")
    others = [pd.NA, np.nan] if has_na else [None, None]
    column = pd.Series(["b", "a", None, "b", others[0], "c", others[1], None], dtype=object)
    codes, uniques = pd.factorize(column, use_na_sentinel=has_na)
    labels, actual_uniques = impl.to_labels(column, return_uniques=True, **_missing_kwargs(missing))
    assert labels.tolist() == codes.tolist()
    assert actual_uniques.tolist()[:2] == list(uniques[:2])


def test_to_labels_objects(impl):
    """The objects need not compare, and with ``missing=()`` a missing one is told by its identity.

    What python calls equal shares a label - the 1 and the 1.0 - and the value
    of the label is the one that appeared first.
    """
    values = np.array(["b", None, "a", None, np.nan, 1, 1.0, np.nan], dtype=object)
    actual = impl.to_labels(values, missing=(), return_uniques=True)
    assert actual.labels.tolist() == [0, 1, 2, 1, 3, 4, 4, 3]
    assert actual.uniques[:3].tolist() == ["b", None, "a"]
    assert type(actual.uniques[4]) is int


# refused: a sort that takes None for a value (missing=() names nothing missing), of objects that do not compare;
# objects that have no hash; values of two dimensions; a dtype of the labels of another byte order or no integer
# dtype; the label -1 of a missing value in an unsigned dtype
_REFUSED_VALUES = [
    pytest.param(
        lambda: np.array(["b", None, "a"], dtype=object),
        {"sort": True, "missing": ()},
        TypeError,
        re.escape(VALUES_NOT_ORDERED.partition("{")[0]),
        id="sort of uncomparable objects",
    ),
    pytest.param(
        lambda: np.array(["b", None], dtype=np.dtypes.StringDType(na_object=None)),
        {"sort": True, "missing": ()},
        TypeError,
        re.escape(VALUES_NOT_ORDERED.partition("{")[0]),
        id="sort of strings and None",
    ),
    pytest.param(lambda: np.array([[1], "a"], dtype=object), {}, TypeError, "unhashable", id="unhashable objects"),
    pytest.param(lambda: [[1, 2], [3, 4]], {}, ValueError, "1d", id="2d"),
    # a dtype of a non-native byte order, as aggregate refuses it, before the values are looked at
    pytest.param(
        lambda: np.array([1.0, 2.0, 1.0]), {"dtype": _NON_NATIVE_INT64}, ValueError, _NON_NATIVE_WORDS, id="non-native dtype"
    ),
    pytest.param(
        lambda: [[1, 2], [3, 4]], {"dtype": _NON_NATIVE_INT64}, ValueError, _NON_NATIVE_WORDS, id="non-native dtype of 2d"
    ),
    # and a dtype that is no integer dtype
    pytest.param(
        lambda: [[1, 2], [3, 4]],
        {"dtype": np.float64},
        TypeError,
        re.escape(LABELS_DTYPE_NOT_INTEGER.split("{")[0]),
        id="float dtype of 2d",
    ),
    # the label -1 of a missing value in an unsigned dtype
    pytest.param(
        lambda: np.array([1.0, np.nan]),
        {"dtype": np.uint16},
        npg.OutOfRangeError,
        re.escape(LABEL_OF_MISSING_NOT_UNSIGNED.format(dtype=np.dtype(np.uint16))),
        id="missing value in unsigned dtype",
    ),
]


class _IntegersAsObjects(list):
    """A column of ``Int64`` that hands its items over as objects, as the ones of pandas before 2.2 do."""

    @property
    def dtype(self):
        return _import_pandas().Int64Dtype()

    def __array__(self, dtype=None, copy=None):
        return np.array(list(self), dtype=object)


# values numpy reads as other ones, which would share a label or be another date
_CONVERTED_VALUES = [
    *(
        pytest.param(lambda values=values: values, {}, TypeError, re.escape(VALUES_CONVERTED), id=name)
        for name, values in [
            ("number and string", [1, "1"]),
            ("bytes and string", [b"a", "a"]),
            ("integers made floats", [2**63 + 1, -1]),
            ("large integer and nan", [2**53 + 1, np.nan]),
            ("date and duration", [np.datetime64("2020-01-01"), np.timedelta64(1, "D")]),
            ("duration and number", [np.timedelta64(1, "s"), 1]),
            ("number and duration", [1, np.timedelta64(1, "s")]),
            ("date far for ns", [np.datetime64("2500-01-01"), np.datetime64("2020-01-01", "ns")]),
            ("date far for us", [np.datetime64(1, "us"), np.datetime64("300000-01-01", "D")]),
            ("far duration", [np.timedelta64(10**6, "D"), np.timedelta64(1, "ns")]),
            ("date far for ns in a deque", collections.deque([np.datetime64("2500-01-01"), np.datetime64(1, "ns")])),
        ]
    ),
    pytest.param(
        lambda: np.ma.array([1, 2], mask=[True, False]), {}, NotImplementedError, re.escape(VALUES_MASKED), id="masked array"
    ),
    pytest.param(
        lambda: _import_pandas().Series([1, None], dtype="Int64"),
        {},
        NotImplementedError,
        re.escape(VALUES_OF_COLUMN_CONVERTED.format(dtype="Int64")),
        id="Int64 with NA",
    ),
    pytest.param(
        lambda: _IntegersAsObjects([1, None]),
        {},
        NotImplementedError,
        re.escape(VALUES_OF_COLUMN_CONVERTED.format(dtype="Int64")),
        id="Int64 with NA as objects",
    ),
    pytest.param(
        lambda: _import_pandas().Categorical([1, None]),
        {},
        NotImplementedError,
        re.escape(VALUES_OF_COLUMN_CONVERTED.format(dtype="category")),
        id="integer categories with NA",
    ),
    pytest.param(
        lambda: _import_polars().Series([1, None]),
        {},
        NotImplementedError,
        re.escape(VALUES_OF_COLUMN_CONVERTED.format(dtype="Int64")),
        id="polars integers with null",
    ),
    pytest.param(
        lambda: _import_polars().Series([datetime.time(1), None]),
        {},
        NotImplementedError,
        re.escape(VALUES_OF_COLUMN_CONVERTED.format(dtype="Time")),
        id="polars times",
    ),
    pytest.param(lambda: [[1], [1, 2]], {}, ValueError, re.escape(VALUES_NOT_1D), id="lists of different lengths"),
]


@pytest.mark.parametrize(("make_values", "kwargs", "error", "words"), [*_REFUSED_VALUES, *_CONVERTED_VALUES])
def test_to_labels_refuses(impl, make_values, kwargs, error, words):
    with pytest.raises(error, match=words):
        impl.to_labels(make_values(), **kwargs)


@deselect_when(
    lambda column, dtype, missing: missing == "default" and column in WITH_MISSING and np.dtype(dtype).kind == "u",
    reason="the label -1 of a missing value is refused in an unsigned dtype",
)
@no_sort_of_missing_objects
@both_sort_orders
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize(
    ("column", "missing"),
    # missing=() differs from the default only where a value of the default is there
    [
        *((column, "default") for column in SMALL_COLUMN_NAMES),
        *((column, "nothing") for column in sorted(WITH_MISSING)),
    ],
)
def test_to_labels_of_dtype(impl, small_columns, small_column_labels, column, dtype, sort, missing):
    """The labels alone (the default of ``return_uniques``) in the dtype asked for, signed or not, are the labels of
    the default one - an unsigned one for values without a missing one as well."""
    actual = impl.to_labels(small_columns[column], sort=sort, dtype=dtype, **_missing_kwargs(missing))
    assert actual.dtype == np.dtype(dtype)
    assert actual.tolist() == small_column_labels(column, sort, missing).tolist()


def test_to_labels_dtype_is_intp_by_default(impl):
    assert impl.to_labels(np.array(["b", "a"])).dtype == np.intp
    assert impl.factorize(np.array([2.0, 1.0]), sort=True).labels.dtype == np.intp


def test_to_labels_refuses_dtype_too_narrow_for_values(impl):
    """Every value may be one of its own: the dtype has to count up to the
    number of the values, whatever the number of the distinct ones."""
    assert impl.to_labels(np.zeros(128), dtype=np.int8).dtype == np.int8
    assert impl.to_labels(np.zeros(256), dtype=np.uint8).dtype == np.uint8
    with pytest.raises(npg.OutOfRangeError, match=re.escape(LABELS_DO_NOT_FIT.format(rows=129, dtype="int8"))):
        impl.to_labels(np.zeros(129), dtype=np.int8)
    with pytest.raises(npg.OutOfRangeError, match=re.escape(LABELS_DO_NOT_FIT.format(rows=257, dtype="uint8"))):
        impl.factorize(np.zeros(257, dtype=object), dtype=np.uint8)


@pytest.mark.parametrize("dtype", [np.float64, np.bool_, "U3"])
def test_to_labels_refuses_dtype_that_is_no_integer_one(impl, dtype):
    with pytest.raises(TypeError, match=re.escape(LABELS_DTYPE_NOT_INTEGER.format(dtype=np.dtype(dtype)))):
        impl.to_labels([1, 2], dtype=dtype)


# the keywords of factorize are the ones of to_labels but return_uniques
_FACTORIZED = [
    pytest.param("float64", {}, id="float64"),
    pytest.param("unicode", {"sort": True}, id="unicode"),
    pytest.param("objects with missing", {"missing": ()}, id="objects with missing"),
    pytest.param("int64", {"missing": -1, "dtype": np.int32}, id="int64"),
]


@pytest.mark.parametrize(("column", "kwargs"), _FACTORIZED)
def test_factorize_is_to_labels_with_uniques(impl, small_columns, column, kwargs):
    """``factorize`` is always the labeling, as ``to_labels(..., return_uniques=True)`` returns it."""
    actual = impl.factorize(small_columns[column], **kwargs)
    assert isinstance(actual, Labeling)
    desired = impl.to_labels(small_columns[column], return_uniques=True, **kwargs)
    assert_same_labeling(actual, desired, kwargs.get("dtype", np.intp))


# the values of labels are the uniques gathered by them, as unpack gathers; the label -1 of a value in no group
# holds the fill, by default the missing value of the uniques
_INVERSES = [
    pytest.param(["b", "a", "b"], {}, (), ["b", "a"], id="the uniques"),
    pytest.param(["b", "a", "b"], {}, ([1, 0, 1],), ["a", "b", "a"], id="labels"),
    pytest.param([1.5, np.nan, 1.5], {}, ([0, -1, 0],), [1.5, np.nan, 1.5], id="-1 of floats"),
    pytest.param(["b", "", "a"], {"missing": ""}, ([0, -1, 1], "?"), ["b", "?", "a"], id="-1 of strings with a fill"),
    pytest.param([3, -1, 3], {"missing": -1}, ([0, -1, 0], np.nan), [3.0, np.nan, 3.0], id="-1 of integers with nan"),
]


@pytest.mark.parametrize(("values", "kwargs", "args", "desired"), _INVERSES)
def test_inverse(impl, values, kwargs, args, desired):
    labeling = impl.to_labels(values, return_uniques=True, **kwargs)
    np.testing.assert_array_equal(labeling.inverse(*args), desired)


def test_labels_feed_aggregate(impl):
    """The row of a missing value is in no group: ``skip_negative_idx`` skips it, and ``unpack`` gives it the fill
    on the way back to the rows."""
    labels, uniques = impl.to_labels(np.array(["a", "b", None, "a", "c"], dtype=object), return_uniques=True)
    sums = impl.aggregate(labels, np.array([1.0, 2.0, 8.0, 3.0, 4.0]), func="sum", skip_negative_idx=True)
    assert dict(zip(uniques.tolist(), sums.tolist())) == {"a": 4.0, "b": 2.0, "c": 4.0}
    np.testing.assert_array_equal(impl.unpack(labels, sums), [4.0, 2.0, np.nan, 4.0, 4.0])


def test_package_binds_numba_labeling():
    assert npg.to_labels is npg.npg_numba.to_labels
    assert npg.factorize is npg.npg_numba.factorize
    assert npg.to_labels_nb is npg.npg_numba.to_labels
    assert npg.to_labels_np is npg.npg_numpy.to_labels
