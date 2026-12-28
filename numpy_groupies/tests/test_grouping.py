"""The groupby over named columns, without a dataframe library: a mapping of arrays."""

import datetime
import re
import subprocess
import sys
import textwrap
from collections import defaultdict

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.grouping import KeyColumn, label_keys, read_package_functions
from numpy_groupies.validation import (
    AGG_FUNCTION_NOT_NAMED,
    AGG_RESULT_NOT_READ,
    COMBINED_LABELS_TOO_MANY,
    FUNCTION_TAKES_NO_ARGUMENT,
    FUNCTIONS_TAKE_NO_ARGUMENT,
    GROUPBY_COLUMN_NOT_FOUND,
    GROUPBY_FUNCTION_UNKNOWN,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_NOT_ITERATED,
    GROUPBY_OPTION_NOT_BOOL,
    GROUPBY_RESULT_NAME_TAKEN,
    GROUPBY_SELECTED_TWICE,
    GROUPBY_TYPE_UNKNOWN,
    LABEL_KEYS_LENGTHS,
    LABEL_KEYS_NOT_LABELS,
    OBJECT_COLUMN_NOT_STRINGS,
    QUANTILE_NOT_A_NUMBER,
    VALUES_CONVERTED,
    VALUES_MASKED,
    VALUES_NOT_1D,
)

DATA = {
    "key": np.array(["b", "a", "b", "c", "a"]),
    "num": np.array([2, 1, 2, 1, 2]),
    "x": np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
    "i": np.array([1, 2, 3, 4, 5]),
    "word": np.array(["pear", None, "fig", np.nan, "apple"], dtype=object),
}


def test_groupby_single_key():
    actual = npg.groupby(DATA, "key")["i"].sum()
    assert actual["key"].tolist() == ["a", "b", "c"]
    assert actual["i"].tolist() == [7, 4, 4]


def test_groupby_first_appearance_order():
    actual = npg.groupby(DATA, "key", sort=False)["i"].sum()
    assert actual["key"].tolist() == ["b", "a", "c"]
    assert actual["i"].tolist() == [4, 7, 4]


@pytest.mark.parametrize("byteorder", ["=", ">"])
def test_groupby_several_keys(byteorder):
    # keys of another byte order, labeled ("key") and taken as labels ("num"), answer as the native ones
    data = {name: DATA[name].astype(DATA[name].dtype.newbyteorder(byteorder)) for name in ("key", "num", "i")}
    actual = npg.groupby(data, ["key", "num"])["i"].sum()
    assert actual["key"].tolist() == ["a", "a", "b", "c"]
    assert actual["num"].tolist() == [1, 2, 2, 1]
    assert actual["i"].tolist() == [2, 5, 4, 4]
    assert actual["key"].dtype.isnative and actual["num"].dtype.isnative


def test_groupby_keys_as_array():
    actual = npg.groupby(DATA, DATA["num"] % 2)["i"].sum()
    assert actual["key_0"].tolist() == [0, 1]
    assert actual["i"].tolist() == [9, 6]


def test_groupby_all_columns_leaves_keys_and_non_numeric_out():
    actual = npg.groupby(DATA, "num").mean()
    assert list(actual) == ["num", "x", "i"]


@pytest.mark.parametrize(
    "name, func, skipna, desired",
    [
        ("x", "sum", True, [7.0, 1.0, 4.0]),
        ("x", "sum", False, [7.0, np.nan, 4.0]),
        # a missing string (None, nan) is skipped as well; the answer is one of numpy strings, masked
        # (None here) for a group of missing ones
        ("word", "min", True, ["apple", "fig", None]),
        ("word", "min", False, [None, "fig", None]),
    ],
)
def test_groupby_skipna(name, func, skipna, desired):
    for actual in (
        getattr(npg.groupby(DATA, "key", skipna=skipna)[name], func)()[name],
        getattr(npg.groupby(DATA, "key")[name], func)(skipna=skipna)[name],
    ):
        assert actual.dtype.kind in "fU"
        np.testing.assert_array_equal(np.ma.asarray(actual).tolist(), desired)


def test_groupby_count_and_size():
    grouped = npg.groupby(DATA, "key")
    assert grouped["x"].count()["x"].tolist() == [2, 1, 1]
    assert grouped.size()["size"].tolist() == [2, 2, 1]
    assert grouped.ngroups == 3


def test_groupby_std_ddof():
    grouped = npg.groupby(DATA, "key")["i"]
    np.testing.assert_allclose(grouped.std()["i"][:2], [np.std([2, 5], ddof=1), np.std([1, 3], ddof=1)])
    np.testing.assert_allclose(grouped.std(ddof=0)["i"], [1.5, 1.0, 0.0])


def test_groupby_agg_forms():
    grouped = npg.groupby(DATA, "key")
    assert grouped.agg({"i": "sum", "x": "count"})["x"].tolist() == [2, 1, 1]
    named = grouped.agg(total=("i", "sum"), top=("i", "max"))
    assert named["total"].tolist() == [7, 4, 4]
    assert named["top"].tolist() == [5, 3, 4]
    named = grouped["i"].agg(total="sum", rows="size")
    assert (named["total"].tolist(), named["rows"].tolist()) == ([7, 4, 4], [2, 2, 1])
    assert grouped["i"].quantile(0.5)["i"].tolist() == [3.5, 2.0, 4.0]


@pytest.mark.parametrize("sort", [True, False])
def test_groupby_dropna(sort):
    data = {"key": np.array([2.0, np.nan, 1.0, 2.0, np.nan]), "other": [1, 1, 1, 2, 2], "i": np.arange(5)}
    dropped = npg.groupby(data, "key", sort=sort)["i"].sum()
    assert dropped["key"].tolist() == ([1.0, 2.0] if sort else [2.0, 1.0])
    assert dropped["i"].tolist() == ([2, 3] if sort else [3, 2])
    kept = npg.groupby(data, "key", sort=sort, dropna=False)["i"].sum()
    assert kept["i"].tolist() == ([2, 3, 5] if sort else [3, 5, 2])
    both = npg.groupby(data, ["other", "key"], sort=sort)["i"].sum()
    assert both["i"].tolist() == ([2, 0, 3] if sort else [0, 2, 3])
    assert npg.groupby(data, ["other", "key"], sort=sort, dropna=False).ngroups == 5


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize(
    "make_missing",
    [lambda: None, lambda: np.nan, lambda: pytest.importorskip("pandas").NA],
    ids=["None", "nan", "pandas NA"],
)
def test_groupby_object_keys_with_missing(make_missing, sort):
    missing = make_missing()
    data = {"key": np.array(["b", missing, "a", "b"], dtype=object), "i": np.arange(4)}
    dropped = npg.groupby(data, "key", sort=sort)["i"].sum()["key"].tolist()
    assert dropped == (["a", "b"] if sort else ["b", "a"])
    kept = npg.groupby(data, "key", sort=sort, dropna=False)["i"].sum()["key"].tolist()
    assert kept == (["a", "b", missing] if sort else ["b", missing, "a"])


# keys are values of ``to_labels``: labeled as it labels them ...
_KEYS_LABELED = [
    pytest.param([1.5, float("nan"), 0.5, 1.5], id="floats and nan"),
    pytest.param(["b", float("nan"), "a", "b"], id="strings and nan"),
    pytest.param(np.array(["2021", "NaT", "2020", "2021"], dtype="M8[D]"), id="dates"),
    pytest.param(np.array([3, -1, 3, 10**9], dtype=">i8"), id="big-endian integers"),
    pytest.param(np.array(["b", None, "a", float("nan")], dtype=object), id="objects"),
    pytest.param(np.array(["b", None, "a", "b"], dtype=np.dtypes.StringDType(na_object=None)), id="variable strings"),
]
# ... or refused as it refuses them
_KEYS_REFUSED = [
    pytest.param([1, "1", 2, 3], id="mixed kinds"),
    pytest.param([2**53 + 1, float("nan"), 1, 2], id="large integer and nan"),
    pytest.param(np.array([1, "1", 2, 3], dtype=object), id="objects without an order"),
    pytest.param(np.ma.array([1, 2, 3, 4]), id="masked array"),
    pytest.param(np.ones((4, 2)), id="two dimensions"),
    pytest.param([[1], [1, 2], [1], [2]], id="lists of different lengths"),
    pytest.param([(1, 2), (2, 1), (1, 2), (3, 3)], id="tuples"),
    pytest.param({1: 2}, id="dict"),
]
# the keys as a column of the data and as the keys themselves
as_column_and_as_keys = pytest.mark.parametrize(
    "group",
    [
        lambda keys, **kwargs: npg.groupby({"k": keys}, "k", **kwargs),
        lambda keys, **kwargs: npg.groupby({"x": range(4)}, [keys], **kwargs),
    ],
    ids=["column", "keys"],
)


@as_column_and_as_keys
@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("keys", _KEYS_LABELED)
def test_groupby_labels_keys_as_to_labels(group, keys, sort):
    actual = group(keys, sort=sort).grouping
    labels, uniques = npg.to_labels(keys, sort=sort, return_uniques=True)
    # a dropped row is in the group behind the others
    np.testing.assert_array_equal(actual.group_idx, np.where(labels < 0, len(uniques), labels))
    np.testing.assert_array_equal(actual.keys[0], uniques)


@as_column_and_as_keys
@pytest.mark.parametrize("keys", _KEYS_REFUSED)
def test_groupby_refuses_keys_as_to_labels(group, keys):
    with pytest.raises((TypeError, ValueError, NotImplementedError)) as desired:
        npg.to_labels(keys, sort=True)
    with pytest.raises(desired.type, match=re.escape(str(desired.value))):
        group(keys).size()


def test_label_keys_restores_codes():
    key = KeyColumn("k", np.array([1, -1, 0, 1]), restore=lambda codes: np.array(["x", "y"])[codes], missing=-1)
    grouping = label_keys(read_package_functions(), [key])
    assert grouping.group_idx.tolist() == [1, 2, 0, 1]
    assert grouping.keys[0].tolist() == ["x", "y"]
    assert (grouping.n_groups, grouping.size) == (2, 3)


def test_groupby_takes_integer_keys_as_labels():
    """Keys that are labels already are not labeled: the group_idx is the key column itself."""
    data = {"key": np.array([3, 0, 3, 5, 0]), "i": np.arange(5)}
    grouped = npg.groupby(data, "key")
    assert grouped.grouping.group_idx is data["key"]
    actual = grouped["i"].sum()
    # the labels no row has are no groups
    assert actual["key"].tolist() == [0, 3, 5]
    assert actual["i"].tolist() == [5, 2, 3]
    assert grouped.size()["size"].tolist() == [2, 2, 1]
    unsorted = npg.groupby(data, "key", sort=False)
    assert unsorted.grouping.group_idx is data["key"]
    assert unsorted["i"].sum()["key"].tolist() == [3, 0, 5]


def test_groupby_takes_several_integer_keys_without_labeling():
    data = {"a": np.array([1, 0, 1, 1]), "b": np.array([True, False, True, False]), "i": np.arange(4)}
    actual = npg.groupby(data, ["a", "b"])["i"].sum()
    assert actual["a"].tolist() == [0, 1, 1]
    assert actual["b"].tolist() == [False, False, True]
    assert actual["i"].tolist() == [1, 3, 2]
    assert npg.groupby(data, ["a", "b"]).grouping.size == 4


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param([-1, 0, 1], id="negative"),
        pytest.param([0, 10**9, 0], id="far"),
        pytest.param([0.0, 1.0, 0.0], id="floats"),
        # 1000 rows and the largest label 1999: a span of twice the rows is too wide to be taken as labels
        pytest.param([0] * 999 + [1999], id="span of twice the rows"),
    ],
)
def test_groupby_labels_keys_that_are_no_labels(keys):
    data = {"key": np.array(keys), "i": np.arange(len(keys))}
    grouped = npg.groupby(data, "key")
    assert grouped.grouping.group_idx is not data["key"]
    assert grouped["i"].sum()["key"].tolist() == sorted(set(keys))


@pytest.mark.parametrize("sort", [True, False])
def test_groupby_labels_negative_keys_among_several(sort):
    data = {"a": np.array([1, -1, 1, -1]), "b": np.array([0, 3, 0, 2]), "i": np.arange(4)}
    actual = npg.groupby(data, ["a", "b"], sort=sort)["i"].sum()
    assert sorted(zip(actual["a"].tolist(), actual["b"].tolist(), actual["i"].tolist())) == [
        (-1, 2, 3),
        (-1, 3, 1),
        (1, 0, 2),
    ]


def test_groupby_label_option():
    data = {"key": np.array([3, 0, 3]), "i": np.arange(3)}
    labeled = npg.groupby(data, "key", label=True)
    assert labeled.grouping.group_idx.tolist() == [1, 0, 1]
    assert labeled["i"].sum()["i"].tolist() == [1, 2]
    # never labeled: every label up to the largest is a group, as aggregate answers
    trusted = npg.groupby(data, "key", label=False)["i"].sum()
    assert trusted["key"].tolist() == [0, 1, 2, 3]
    assert trusted["i"].tolist() == [1, 0, 0, 2]
    # of several keys every combination of their labels up to the largest of each
    grid = npg.groupby({"a": np.array([1, 0]), "b": np.array([2, 2]), "i": np.array([5, 7])}, ["a", "b"], label=False)
    actual = grid["i"].sum()
    assert actual["a"].tolist() == [0, 0, 0, 1, 1, 1]
    assert actual["b"].tolist() == [0, 1, 2, 0, 1, 2]
    assert actual["i"].tolist() == [0, 0, 7, 0, 0, 5]


def test_groupby_labels_once():
    grouped = npg.groupby(DATA, "key")
    grouping = grouped.grouping
    assert grouped["i"].grouping is grouping
    assert grouped[["i", "x"]].grouping is grouping
    grouped.sum()
    assert grouped.grouping is grouping


def test_groupby_refuses_bad_input():
    with pytest.raises(TypeError, match=re.escape(GROUPBY_TYPE_UNKNOWN.format(type_name="list"))):
        npg.groupby([1, 2], "key")
    with pytest.raises(KeyError):
        npg.groupby(DATA, "key")["nope"]
    with pytest.raises(ValueError, match=re.escape(GROUPBY_FUNCTION_UNKNOWN.partition("{known}")[0].format(func="cumsum"))):
        npg.groupby(DATA, "key")["i"].agg("cumsum")
    # a keyword goes to the functions that take it, and is named by the function the caller wrote, not
    # by the nan form a skipping groupby computes
    with pytest.raises(TypeError, match=re.escape(FUNCTION_TAKES_NO_ARGUMENT.format(func="sum", argument="ddof"))):
        npg.groupby(DATA, "key")["x"].sum(ddof=0)
    with pytest.raises(TypeError, match=re.escape(FUNCTION_TAKES_NO_ARGUMENT.format(func="sum", argument="ddof"))):
        npg.groupby(DATA, "key").agg({"x": "sum", "i": "sum"}, ddof=0)
    with pytest.raises(TypeError, match=re.escape(FUNCTIONS_TAKE_NO_ARGUMENT.format(funcs="std and sum", argument="ddfo"))):
        npg.groupby(DATA, "key").agg({"x": "std", "i": "sum"}, ddfo=0)
    # more combinations of the keys than an int64 counts, 64 keys of two labels: label=False asks for all of them
    keys = {f"k{column}": np.array([0, 1]) for column in range(64)}
    with pytest.raises(npg.OutOfRangeError, match=re.escape(COMBINED_LABELS_TOO_MANY)):
        npg.groupby(keys, list(keys), label=False).size()


# None and the nan are the missing values of ``to_labels``, and one group: its key is the first of them
_MISSING_IS_ONE_GROUP = [
    pytest.param(
        {"k": np.array(["b", None, "a", np.nan], dtype=object), "x": [1, 2, 4, 8]},
        {"dropna": False},
        "sum",
        {"k": ["a", "b", None], "x": [4, 1, 10]},
        id="missing objects, sorted",
    ),
    pytest.param(
        {"k": np.array(["b", None, "a", np.nan], dtype=object), "x": [1, 2, 4, 8]},
        {"dropna": False, "sort": False},
        "sum",
        {"k": ["b", None, "a"], "x": [1, 10, 4]},
        id="missing objects, unsorted",
    ),
]
# ``label=False``: every label up to the largest is a group, however far it is beyond the rows
_KEYS_ARE_LABELS = [
    pytest.param(
        {"k": [0, 1024, 0]},
        {"label": False},
        "size",
        {"k": list(range(1025)), "size": [2, *[0] * 1023, 1]},
        id="label far beyond the rows",
    ),
    pytest.param({"k": np.zeros(0, dtype=int)}, {"label": False}, "size", {"k": [], "size": []}, id="no rows"),
]


class _DataArray:
    """A column of a library other than pandas: it has an index to reset, and none to compare."""

    def __len__(self):
        return 3

    def __array__(self, dtype=None, copy=None):
        return np.array([1, 2, 4])

    def reset_index(self):
        return self


# the rows are counted without a look into a column nobody asked for (lists of different lengths make no array), and a
# scalar stands for every row
_OTHER_COLUMNS = [
    pytest.param(
        {"k": [0, 1, 1], "tags": [["a"], ["b", "c"], []], "unit": "cm"}, {}, "size", {"k": [0, 1], "size": [1, 2]}, id="lists"
    ),
    pytest.param({"k": [0, 1, 1], "x": 5}, {}, "sum", {"k": [0, 1], "x": [5, 10]}, id="sum of a scalar"),
    pytest.param({"k": [0, 1, 1], "x": 2.5}, {}, "mean", {"k": [0, 1], "x": [2.5, 2.5]}, id="mean of a scalar"),
    pytest.param({"k": [0, 1, 1], "x": 2.5}, {}, "count", {"k": [0, 1], "x": [1, 2]}, id="count of a scalar"),
    pytest.param({"k": [0, 1, 1], "x": None}, {}, "count", {"k": [0, 1], "x": [0, 0]}, id="count of None"),
    pytest.param({"k": [0, 1, 1], "x": _DataArray()}, {}, "sum", {"k": [0, 1], "x": [1, 6]}, id="column of another library"),
]
# without a selection min and max cover dates, durations, strings and flags, and leave out what they are not defined for
_EXTREMES_OF_EVERY_COLUMN = [
    pytest.param(
        {
            "k": [0, 0, 1],
            "day": np.array(["2024-01-02", "2024-01-01", "NaT"], dtype="M8[D]"),
            "wait": np.array([2, 1, 3], dtype="m8[s]"),
            "word": ["b", "a", None],
            "flag": [True, False, True],
            "mixed": np.array([1, "a", None], dtype=object),
            "raw": np.array([b"a", b"b", b"c"]),
        },
        {},
        "min",
        {
            "k": [0, 1],
            "day": [datetime.date(2024, 1, 1), None],
            "wait": [datetime.timedelta(seconds=1), datetime.timedelta(seconds=3)],
            "word": ["a", None],
            "flag": [False, True],
        },
        id="min of every column",
    ),
]
# a list is read as a list of keys is
_MISSING_STRINGS = [
    pytest.param(
        {"k": [0, 0, 1], "x": ["b", float("nan"), "c"]}, {}, "count", {"k": [0, 1], "x": [1, 1]}, id="nan in a list of strings"
    ),
]


@pytest.mark.parametrize(
    ("data", "options", "func", "desired"),
    [*_MISSING_IS_ONE_GROUP, *_KEYS_ARE_LABELS, *_OTHER_COLUMNS, *_EXTREMES_OF_EVERY_COLUMN, *_MISSING_STRINGS],
)
def test_groupby_by_hand(data, options, func, desired):
    actual = getattr(npg.groupby(data, "k", **options), func)()
    assert {name: values.tolist() for name, values in actual.items()} == desired


TWO_ROWS = {"x": [5, 10], "k": [0, 1]}
# no accessor answers what another one refuses
_ACCESSORS = {
    "size": lambda grouped: grouped.size(),
    "ngroups": lambda grouped: grouped.ngroups,
    "grouping": lambda grouped: grouped.grouping,
    "selection": lambda grouped: grouped["x"],
    "sum": lambda grouped: grouped.sum(),
    "agg size": lambda grouped: grouped.agg("size"),
    "agg named": lambda grouped: grouped.agg(total=("x", "sum")),
}
_KEYS_REFUSED_BY_EVERY_ACCESSOR = [
    pytest.param(TWO_ROWS, by, options, accessor, ValueError, message, id=f"{name}-{accessor_name}")
    for name, by, options, message in [
        ("length", np.array([0, 0, 1]), {}, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2)),
        ("negative label", np.array([0, -1]), {"label": False}, LABEL_KEYS_NOT_LABELS),
        ("key twice", ["k", "k"], {}, GROUPBY_RESULT_NAME_TAKEN.format(name="k")),
    ]
    for accessor_name, accessor in _ACCESSORS.items()
]
# every column and every key has one value per row, whether the groupby asks for the column or not
_OTHER_LENGTHS = [
    pytest.param(data, by, {}, _ACCESSORS["size"], ValueError, LABEL_KEYS_LENGTHS.format(length=length, n_rows=n_rows), id=name)
    for name, data, by, length, n_rows in [
        ("second key", TWO_ROWS, ["k", [0, 0, 1]], 3, 2),
        ("column", {"k": [0, 0, 1], "x": np.ones(2)}, "k", 2, 3),
        ("column of lists", {"k": [0], "x": [["a"], ["b", "c"]]}, "k", 2, 1),
    ]
]
# what is neither a name of the data nor the keys themselves, one per row: the rule the three frames share
_KEYS_NOT_TAKEN = [
    *(
        pytest.param(TWO_ROWS, by, {}, _ACCESSORS["size"], KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(key)), id=name)
        for name, by, key in [
            ("name not found", "y", "y"),
            ("tuple, a name", ("u", "v"), ("u", "v")),
            ("list of values, several keys", [0, 1], 0),
            ("callable", len, len),
        ]
    ),
    pytest.param({**TWO_ROWS, "k": 0}, "k", {}, _ACCESSORS["size"], ValueError, VALUES_NOT_1D, id="column of a scalar"),
    # the rules of ``group_idx`` with label=False
    pytest.param({"k": [True, False]}, "k", {"label": False}, _ACCESSORS["size"], ValueError, LABEL_KEYS_NOT_LABELS, id="flags"),
    pytest.param({"k": ["a", "b"]}, "k", {"label": False}, _ACCESSORS["size"], ValueError, LABEL_KEYS_NOT_LABELS, id="strings"),
]
# the keys are columns of the result: a name taken is refused before a column is computed
_NAMES_TAKEN = [
    pytest.param(data, by, {}, aggregate, ValueError, GROUPBY_RESULT_NAME_TAKEN.format(name=taken), id=name)
    for name, data, by, aggregate, taken in [
        ("key named size", {"size": [7, 3]}, "size", _ACCESSORS["size"], "size"),
        ("unnamed key", {"key_1": [7, 3]}, ["key_1", np.ones(2)], _ACCESSORS["size"], "key_1"),
        ("named as the key", TWO_ROWS, "k", lambda grouped: grouped.agg(k=("x", "sum")), "k"),
        ("key by column", TWO_ROWS, "k", lambda grouped: grouped.agg({"k": "count"}), "k"),
        ("key selected", TWO_ROWS, "k", lambda grouped: grouped["k"].sum(), "k"),
        ("no sum of sets", {**TWO_ROWS, "x": {5}}, "k", lambda grouped: grouped.agg(k=("x", "sum")), "k"),
        ("selected twice", TWO_ROWS, "k", lambda grouped: grouped[["x", "x"]].sum(), "x"),
    ]
]
# the arguments of ``agg`` and the selection are checked before anything is computed
_ARGUMENTS_REFUSED = [
    pytest.param(TWO_ROWS, "k", options, aggregate, error, message, id=name)
    for name, options, aggregate, error, message in [
        ("unknown column", {}, lambda grouped: grouped.agg({"y": "sum"}), KeyError, GROUPBY_COLUMN_NOT_FOUND.format(name="y")),
        (
            "unselected",
            {},
            lambda grouped: grouped[["x"]].agg(n=("k", "sum")),
            KeyError,
            GROUPBY_COLUMN_NOT_FOUND.format(name="k"),
        ),
        (
            "unknown column of a result",
            {},
            lambda grouped: grouped.agg(top=("x", "max"), total=("nope", "sum")),
            KeyError,
            GROUPBY_COLUMN_NOT_FOUND.format(name="nope"),
        ),
        ("second selection", {}, lambda grouped: grouped["x"]["x"], KeyError, GROUPBY_SELECTED_TWICE),
        ("list of functions", {}, lambda grouped: grouped.agg({"x": ["sum", "max"]}), TypeError, AGG_FUNCTION_NOT_NAMED),
        ("callable", {}, lambda grouped: grouped["x"].agg(total=sum), TypeError, AGG_FUNCTION_NOT_NAMED),
        (
            "function without its column",
            {},
            lambda grouped: grouped.agg(total="sum"),
            TypeError,
            AGG_RESULT_NOT_READ.format(name="total", asked="sum"),
        ),
        (
            "result named skipna",
            {},
            lambda grouped: grouped.agg(skipna=("x", "sum")),
            TypeError,
            GROUPBY_OPTION_NOT_BOOL.format(option="skipna", value=("x", "sum")),
        ),
        *(
            (option, {option: value}, _ACCESSORS["size"], TypeError, GROUPBY_OPTION_NOT_BOOL.format(option=option, value=value))
            for option, value in [("sort", "no"), ("dropna", None), ("skipna", 1), ("label", 0)]
        ),
        (
            "two quantiles",
            {},
            lambda grouped: grouped.quantile([0.25, 0.75]),
            TypeError,
            QUANTILE_NOT_A_NUMBER.format(func="quantile", q=[0.25, 0.75]),
        ),
        ("iteration", {}, list, TypeError, GROUPBY_NOT_ITERATED),
        ("search", {}, lambda grouped: "x" in grouped, TypeError, GROUPBY_NOT_ITERATED),
    ]
]
# a column of values that is no array of one dimension of one kind; the refusal names it
_VALUES_REFUSED = [
    pytest.param({**TWO_ROWS, "y": values}, "k", {}, aggregate, error, f"the column 'y' is not aggregated: {message}", id=name)
    for name, values, aggregate, error, message in [
        ("mixed list", [1, "a"], lambda grouped: grouped["y"].first(), TypeError, VALUES_CONVERTED),
        ("masked numbers", np.ma.array([1, 2], mask=[True, False]), _ACCESSORS["sum"], NotImplementedError, VALUES_MASKED),
        # as the groupby itself answers strings with a missing one
        *(
            (
                f"masked strings, {name}",
                np.ma.array(["a", "b"], mask=[True, False]),
                aggregate,
                NotImplementedError,
                VALUES_MASKED,
            )
            for name, aggregate in [
                ("selected", lambda grouped: grouped["y"].first()),
                ("min of every column", lambda grouped: grouped.min()),
                ("sum of every column", lambda grouped: grouped.sum()),
            ]
        ),
        ("masked scalar", np.ma.masked, lambda grouped: grouped["y"].count(), NotImplementedError, VALUES_MASKED),
        ("two dimensions", np.ones((2, 2)), _ACCESSORS["sum"], ValueError, VALUES_NOT_1D),
        ("lists", [[1], [2, 3]], _ACCESSORS["sum"], ValueError, VALUES_NOT_1D),
        (
            "objects",
            np.array([1, 2], dtype=object),
            lambda grouped: grouped.count(),
            TypeError,
            OBJECT_COLUMN_NOT_STRINGS.format(type_name="int"),
        ),
    ]
]


@pytest.mark.parametrize(
    ("data", "by", "options", "aggregate", "error", "message"),
    [
        *_KEYS_REFUSED_BY_EVERY_ACCESSOR,
        *_OTHER_LENGTHS,
        *_KEYS_NOT_TAKEN,
        *_NAMES_TAKEN,
        *_ARGUMENTS_REFUSED,
        *_VALUES_REFUSED,
    ],
)
def test_groupby_refuses(data, by, options, aggregate, error, message):
    with pytest.raises(error, match=re.escape(message)):
        aggregate(npg.groupby(data, by, **options))


def test_groupby_refuses_na_of_pandas_in_mapping():
    """The NA of pandas is no missing string of a mapping, and refused by its type."""
    pd = pytest.importorskip("pandas")
    data = {"key": [0, 0, 1], "word": np.array(["pear", pd.NA, "fig"], dtype=object)}
    with pytest.raises(TypeError, match=re.escape(OBJECT_COLUMN_NOT_STRINGS.format(type_name="NAType"))):
        npg.groupby(data, "key")["word"].first()


def test_groupby_shares_nothing_with_the_caller():
    """A result written into is not the next one, and a dict that makes its missing items gets none."""
    data = defaultdict(list, {"k": np.array([2.5, 1.5]), "x": np.array([1, 2])})
    grouped = npg.groupby(data, "k")
    grouped.sum()["k"][0] = 99
    assert grouped.size()["k"].tolist() == [1.5, 2.5]
    with pytest.raises(KeyError):
        grouped.agg({"y": "sum"})
    assert list(data) == ["k", "x"]


def test_aliases():
    assert npg.agg is npg.aggregate
    assert npg.count is npg.len
    assert npg.size is npg.len


def test_package_does_not_import_pandas():
    code = textwrap.dedent("""\
        import sys, numpy_groupies as npg
        npg.groupby({'k': [1, 1, 2], 'x': [1., 2., 3.]}, 'k').sum()
        assert 'pandas' not in sys.modules
        """)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_groupby_size_column_of_caller_is_no_row_count():
    """A column the caller called ``size`` is a column like another."""
    data = {"k": np.array([1, 1, 2]), "size": np.array([10, 20, 30])}
    assert npg.groupby(data, "k").sum()["size"].tolist() == [30, 30]
    assert npg.groupby(data, "k").size()["size"].tolist() == [2, 1]
