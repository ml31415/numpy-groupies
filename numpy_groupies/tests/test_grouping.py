"""The groupby over named columns, without a dataframe library: a mapping of arrays."""

import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.grouping import KeyColumn, label_keys, read_package_functions
from numpy_groupies.tests.helpers import GROUPBY_ACCESSORS
from numpy_groupies.validation import (
    COMBINED_LABELS_TOO_MANY,
    FUNCTION_TAKES_NO_ARGUMENT,
    FUNCTIONS_TAKE_NO_ARGUMENT,
    GROUPBY_FUNCTION_UNKNOWN,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_TYPE_UNKNOWN,
    LABEL_KEYS_LENGTHS,
    LABEL_KEYS_NOT_LABELS,
    NEGATIVE_INDICES,
    OBJECT_COLUMN_NOT_STRINGS,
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


def test_label_keys_restores_codes():
    key = KeyColumn("k", np.array([1, -1, 0, 1]), restore=lambda codes: np.array(["x", "y"])[codes], is_missing=lambda c: c < 0)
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
    ("keys", "refusal"),
    [
        pytest.param([-1, 0, 1], NEGATIVE_INDICES, id="negative"),
        pytest.param([0, 10**9, 0], LABEL_KEYS_NOT_LABELS, id="far"),
        pytest.param([0.0, 1.0, 0.0], LABEL_KEYS_NOT_LABELS, id="floats"),
        # 1000 rows and the largest label 1999: a span of twice the rows is too wide to be taken as labels
        pytest.param([0] * 999 + [1999], LABEL_KEYS_NOT_LABELS, id="span of twice the rows"),
    ],
)
def test_groupby_labels_keys_that_are_no_labels(keys, refusal):
    data = {"key": np.array(keys), "i": np.arange(len(keys))}
    grouped = npg.groupby(data, "key")
    assert grouped.grouping.group_idx is not data["key"]
    assert grouped["i"].sum()["key"].tolist() == sorted(set(keys))
    with pytest.raises(ValueError, match=re.escape(refusal)):
        npg.groupby(data, "key", label=False).sum()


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
    # more combinations of the keys than an int64 counts, 64 keys of two labels: refused by combine_labels, with
    # label=False as well
    keys = {f"k{column}": np.array([0, 1]) for column in range(64)}
    with pytest.raises(npg.OutOfRangeError, match=re.escape(COMBINED_LABELS_TOO_MANY)):
        npg.groupby(keys, list(keys)).size()
    with pytest.raises(npg.OutOfRangeError, match=re.escape(COMBINED_LABELS_TOO_MANY)):
        npg.groupby(keys, list(keys), label=False).size()


# keys that have not one value per row of the mapping, refused when they are labeled
_KEYS_OF_ANOTHER_LENGTH = [
    pytest.param(
        {"x": np.array([5, 10])},
        np.array(["web", "web", "store", "store"]),
        ValueError,
        LABEL_KEYS_LENGTHS.format(length=4, n_rows=2),
        id="4 keys for 2 rows",
    ),
    pytest.param(
        {"x": [5, 10], "k": [0, 1]},
        ["k", np.array([0, 0, 1])],
        ValueError,
        LABEL_KEYS_LENGTHS.format(length=3, n_rows=2),
        id="a name and 3 keys for 2 rows",
    ),
]
# the columns of one dimension of a mapping have one length, as the ones of a frame: a column of another length
# than the first is refused when the keys are labeled, whether the groupby asks for it or not
_COLUMNS_OF_ANOTHER_LENGTH = [
    pytest.param(
        {"x": [5, 10], "k": [0, 0, 1]}, "k", ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="a key column of 3"
    ),
    pytest.param(
        {"k": [0, 0, 1], "x": [5, 10]}, "k", ValueError, LABEL_KEYS_LENGTHS.format(length=2, n_rows=3), id="a column of 2"
    ),
    pytest.param(
        {"k": [0, 0, 1], "y": [1, 2, 3], "x": [5, 10]},
        "k",
        ValueError,
        LABEL_KEYS_LENGTHS.format(length=2, n_rows=3),
        id="a column not asked for",
    ),
]
# what is neither a name of a column nor the keys themselves, told as the frames tell it: a name not found, a tuple
# (a name, as pandas reads it), the values of a list (a list is several keys)
_KEYS_NOT_TAKEN = [
    pytest.param({"x": [5, 10]}, "y", KeyError, GROUPBY_KEY_NOT_TAKEN.format(by="y"), id="name not found"),
    pytest.param({"x": [5, 10]}, ("u", "v"), KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=("u", "v")), id="tuple"),
    pytest.param({"x": [5, 10]}, [0, 1], KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=0), id="list of values"),
]


@pytest.mark.parametrize("accessor", GROUPBY_ACCESSORS)
@pytest.mark.parametrize(
    ("data", "by", "error", "message"), [*_KEYS_OF_ANOTHER_LENGTH, *_COLUMNS_OF_ANOTHER_LENGTH, *_KEYS_NOT_TAKEN]
)
def test_groupby_refuses_key_or_column(data, by, error, message, accessor):
    grouped = npg.groupby(data, by)
    with pytest.raises(error, match=re.escape(message)):
        accessor(grouped)


def test_groupby_refuses_na_of_pandas_in_mapping():
    """The NA of pandas is no missing string of a mapping, and refused by its type."""
    pd = pytest.importorskip("pandas")
    data = {"key": [0, 0, 1], "word": np.array(["pear", pd.NA, "fig"], dtype=object)}
    with pytest.raises(TypeError, match=re.escape(OBJECT_COLUMN_NOT_STRINGS.format(type_name="NAType"))):
        npg.groupby(data, "key")["word"].first()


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
