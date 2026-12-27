"""The groupby over named columns, without a dataframe library: a mapping of arrays."""

import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.grouping import KeyColumn, label_keys, read_package_functions
from numpy_groupies.validation import (
    COMBINED_LABELS_TOO_MANY,
    FUNCTION_TAKES_NO_ARGUMENT,
    FUNCTIONS_TAKE_NO_ARGUMENT,
    GROUPBY_FUNCTION_UNKNOWN,
    GROUPBY_KEY_DTYPE_NOT_TAKEN,
    GROUPBY_KEY_ITEMS_CONVERTED,
    GROUPBY_KEY_MASKED,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_RESULT_NAME_TAKEN,
    GROUPBY_TYPE_UNKNOWN,
    LABEL_KEYS_LENGTHS,
    LABEL_KEYS_NOT_LABELS,
    LABEL_KEYS_NOT_ORDERED,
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


_NAN = float("nan")


@pytest.mark.parametrize(
    ("keys", "options", "desired"),
    [
        # numpy reads the nan among strings as the string "nan"
        pytest.param(["b", _NAN, "a", _NAN], {}, {"a": 4, "b": 1}, id="strings and nan"),
        pytest.param(("b", None, "a", "b"), {}, {"a": 4, "b": 9}, id="tuple of strings and None"),
        pytest.param([1, 2.5, _NAN, 1], {}, {1: 9, 2.5: 2}, id="numbers and nan"),
        # what a list may not hold together, as objects: each a key of its own
        pytest.param(np.array([1, "1", 1, 2], dtype=object), {"sort": False}, {1: 5, "1": 2, 2: 8}, id="mixed objects"),
        pytest.param(
            np.array([2**63, 2**63 + 1, -1, -1], dtype=object), {}, {-1: 12, 2**63: 1, 2**63 + 1: 2}, id="large objects"
        ),
    ],
)
def test_groupby_reads_items_of_key(keys, options, desired):
    actual = npg.groupby({"k": keys, "x": [1, 2, 4, 8]}, "k", **options).sum()
    assert dict(zip(actual["k"].tolist(), actual["x"].tolist())) == desired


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


@pytest.mark.parametrize(
    ("keys", "n_groups"),
    [
        pytest.param([0, 1024, 0], 1025, id="far beyond the rows"),
        pytest.param([False, False, False], 1, id="no True"),
        pytest.param(np.zeros(0, dtype=int), 0, id="no rows"),
    ],
)
def test_groupby_every_label_is_a_group(keys, n_groups):
    grouped = npg.groupby({"key": keys}, "key", label=False)
    assert (grouped.ngroups, len(grouped.size()["size"])) == (n_groups, n_groups)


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


def test_groupby_mapping_leaves_other_columns_alone():
    """The rows are counted without a look into a column nobody asked for: lists of different lengths make no array."""
    data = {"k": [0, 1, 1], "x": [1, 2, 3], "tags": [["a"], ["b", "c"], []], "unit": "cm"}
    actual = npg.groupby(data, "k")["x"].sum()
    assert {name: values.tolist() for name, values in actual.items()} == {"k": [0, 1], "x": [1, 5]}


@pytest.mark.parametrize("func", ["sum", "mean", "count", "first"])
@pytest.mark.parametrize("scalar", [pytest.param(5, id="int"), pytest.param(2.5, id="float")])
def test_groupby_scalar_column_stands_for_every_row(func, scalar):
    data = {"k": [0, 1, 1], "x": scalar}
    actual = npg.groupby(data, "k").agg(func)
    assert actual["x"].tolist() == npg.groupby({**data, "x": [scalar] * 3}, "k").agg(func)["x"].tolist()


# every column and every key has one value per row, whether the groupby asks for the column or not
_OTHER_LENGTHS = [
    pytest.param({"x": [5, 10]}, np.zeros(3), ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="key"),
    pytest.param({"x": [5, 10]}, [[0, 1], [0, 0, 1]], ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="second key"),
    pytest.param({"k": [0, 0, 1], "x": np.ones(2)}, "k", ValueError, LABEL_KEYS_LENGTHS.format(length=2, n_rows=3), id="column"),
    pytest.param(
        {"k": [0], "x": [["a"], ["b", "c"]]}, "k", ValueError, LABEL_KEYS_LENGTHS.format(length=2, n_rows=1), id="lists"
    ),
]
# what is neither a name of the data nor the keys themselves, one per row: the rule the three frames share
_KEYS_NOT_TAKEN = [
    pytest.param({"x": [5, 10]}, "y", KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr("y")), id="name not found"),
    pytest.param({"x": [5, 10]}, ("u", "v"), KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(("u", "v"))), id="tuple, a name"),
    pytest.param(
        {"x": [5, 10]}, ([1], [2]), KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(([1], [2]))), id="tuple no name can be"
    ),
    pytest.param({"x": [5, 10]}, [0, 1], KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(0)), id="list of values, several keys"),
    pytest.param(
        {"x": [5, 10]}, [[[1], [1, 2]]], KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr([[1], [1, 2]])), id="uneven lists"
    ),
    pytest.param({"x": [5, 10]}, np.eye(1), KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(np.eye(1))), id="2-D array"),
    pytest.param(
        {"x": [5, 10], "k": 0}, "k", KeyError, GROUPBY_KEY_NOT_TAKEN.format(key="the column 'k'"), id="column of a scalar"
    ),
    # the column is named, not its values shown
    pytest.param(
        {"k": [(1, 2), (2, 1)]}, "k", KeyError, GROUPBY_KEY_NOT_TAKEN.format(key="the column 'k'"), id="column of tuples"
    ),
]
# what numpy reads as other keys than it holds
_KEYS_CONVERTED = [
    pytest.param(
        {"k": [1, "1"]}, "k", TypeError, GROUPBY_KEY_ITEMS_CONVERTED.format(key="the column 'k'"), id="number and string"
    ),
    pytest.param(
        {"x": [1, 2]}, [[2**63 + 1, -1]], TypeError, GROUPBY_KEY_ITEMS_CONVERTED.format(key="a key"), id="ints made floats"
    ),
    pytest.param(
        {"x": [1, 2]}, np.ma.array([1, 2]), NotImplementedError, GROUPBY_KEY_MASKED.format(key="a key"), id="masked array"
    ),
]
_KEYS_WITHOUT_ORDER = [
    pytest.param(
        {"k": np.array([1, "a"], dtype=object)}, "k", TypeError, LABEL_KEYS_NOT_ORDERED.partition("{")[0], id="mixed objects"
    ),
]
# the keys are columns of the result
_NAMES_TAKEN = [
    pytest.param({"size": [7, 3]}, "size", ValueError, GROUPBY_RESULT_NAME_TAKEN.format(name="size"), id="key named size"),
    pytest.param(
        {"key_1": [7, 3]}, ["key_1", np.ones(2)], ValueError, GROUPBY_RESULT_NAME_TAKEN.format(name="key_1"), id="unnamed key"
    ),
]


@pytest.mark.parametrize(
    ("data", "by", "error", "message"), [*_OTHER_LENGTHS, *_KEYS_NOT_TAKEN, *_KEYS_CONVERTED, *_KEYS_WITHOUT_ORDER, *_NAMES_TAKEN]
)
def test_groupby_refuses_key_or_column(data, by, error, message):
    with pytest.raises(error, match=re.escape(message)):
        npg.groupby(data, by).size()


@pytest.mark.parametrize(
    "accessor",
    [
        pytest.param(lambda grouped: grouped.size(), id="size"),
        pytest.param(lambda grouped: grouped.ngroups, id="ngroups"),
        pytest.param(lambda grouped: grouped.grouping, id="grouping"),
        pytest.param(lambda grouped: grouped["x"], id="selection"),
        pytest.param(lambda grouped: grouped.sum(), id="sum"),
        pytest.param(lambda grouped: grouped.agg("size"), id="agg size"),
        pytest.param(lambda grouped: grouped.agg(total=("x", "sum")), id="agg named"),
    ],
)
@pytest.mark.parametrize(
    ("by", "options", "message"),
    [
        pytest.param(np.array([0, 0, 1]), {}, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="length"),
        pytest.param(np.array([0, -1]), {"label": False}, LABEL_KEYS_NOT_LABELS, id="negative label"),
        pytest.param(["k", "k"], {}, GROUPBY_RESULT_NAME_TAKEN.format(name="k"), id="key twice"),
    ],
)
def test_groupby_checks_keys_for_every_accessor(accessor, by, options, message):
    """No accessor answers what another one refuses."""
    grouped = npg.groupby({"x": [5, 10], "k": [0, 1]}, by, **options)
    with pytest.raises(ValueError, match=re.escape(message)):
        accessor(grouped)


@pytest.mark.parametrize(
    "aggregate",
    [
        pytest.param(lambda grouped: grouped.agg(k=("x", "sum")), id="agg named"),
        pytest.param(lambda grouped: grouped.agg({"k": "count"}), id="agg by column"),
        pytest.param(lambda grouped: grouped["k"].sum(), id="key selected"),
    ],
)
def test_groupby_refuses_result_named_as_key(aggregate):
    with pytest.raises(ValueError, match=re.escape(GROUPBY_RESULT_NAME_TAKEN.format(name="k"))):
        aggregate(npg.groupby({"k": [0, 1], "x": [5, 10]}, "k"))


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_groupby_refuses_extension_dtype_in_mapping(library):
    """A column of numbers with a missing one is made of floats by the conversion of its library."""
    keys = pytest.importorskip(library).Series([1, None], dtype="Int64" if library == "pandas" else None)
    with pytest.raises(
        NotImplementedError, match=re.escape(GROUPBY_KEY_DTYPE_NOT_TAKEN.format(key="the column 'k'", dtype="Int64"))
    ):
        npg.groupby({"k": keys}, "k").size()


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
