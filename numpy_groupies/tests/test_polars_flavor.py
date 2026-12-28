"""The groupby of the package on polars objects, held against the ``group_by`` of polars."""

import datetime
import enum
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.tests.helpers import compose_missing_words
from numpy_groupies.validation import (
    GROUPBY_DTYPE_NOT_TAKEN,
    GROUPBY_FLAG_UNDECIDED,
    GROUPBY_INTEGERS_NOT_HELD,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_POLARS_UNIT_NOT_HELD,
    GROUPBY_RESULT_NAME_TAKEN,
    GROUPBY_TYPE_UNKNOWN,
    LABEL_KEYS_LENGTHS,
)

pl = pytest.importorskip("polars")
pl_testing = pytest.importorskip("polars.testing")
import numpy_groupies.polars_flavor

# the function of the groupby and the expression of polars that answers the same
# with the nulls skipped - polars counts a null as a value in some of its own
EXPRESSIONS = {
    "sum": lambda c: c.sum(),
    "prod": lambda c: c.product(),
    "mean": lambda c: c.mean(),
    "median": lambda c: c.median(),
    "std": lambda c: c.std(),
    "var": lambda c: c.var(),
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "first": lambda c: c.drop_nulls().first(),
    "last": lambda c: c.drop_nulls().last(),
    "count": lambda c: c.count(),
    "nunique": lambda c: c.drop_nulls().n_unique(),
}
VALUES = ["x", "i", "nullable"]


def compose_frame(rng, rows=500):
    frame = pl.DataFrame(
        {
            "name": pl.Series(rng.choice(np.array(["a", "b", "c", None], dtype=object), rows).tolist(), dtype=pl.String),
            "num": rng.integers(0, 4, rows) * 2,
            "fkey": rng.choice([0.5, 1.5, 2.5], rows),
            "cat": pl.Series(rng.choice(["x", "y", "z"], rows), dtype=pl.Categorical),
            "day": pl.Series(rng.choice(np.array(["2021-01-01", "2021-01-02", "NaT"], dtype="M8[D]"), rows)),
            "inull": pl.Series([None if value == 3 else int(value) for value in rng.integers(0, 4, rows)]),
            "flag": rng.random(rows) > 0.5,
            "x": pl.Series(np.where(rng.random(rows) < 0.2, None, rng.standard_normal(rows).round(1)).tolist(), dtype=pl.Float64),
            "i": rng.integers(-5, 5, rows),
            "nullable": pl.Series([None if value == 4 else int(value) for value in rng.integers(0, 5, rows)]),
        }
    )
    # a column of strings with nulls
    words = compose_missing_words(rng, frame["num"].to_numpy())
    return frame.with_columns(
        word=pl.Series(words.tolist(), dtype=pl.String),
        # keys numpy has no dtype for
        price=(pl.col("num") / 4).cast(pl.Decimal(10, 2)),
        wide=pl.col("num").cast(pl.Int128) + 2**70,
    )


@pytest.fixture(scope="module")
def frame(rng_mod):
    """The frame of the module, drawn once from the generator of the suite."""
    return compose_frame(rng_mod)


KEYS = ["name", "num", "fkey", "cat", "day", "inull", "flag", "price", "wide", ["name", "num"], ["cat", "inull", "flag"]]


def assert_same_groupby_result(actual, desired):
    """The answer of polars: the keys as they are, the values as floats - a null of polars is a nan here."""
    assert actual.columns == desired.columns
    assert actual.height == desired.height
    for name in actual.columns:
        if name in VALUES or name in ("size", "len"):
            np.testing.assert_allclose(
                actual[name].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                desired[name].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                equal_nan=True,
                # the sums of polars add in another order
                atol=1e-12,
            )
        else:
            assert actual[name].dtype == desired[name].dtype
            assert actual[name].to_list() == desired[name].to_list()


def group_with_polars(data, by, expressions, sort, dropna):
    """The ``group_by`` of polars as the groupby of the package is asked: the order and the null keys."""
    keys = by if isinstance(by, list) else [by]
    kept = data.drop_nulls(keys) if dropna else data
    grouped = kept.group_by(keys, maintain_order=True).agg(expressions)
    return grouped.sort(keys, nulls_last=True) if sort else grouped


@pytest.mark.parametrize("dropna", [True, False])
@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("by", KEYS, ids=str)
@pytest.mark.parametrize("func", EXPRESSIONS)
def test_groupby_matches_polars(frame, func, by, sort, dropna):
    actual = getattr(frame.npg.groupby(by, sort=sort, dropna=dropna)[VALUES], func)()
    desired = group_with_polars(frame, by, [EXPRESSIONS[func](pl.col(name)) for name in VALUES], sort, dropna)
    assert_same_groupby_result(actual, desired)


@pytest.mark.parametrize("by", KEYS, ids=str)
def test_groupby_size_matches_polars(frame, by):
    actual = frame.npg.groupby(by).size()
    assert_same_groupby_result(actual, group_with_polars(frame, by, [pl.len().alias("size")], True, True))


# the reductions of a column of strings with nulls, by ``skipna``, and the expression of polars that
# answers the same; without ``skipna`` a null makes the min and the max of its group a null
STRING_EXPRESSIONS = {
    **{(func, True): EXPRESSIONS[func] for func in ["first", "last", "min", "max", "count", "nunique"]},
    ("first", False): lambda c: c.first(),
    ("last", False): lambda c: c.last(),
    ("min", False): lambda c: pl.when(c.is_not_null().all()).then(c.min()),
    ("max", False): lambda c: pl.when(c.is_not_null().all()).then(c.max()),
    ("nunique", False): lambda c: c.n_unique(),
}


@pytest.mark.parametrize(("func", "skipna"), STRING_EXPRESSIONS, ids=str)
def test_groupby_string_column_matches_polars(frame, func, skipna):
    actual = getattr(frame.npg.groupby("num", skipna=skipna)[["word"]], func)()
    desired = group_with_polars(frame, "num", [STRING_EXPRESSIONS[func, skipna](pl.col("word"))], True, True)
    # (the counts of polars are unsigned)
    pl_testing.assert_frame_equal(actual, desired, check_dtypes=False)


def test_groupby_takes_integer_keys_as_labels(frame):
    """The integer column of polars is the group_idx itself: a view, and nothing labeled."""
    grouped = npg.groupby(frame, "num")
    assert np.shares_memory(grouped.grouping.group_idx, frame["num"].to_numpy())


@pytest.mark.parametrize(
    ("func", "columns"),
    [
        pytest.param("sum", ["num", "fkey", "inull", "flag", "x", "i", "nullable"], id="sum"),
        pytest.param("max", ["num", "name", "fkey", "day", "inull", "flag", "x", "i", "nullable", "word"], id="max"),
        pytest.param("first", ["num", "name", "fkey", "cat", "day", "inull", "flag", "x", "i", "nullable", "word"], id="first"),
    ],
)
def test_groupby_all_columns(frame, func, columns):
    """Without a selection: every numeric column, for ``first`` every column, for ``max`` every one but the categories."""
    actual = getattr(frame.drop("price", "wide").npg.groupby("num"), func)()
    assert actual.columns == columns


def test_groupby_skipna_decides_about_nulls_and_nans():
    frame = pl.DataFrame({"k": [0, 0, 1, 1, 2], "x": [1.0, None, 2.0, float("nan"), 3.0]})
    skipped = frame.npg.groupby("k")["x"].sum()["x"].to_list()
    assert skipped == [1.0, 2.0, 3.0]
    poisoned = frame.npg.groupby("k", skipna=False)["x"].sum()["x"].to_numpy()
    np.testing.assert_array_equal(poisoned, [np.nan, np.nan, 3.0])


def test_groupby_agg_forms(frame):
    actual = frame.npg.groupby("num").agg(total=("x", "sum"), top=("i", "max"))
    desired = group_with_polars(frame, "num", [pl.col("x").sum().alias("total"), pl.col("i").max().alias("top")], True, True)
    np.testing.assert_allclose(actual["total"].to_numpy(), desired["total"].to_numpy())
    assert actual["top"].to_list() == desired["top"].to_list()
    assert frame.npg.groupby("num").agg({"x": "mean"}).columns == ["num", "x"]
    # a keyword goes to the functions that take it
    assert_same_groupby_result(
        frame.npg.groupby("num").agg({"x": "std", "i": "sum"}, ddof=0),
        group_with_polars(frame, "num", [pl.col("x").std(ddof=0), pl.col("i").sum()], True, True),
    )


def test_series_groupby(frame):
    actual = frame["i"].npg.groupby(frame["num"]).sum()
    assert actual.columns == ["num", "i"]
    assert actual["i"].to_list() == frame.group_by("num").agg(pl.col("i").sum()).sort("num")["i"].to_list()
    unnamed = npg.groupby(pl.Series([1.0, 2.0, 3.0]), np.array([1, 0, 1])).sum()
    assert unnamed.columns == ["key_0", "value"]
    assert unnamed["value"].to_list() == [2.0, 4.0]


ORDERS = pl.DataFrame({"x": [5, 10], "k": [0, 1]})


class _Channel(enum.Enum):
    WEB = 1
    STORE = 2


# keys that are not all strings stay the objects they are, behind a missing one as well
_OBJECT_KEYS = [
    pytest.param(
        pl.Series("x", [5, 10, 20]),
        np.array(keys, dtype=object),
        {"sort": False, "dropna": False},
        "sum",
        {"key_0": np.array(keys, dtype=object), "x": [5, 10, 20]},
        id=name,
    )
    for name, keys in [
        ("members of an enum", [_Channel.STORE, _Channel.WEB, None]),
        ("members behind a None", [None, _Channel.STORE, _Channel.WEB]),
        ("mixed kinds behind a None", [None, "a", 1]),
    ]
]


class _OwnFrame(pl.DataFrame):
    """A class of the caller's own over the one of polars."""


@pytest.mark.parametrize(
    ("data", "by", "options", "func", "desired"),
    [
        # a Series is the keys, whatever its name is, and the row count is named size
        pytest.param(ORDERS[["x"]], ORDERS["k"] > 0, {}, "sum", {"k": [False, True], "x": [5, 10]}, id="named as a column"),
        pytest.param(ORDERS, ORDERS["k"] > 0, {}, "size", {"k": [False, True], "size": [1, 1]}, id="size of a DataFrame"),
        pytest.param(ORDERS["x"], ORDERS["k"], {}, "size", {"k": [0, 1], "size": [1, 1]}, id="size of a Series"),
        # a nan among the strings of a list is a null
        pytest.param(
            ORDERS["x"],
            [["b", float("nan")]],
            {"dropna": False},
            "sum",
            {"key_0": ["b", None], "x": [5, 10]},
            id="strings and nan",
        ),
        # strings behind a missing key are strings
        pytest.param(
            ORDERS["x"],
            np.array([None, "b"], dtype=object),
            {"sort": False, "dropna": False},
            "sum",
            {"key_0": [None, "b"], "x": [5, 10]},
            id="strings behind a None",
        ),
        pytest.param(_OwnFrame(ORDERS), "k", {}, "sum", {"k": [0, 1], "x": [5, 10]}, id="subclass"),
        # python objects are labeled as the ones of an array
        pytest.param(
            ORDERS["x"],
            pl.Series("o", ["b", "a"], dtype=pl.Object),
            {},
            "sum",
            {"o": ["a", "b"], "x": [10, 5]},
            id="python objects",
        ),
        *_OBJECT_KEYS,
    ],
)
def test_groupby_key_by_hand(data, by, options, func, desired):
    actual, desired = getattr(npg.groupby(data, by, **options), func)(), pl.DataFrame(desired)
    assert actual.schema == desired.schema
    # (python objects are not equal to ``assert_frame_equal``)
    assert actual.to_dict(as_series=False) == desired.to_dict(as_series=False)


# the value columns numpy does not hold as they are, two rows of one group and one of another
SIZES = pl.Series(["low", "high", "low"], dtype=pl.Enum(["low", "high"]))
ZONED = pl.Series([datetime.datetime(2024, 1, day) for day in (1, 2, 3)]).dt.replace_time_zone("Europe/Berlin")
LARGE = pl.Series([2**53 + 1, None, 1])
FLAGS = pl.Series([False, None, True])
# a group without a string before one with a string, whatever the dtype of the strings is
_MISSING_FIRST = [
    pytest.param(pl.Series([None, None, "a"], dtype=dtype), "first", True, EXPRESSIONS["first"], id=f"no first {name}")
    for name, dtype in [
        ("String", pl.String),
        ("Categorical", pl.Categorical),
        ("Enum", pl.Enum(["a"])),
        ("Object", pl.Object),
    ]
]


@pytest.mark.parametrize("compose", [pl.DataFrame, dict], ids=["frame", "mapping"])
@pytest.mark.parametrize(
    ("values", "func", "skipna", "expression"),
    [
        *_MISSING_FIRST,
        pytest.param(pl.Series(["b", None, "a"]), "min", False, STRING_EXPRESSIONS["min", False], id="first min poisoned"),
        pytest.param(SIZES, "last", True, EXPRESSIONS["last"], id="last of an Enum"),
        pytest.param(ZONED, "nunique", True, EXPRESSIONS["nunique"], id="nunique of dates with a time zone"),
        pytest.param(ZONED, "count", True, EXPRESSIONS["count"], id="count of dates with a time zone"),
        pytest.param(LARGE, "count", True, EXPRESSIONS["count"], id="count of large integers"),
        pytest.param(FLAGS, "any", True, lambda c: c.any(), id="any that skips a null"),
        pytest.param(pl.Series([None, None, False]), "all", True, lambda c: c.all(), id="all of nulls alone"),
    ],
)
def test_groupby_values_match_polars(compose, values, func, skipna, expression):
    data = {"k": np.array([0, 0, 1]), "x": values}
    actual = getattr(npg.groupby(compose(data), "k", skipna=skipna)["x"], func)()["x"]
    desired = pl.DataFrame(data).group_by("k", maintain_order=True).agg(expression(pl.col("x")))
    actual = actual.tolist() if compose is dict else actual.to_list()
    assert actual == desired["x"].to_list()


_DTYPES_NOT_TAKEN = [
    pytest.param(
        values,
        func,
        {},
        NotImplementedError,
        GROUPBY_DTYPE_NOT_TAKEN.format(func=func, dtype=values.dtype),
        id=f"{func} of {name}",
    )
    for name, values, func in [
        ("an Enum", SIZES, "max"),
        ("a Categorical", SIZES.cast(pl.Categorical), "min"),
        ("dates with a time zone", ZONED, "max"),
        ("decimals", pl.Series([0.5, None, 1]).cast(pl.Decimal(10, 2)), "sum"),
        ("integers of 128 bits", pl.Series([1, 2, 3], dtype=pl.Int128), "sum"),
        ("times of day", pl.Series([datetime.time(hour) for hour in (1, 2, 3)]), "count"),
        ("lists", pl.Series([[1], [2, 3], []]), "first"),
        ("structs", pl.Series([{"a": 1}, {"a": 2}, {"a": 3}]), "count"),
    ]
]
_VALUES_REFUSED = [
    pytest.param(LARGE, "first", {}, npg.LossyConversionError, GROUPBY_INTEGERS_NOT_HELD, id="large integers"),
    pytest.param(
        FLAGS, "any", {"skipna": False}, NotImplementedError, GROUPBY_FLAG_UNDECIDED.format(func="any"), id="any with a null"
    ),
    pytest.param(
        pl.Series([None] * 3),
        "any",
        {"skipna": False},
        NotImplementedError,
        GROUPBY_FLAG_UNDECIDED.format(func="any"),
        id="any of nulls alone",
    ),
]


@pytest.mark.parametrize("compose", [pl.DataFrame, dict], ids=["frame", "mapping"])
@pytest.mark.parametrize(("values", "func", "options", "error", "message"), [*_DTYPES_NOT_TAKEN, *_VALUES_REFUSED])
def test_groupby_refuses_values(compose, values, func, options, error, message):
    grouped = npg.groupby(compose({"k": np.array([0, 0, 1]), "x": values}), "k")
    with pytest.raises(error, match=re.escape(f"the column 'x' is not aggregated: {message}")):
        getattr(grouped["x"], func)(**options)


# a frame that is not collected
_FRAME_REFUSED = [
    pytest.param(ORDERS.lazy(), "k", "sum", TypeError, GROUPBY_TYPE_UNKNOWN.format(type_name="LazyFrame"), id="LazyFrame")
]
# a tuple, which polars reads as several names and pandas as one
_KEYS_REFUSED = [
    pytest.param(
        ORDERS, pl.Series("c", [0, 0, 1]), "size", ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="length"
    ),
    pytest.param(ORDERS, ("x", "k"), "size", KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=("x", "k")), id="tuple"),
]
# two columns of one name in the result, as polars refuses them
_NAMES_TAKEN = [
    pytest.param(
        ORDERS.rename({"k": "size"}),
        "size",
        "size",
        ValueError,
        GROUPBY_RESULT_NAME_TAKEN.format(name="size"),
        id="key named size",
    ),
    pytest.param(
        ORDERS, ORDERS["k"] > 0, "sum", ValueError, GROUPBY_RESULT_NAME_TAKEN.format(name="k"), id="key named as a value"
    ),
]
# units polars has no dtype for, or reads as another one: refused before the rows are counted
_UNITS_NOT_HELD = [
    pytest.param(
        ORDERS,
        np.array([1, 2], dtype=dtype),
        "size",
        NotImplementedError,
        GROUPBY_POLARS_UNIT_NOT_HELD.format(dtype=dtype, kind=kind),
        id=name,
    )
    for name, dtype, kind in [
        ("seconds", "datetime64[s]", "M"),
        ("tens of us", "datetime64[10us]", "M"),
        ("durations of days", "timedelta64[D]", "m"),
    ]
]


@pytest.mark.parametrize(
    ("data", "by", "func", "error", "message"), [*_FRAME_REFUSED, *_KEYS_REFUSED, *_NAMES_TAKEN, *_UNITS_NOT_HELD]
)
def test_groupby_refuses(data, by, func, error, message):
    with pytest.raises(error, match=re.escape(message)):
        getattr(npg.groupby(data, by), func)()


def test_package_does_not_import_polars():
    code = textwrap.dedent("""\
        import sys, numpy_groupies as npg
        npg.groupby({'k': [1, 1, 2], 'x': [1., 2., 3.]}, 'k').sum()
        assert 'polars' not in sys.modules
        """)
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("keys", [[1.0, float("nan"), 2.0, 1.0], [1.0, float("nan"), None, 1.0]], ids=["no null", "a null"])
def test_groupby_drops_nan_key_with_or_without_null(keys):
    """The nan of a key column is a missing key, whether the column holds a
    null beside it or not."""
    data = pl.DataFrame({"k": keys, "x": [1.0, 2.0, 3.0, 4.0]})
    dropped = data.npg.groupby("k").sum()
    assert not dropped["k"].is_nan().any()
    assert dropped.filter(pl.col("k") == 1.0)["x"].to_list() == [5.0]
    kept = data.npg.groupby("k", dropna=False).sum()
    assert kept.height == dropped.height + 1
