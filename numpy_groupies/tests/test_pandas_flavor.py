"""The groupby of the package on pandas objects, held against the groupby of pandas."""

import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.tests.helpers import compose_missing_words
from numpy_groupies.validation import (
    GROUPBY_COLUMNS_NESTED,
    GROUPBY_DTYPE_NOT_TAKEN,
    GROUPBY_FLAG_UNDECIDED,
    GROUPBY_INTEGERS_NOT_HELD,
    GROUPBY_KEY_NOT_TAKEN,
    GROUPBY_NAME_AMBIGUOUS,
    GROUPBY_SERIES_INDEXES_DIFFER,
    GROUPBY_SERIES_KEY_NOT_UNIQUE,
    GROUPBY_TYPE_UNKNOWN,
    LABEL_KEYS_LENGTHS,
    LABEL_KEYS_NOT_LABELS,
    OBJECT_COLUMN_NOT_STRINGS,
    VALUES_NOT_ORDERED,
)

pd = pytest.importorskip("pandas")
import numpy_groupies.pandas_flavor

FUNCS = ["sum", "prod", "mean", "median", "std", "var", "min", "max", "first", "last", "count", "nunique"]


def compose_frame(rng, rows=500):
    floats = rng.standard_normal(rows).round(1)
    floats[rng.random(rows) < 0.2] = np.nan
    names = rng.choice(np.array(["a", "b", "c", None], dtype=object), rows)
    frame = pd.DataFrame(
        {
            "name": names,
            "num": rng.integers(0, 4, rows) * 2,
            "fkey": rng.choice([0.5, 1.5, np.nan], rows),
            "cat": pd.Categorical(rng.choice(["x", "y", "z"], rows), categories=["z", "y", "x", "unused"]),
            "day": rng.choice(np.array(["2021-01-01", "2021-01-02", "NaT"], dtype="M8[ns]"), rows),
            "x": floats,
            "i": rng.integers(-5, 5, rows),
            "nullable": pd.Series(rng.integers(0, 5, rows), dtype="Int64").where(rng.random(rows) > 0.1),
        }
    )
    # a column of strings, which pandas hands over as an object array, with missing ones
    frame["word"] = pd.Series(compose_missing_words(rng, frame["num"].to_numpy()), dtype="str")
    return frame


@pytest.fixture(scope="module")
def frame(rng_mod):
    """The frame of the module, drawn once from the generator of the suite."""
    return compose_frame(rng_mod)


KEYS = ["name", "num", "fkey", "cat", "day", ["name", "num"], ["cat", "fkey", "num"]]


def assert_same_groupby_result(actual, desired):
    """The answer of pandas: the values (as floats), the index and the names."""
    if isinstance(desired, pd.Series):
        pd.testing.assert_series_equal(actual.astype(float), desired.astype(float), check_index_type=False)
    else:
        pd.testing.assert_frame_equal(actual.astype(float), desired.astype(float), check_index_type=False)


@pytest.mark.parametrize("dropna", [True, False])
@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("label", [None, True], ids=["as needed", "labeled"])
@pytest.mark.parametrize("by", KEYS, ids=str)
@pytest.mark.parametrize("func", FUNCS)
def test_groupby_matches_pandas(frame, func, by, label, sort, dropna):
    values = ["x", "i", "nullable"]
    actual = getattr(frame.npg.groupby(by, sort=sort, dropna=dropna, label=label)[values], func)()
    desired = getattr(frame.groupby(by, sort=sort, dropna=dropna, observed=True)[values], func)()
    assert_same_groupby_result(actual, desired)


@pytest.mark.parametrize("by", KEYS, ids=str)
def test_groupby_size_matches_pandas(frame, by):
    assert_same_groupby_result(frame.npg.groupby(by).size(), frame.groupby(by, observed=True).size())


# the reductions of a column of strings with missing ones, by ``skipna``, and the call of pandas that
# answers the same; its grouped min and max skip a missing string even without ``skipna``, its Series
# ones do not
PANDAS_STRING_REDUCTIONS = {
    ("first", True): lambda grouped: grouped.first(),
    ("last", True): lambda grouped: grouped.last(),
    ("min", True): lambda grouped: grouped.min(),
    ("max", True): lambda grouped: grouped.max(),
    ("count", True): lambda grouped: grouped.count(),
    ("nunique", True): lambda grouped: grouped.nunique(),
    ("first", False): lambda grouped: grouped.first(skipna=False),
    ("last", False): lambda grouped: grouped.last(skipna=False),
    ("min", False): lambda grouped: grouped.agg(lambda values: values.min(skipna=False)),
    ("max", False): lambda grouped: grouped.agg(lambda values: values.max(skipna=False)),
    ("nunique", False): lambda grouped: grouped.nunique(dropna=False),
}


@pytest.mark.parametrize(("func", "skipna"), PANDAS_STRING_REDUCTIONS, ids=str)
def test_groupby_string_column_matches_pandas(frame, func, skipna):
    """A column of strings with missing ones, which pandas hands over as an object array, in the default
    backend - numba's, where numba is installed."""
    actual = getattr(frame.npg.groupby("num", skipna=skipna)["word"], func)()
    desired = PANDAS_STRING_REDUCTIONS[func, skipna](frame.groupby("num")["word"])
    pd.testing.assert_series_equal(actual, desired, check_index_type=False)


def test_groupby_single_column_returns_series(frame):
    actual = npg.groupby(frame, "num")["x"].mean()
    assert isinstance(actual, pd.Series)
    assert_same_groupby_result(actual, frame.groupby("num")["x"].mean())


@pytest.mark.parametrize(
    ("func", "left_out", "kwargs"),
    [
        pytest.param("mean", [], {"numeric_only": True}, id="mean"),
        pytest.param("first", [], {}, id="first"),
        # (pandas refuses the extremes of categories without an order)
        pytest.param("min", ["cat"], {}, id="min"),
        pytest.param("max", ["cat"], {}, id="max"),
    ],
)
def test_groupby_all_columns(frame, func, left_out, kwargs):
    """Without a selection: every numeric column, for ``first`` every column, the strings with missing ones
    included, and for ``min`` and ``max`` every one but the categories.  The categorical and the nullable
    column keep their dtype in pandas alone."""
    actual = getattr(frame.npg.groupby("num"), func)()
    desired = getattr(frame.drop(columns=left_out).groupby("num"), func)(**kwargs)
    pd.testing.assert_frame_equal(actual, desired, check_index_type=False, check_dtype=False, check_categorical=False)


def test_groupby_poisons_without_skipna(frame):
    actual = frame.npg.groupby("num", skipna=False)["x"].sum()
    # (the ``skipna`` of a grouped sum is pandas 3 on, the one of a Series older)
    assert_same_groupby_result(actual, frame.groupby("num")["x"].agg(lambda values: values.sum(skipna=False)))


def test_groupby_agg_forms(frame):
    assert_same_groupby_result(
        frame.npg.groupby("num").agg({"x": "sum", "i": "max"}), frame.groupby("num").agg({"x": "sum", "i": "max"})
    )
    assert_same_groupby_result(
        frame.npg.groupby("num").agg(total=("x", "sum"), top=("i", "max")),
        frame.groupby("num").agg(total=("x", "sum"), top=("i", "max")),
    )
    assert_same_groupby_result(frame.npg.groupby("num")["x"].quantile(0.3), frame.groupby("num")["x"].quantile(0.3))
    # a keyword goes to the functions that take it (pandas hands it to none of a dict)
    assert_same_groupby_result(
        frame.npg.groupby("num").agg({"x": "std", "i": "sum"}, ddof=0),
        frame.groupby("num").agg(x=("x", lambda values: values.std(ddof=0)), i=("i", "sum")),
    )


def test_series_groupby(frame):
    actual = frame["x"].npg.groupby(frame["num"]).mean()
    assert_same_groupby_result(actual, frame["x"].groupby(frame["num"]).mean())
    actual = npg.groupby(frame["x"], [frame["num"], frame["cat"]]).max()
    assert_same_groupby_result(actual, frame["x"].groupby([frame["num"], frame["cat"]], observed=True).max())


def test_groupby_keys_as_array(frame):
    keys = frame["num"].to_numpy() % 2
    assert_same_groupby_result(frame.npg.groupby(keys)["i"].sum(), frame.groupby(keys)["i"].sum())


# four orders with their channel, the two small ones, and the orders ranked by their amount
AMOUNT = pd.Series([5, 10, 90, 80], index=list("ABCD"), name="amount")
CHANNEL = pd.Series(["web", "web", "store", "store"], index=AMOUNT.index)
SMALL = AMOUNT[AMOUNT < 20]
RANKED = AMOUNT.sort_values(ascending=False)
ORDERS = pd.DataFrame({"amount": AMOUNT, "day": [1, 2, 1, 2]}).rename_axis("order")
# two tickers of two days, and a key by ticker
PRICES = pd.DataFrame(
    {"price": [1, 2, 4, 8]}, index=pd.MultiIndex.from_product([["mon", "tue"], ["AAPL", "XOM"]], names=["day", "ticker"])
)
SECTOR = pd.Series(["tech", "oil"], index=pd.Index(["AAPL", "XOM"], name="ticker"))
BY_CHANNEL_AND_DAY = pd.MultiIndex.from_arrays([["web", None, "store", "web"], [2, 2, 1, 2]], names=["channel", "day"])


@pytest.mark.parametrize(
    ("data", "by", "options", "func", "desired"),
    [
        pytest.param(SMALL, CHANNEL, {}, "size", {"web": 2}, id="size of the small orders"),
        pytest.param(SMALL, CHANNEL, {}, "sum", {"web": 15}, id="sum of the small orders"),
        pytest.param(RANKED, CHANNEL, {}, "sum", {"store": 170, "web": 15}, id="sum of the ranked orders"),
        # (the groupby of pandas takes the 1 for a position and fails)
        pytest.param(SMALL.rename_axis(1), 1, {}, "sum", {"A": 5, "B": 10}, id="level named by an int"),
        # (pandas makes floats of the integers, the two of them one key)
        pytest.param(
            AMOUNT,
            pd.Series([2**53, 2**53 + 1], index=["B", "A"]),
            {},
            "sum",
            {2**53: 10, 2**53 + 1: 5},
            id="large ints, fewer rows",
        ),
        # named by its name a column is no value; handed as a Series it is one, where pandas drops it
        pytest.param(ORDERS[["day"]], ORDERS["day"], {}, "sum", {"day": {1: 2, 2: 4}}, id="column as a Series"),
        # keys without an order
        pytest.param(
            SMALL,
            pd.Series([(2, "B"), (2, None)], index=SMALL.index),
            {"sort": False},
            "sum",
            {(2, "B"): 5, (2, None): 10},
            id="tuples with a missing item",
        ),
        # every label up to the largest is a group
        pytest.param(SMALL, pd.array([2, 0], dtype="Int64"), {"label": False}, "sum", {0: 10, 1: 0, 2: 5}, id="Int64 as labels"),
    ],
)
def test_groupby_key_by_hand(data, by, options, func, desired):
    assert getattr(npg.groupby(data, by, **options), func)().to_dict() == desired


# a Series is read by its index: the rows of a label it lacks have a missing key
_SERIES_KEYS = [
    pytest.param(RANKED, CHANNEL[["D", "A"]], id="fewer rows in another order"),
    pytest.param(ORDERS, CHANNEL[["D", "A"]].astype("category"), id="categorical"),
    pytest.param(RANKED, CHANNEL[["D", "B", "A"]].astype(object), id="objects"),
    pytest.param(
        AMOUNT.set_axis(pd.date_range("2024", periods=4)),
        pd.Series([2, 1, 2], index=pd.to_datetime(["2024-01-04", "2024-01-01", "2024-01-02"])),
        id="by dates",
    ),
    pytest.param(AMOUNT.set_axis(list("AABC")), pd.Series([1, 0, 1, 0], index=list("AABC")), id="equal duplicate labels"),
    pytest.param(ORDERS, pd.Series([2, 1], index=list("DA"), name="week"), id="ints, fewer rows"),
    # no row of the data has a key (``object`` is the dtype of a Series without a row)
    pytest.param(ORDERS, pd.Series([], dtype=object), id="no key"),
    pytest.param(AMOUNT, pd.Series([], dtype=object), id="no key of a Series"),
    pytest.param(ORDERS, [pd.Series([], dtype=object), "day"], id="no key, and a second key"),
    # an index named like a level of the MultiIndex of the data is joined with that level
    pytest.param(PRICES, SECTOR, id="level of a DataFrame"),
    pytest.param(PRICES["price"], [SECTOR[["XOM"]], "day"], id="level of a Series, fewer rows, and a second key"),
]
# a Series is the keys, whatever its name is: one computed from a column has the name of the column, which stays a value
_KEYS_NAMED_AS_A_COLUMN = [
    pytest.param(ORDERS, ORDERS["day"] > 1, id="comparison"),
    pytest.param(ORDERS, CHANNEL.rename("day").str.upper(), id="strings"),
    pytest.param(
        ORDERS,
        pd.Series(pd.date_range("2024-12-31", periods=4), index=ORDERS.index, name="day").dt.year,
        id="year",
    ),
    pytest.param(AMOUNT, AMOUNT > 20, id="values themselves"),
    pytest.param(ORDERS, ["day", ORDERS["day"] > 1], id="two keys of a name"),
]
# an Index and an array of pandas are read by position, a MultiIndex as one key of its tuples
_POSITIONAL_KEYS = [
    pytest.param(RANKED, pd.Index(["v", None, "u", "v"], name="place"), id="Index"),
    pytest.param(RANKED, pd.Categorical(["v", "u", None, "v"], categories=["v", "u"]), id="Categorical"),
    pytest.param(RANKED, BY_CHANNEL_AND_DAY[[0, 2, 3, 0]], id="MultiIndex"),
]
# more combinations than an int64 counts, a missing key among them
WIDE = pd.DataFrame({f"k{column}": [1000, 0, column, 1000] for column in range(9)}).assign(flaw=[2.5, None, 1.5, 2.5], x=1)
# columns whose position pandas answers as an integer of numpy
SPANS = pd.DataFrame([[5, 7], [6, 8], [9, 7]], index=pd.Index([1, 2, 1], name="k"), columns=pd.interval_range(0, 2))
# a name is the one of a column or of a level of the index
_KEYS_BY_NAME = [
    pytest.param(ORDERS, ["day", "order"], id="column and level"),
    pytest.param(AMOUNT.set_axis(BY_CHANNEL_AND_DAY), ["day", "channel"], id="levels of a MultiIndex"),
    pytest.param(WIDE, [*WIDE.columns[:8], "flaw", "k8"], id="many keys"),
    pytest.param(SPANS, SPANS.columns[1], id="column named by an interval"),
]


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="defaults"),
        pytest.param({"sort": False}, id="unsorted"),
        pytest.param({"dropna": False}, id="missing kept"),
    ],
)
@pytest.mark.parametrize(("data", "by"), [*_SERIES_KEYS, *_KEYS_NAMED_AS_A_COLUMN, *_POSITIONAL_KEYS, *_KEYS_BY_NAME])
def test_groupby_key_forms_match_pandas(data, by, options):
    actual = npg.groupby(data, by, **options).first()
    desired = data.groupby(by, observed=True, **options).first()
    assert_same_groupby_result(actual, desired)


# pandas refuses them as well
_KEYS_PANDAS_REFUSES = [
    pytest.param(SMALL, CHANNEL.set_axis(list("AABC")), {}, ValueError, GROUPBY_SERIES_KEY_NOT_UNIQUE, id="duplicate labels"),
    pytest.param(
        PRICES,
        SECTOR.set_axis(pd.Index(["XOM", "XOM"], name="ticker")),
        {},
        ValueError,
        GROUPBY_SERIES_KEY_NOT_UNIQUE,
        id="duplicate labels of a level",
    ),
    pytest.param(SMALL, pd.Index([1, 2, 3]), {}, ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2), id="Index of 3"),
    pytest.param(
        ORDERS.rename_axis("day"), "day", {}, ValueError, GROUPBY_NAME_AMBIGUOUS.format(name="day"), id="column and level"
    ),
    pytest.param(
        ORDERS[["day", "day"]], "day", {}, ValueError, GROUPBY_NAME_AMBIGUOUS.format(name="day"), id="two columns of a name"
    ),
    pytest.param(ORDERS, "nope", {}, KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr("nope")), id="name not found"),
]
DATED = pd.DataFrame([[1, 5], [2, 6]], columns=pd.date_range("2024-01-01", periods=2))
# refused here whatever pandas does: two levels of one name (pandas takes the first), what pandas applies to the
# index, a column by a part of its label, a column without a name, objects without an order (pandas has one)
_KEYS_REFUSED_HERE = [
    pytest.param(
        AMOUNT.set_axis(BY_CHANNEL_AND_DAY.set_names(["day", "day"])),
        "day",
        {},
        ValueError,
        GROUPBY_NAME_AMBIGUOUS.format(name="day"),
        id="two levels of a name",
    ),
    pytest.param(
        pd.concat({"a": ORDERS}, axis=1), ("a", "day"), {}, NotImplementedError, GROUPBY_COLUMNS_NESTED, id="MultiIndex columns"
    ),
    pytest.param(
        DATED, "2024-01-01", {}, KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr("2024-01-01")), id="date by its string"
    ),
    pytest.param(DATED.set_axis([None, "x"], axis=1), [None], {}, KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=None), id="no name"),
    pytest.param(
        SMALL,
        pd.Series([1, "1"], index=SMALL.index, dtype=object),
        {},
        TypeError,
        VALUES_NOT_ORDERED.partition("{")[0],
        id="mixed",
    ),
    pytest.param(
        SMALL, BY_CHANNEL_AND_DAY[:2], {}, TypeError, VALUES_NOT_ORDERED.partition("{")[0], id="MultiIndex with a missing part"
    ),
    pytest.param(SMALL, str.lower, {}, KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=repr(str.lower)), id="callable"),
]
# data without columns, and Series of a mapping that are not aligned
_DATA_REFUSED = [
    pytest.param(pd.Index([1, 2]), "k", {}, TypeError, GROUPBY_TYPE_UNKNOWN.format(type_name="Index"), id="data of an Index"),
    pytest.param(
        {"k": SMALL, "x": SMALL.set_axis(["B", "A"])}, "k", {}, ValueError, GROUPBY_SERIES_INDEXES_DIFFER, id="two indexes"
    ),
]
# label=False takes integers from zero on, whatever the dtype of the other keys
_KEYS_NO_LABELS = [
    pytest.param(SMALL, pd.array(keys, dtype=dtype), {"label": False}, ValueError, LABEL_KEYS_NOT_LABELS, id=f"{dtype} of {keys}")
    for keys, dtype in [
        (["a", "b"], "object"),
        (["a", "b"], "str"),
        (["a", "b"], "category"),
        ([0, 1], "category"),
        ([0, 1], "Sparse[int]"),
    ]
]


@pytest.mark.parametrize(
    ("data", "by", "options", "error", "message"), [*_KEYS_PANDAS_REFUSES, *_KEYS_REFUSED_HERE, *_KEYS_NO_LABELS, *_DATA_REFUSED]
)
def test_groupby_refuses_key(data, by, options, error, message):
    with pytest.raises(error, match=re.escape(message)):
        npg.groupby(data, by, **options).size()


class _OwnFrame(pd.DataFrame):
    """A class over the one of pandas, as ``GeoDataFrame`` is."""


SALES = pd.DataFrame([[1, 5, 7], [2, 6, 8], [1, 9, 3]], columns=["k", "x", "y"])
TWICE = SALES.set_axis(["k", "x", "x"], axis=1)


@pytest.mark.parametrize(
    ("data", "aggregate"),
    [
        # several columns of one name, by position
        pytest.param(TWICE, lambda grouped: grouped.sum(), id="two columns of a name"),
        pytest.param(TWICE, lambda grouped: grouped["x"].max(), id="two columns of a name selected"),
        pytest.param(TWICE, lambda grouped: grouped.agg({"x": "sum"}), id="two columns of a name in a dict"),
        pytest.param(SALES, lambda grouped: grouped[["y", "x", "y"]].min(), id="selected twice"),
        pytest.param(SPANS, lambda grouped: grouped[list(SPANS.columns)].sum(), id="named by intervals"),
        pytest.param(SPANS, lambda grouped: grouped.agg({SPANS.columns[1]: "sum"}), id="named by intervals in a dict"),
        # the column index keeps its name and its type
        pytest.param(SALES.rename_axis(columns="field"), lambda grouped: grouped.sum(), id="named columns"),
        pytest.param(SALES.rename_axis(columns="field"), lambda grouped: grouped.agg({"y": "sum"}), id="named columns in a dict"),
        pytest.param(
            SALES.set_axis(pd.CategoricalIndex(["k", "x", "y"]), axis=1), lambda grouped: grouped.sum(), id="categories"
        ),
        pytest.param(SALES.set_axis(pd.Index(["k", 1, 2.5]), axis=1), lambda grouped: grouped.sum(), id="names of two kinds"),
        # the named results
        pytest.param(SALES, lambda grouped: grouped["x"].agg(total="sum", top="max"), id="named of one column"),
        pytest.param(SALES, lambda grouped: grouped.agg(total=pd.NamedAgg("x", "sum"), rows=("y", "size")), id="NamedAgg"),
        pytest.param(SALES, lambda grouped: grouped.agg({"x": "size", "y": "sum"}), id="size in a dict"),
        pytest.param(_OwnFrame(SALES), lambda grouped: grouped.sum(), id="subclass"),
    ],
)
def test_groupby_result_columns_match_pandas(data, aggregate):
    actual = aggregate(npg.groupby(data, "k"))
    pd.testing.assert_frame_equal(actual, pd.DataFrame(aggregate(data.groupby("k"))))


# the value columns a frame and a mapping read alike; the second group is one row
GRADES = pd.Categorical(["mid", "high", "low"], ["low", "mid", "high"], ordered=True)
LARGE = pd.array([2**53 + 1, 2**53, None], dtype="Int64")


@pytest.mark.parametrize("compose", [pd.DataFrame, dict], ids=["frame", "mapping"])
@pytest.mark.parametrize(
    ("values", "func", "options"),
    [
        # what counts or hands out needs no order of the categories
        pytest.param(GRADES, "first", {}, id="first of categories"),
        pytest.param(GRADES, "nunique", {}, id="nunique of categories"),
        # a float holds the integer, or the function needs no more than whether it is there
        pytest.param(pd.array([2**53, None, -(2**63)], dtype="Int64"), "max", {}, id="large integers a float holds"),
        pytest.param(pd.array([2**63, None, 2**53 + 2], dtype="UInt64"), "nunique", {}, id="unsigned ones a float holds"),
        pytest.param(LARGE, "count", {}, id="count of large integers"),
        # the group is decided without the missing value
        pytest.param(pd.array([5, None, 0], dtype="Int64"), "any", {"skipna": False}, id="any with a true value"),
        pytest.param(
            pd.Series(np.array(["2024-01-01", "2024-01-02", "2024-01-05"], dtype="M8[s]")), "median", {}, id="median of dates"
        ),
        # all of a group of missing values are true, there is none
        pytest.param(pd.Series([None, None, 0.0]), "all", {}, id="all of missing values alone"),
        pytest.param(pd.array([None, None, False], dtype="boolean"), "all", {}, id="all of missing flags alone"),
        # a nan of numpy is a true value, in an array of pandas as well
        pytest.param(pd.Series([0.0, None, 1.0]).array, "any", {"skipna": False}, id="any with a nan of numpy"),
    ],
)
def test_groupby_values_match_pandas(compose, values, func, options):
    data = {"k": np.array([0, 0, 1]), "x": values}
    actual = getattr(npg.groupby(compose(data), "k")["x"], func)(**options)
    if compose is dict:
        actual = actual["x"]
    desired = getattr(pd.DataFrame(data).groupby("k")["x"], func)(**options)
    assert actual.tolist() == desired.tolist()


def compose_dtype_refusal(func, values):
    return GROUPBY_DTYPE_NOT_TAKEN.format(func=func, dtype=pd.Series(values).dtype)


_ZONED = pd.Series(pd.date_range("2024", periods=3, tz="Europe/Berlin"))
_PERIODS = pd.Series(pd.period_range("2024", periods=3, freq="D"))
_INTERVALS = pd.Series(pd.interval_range(0, 3))
_SPARSE = pd.Series([1, 0, 2], dtype="Sparse[int]")
# the dtype tells, whatever the values are
_DTYPES_NOT_TAKEN = [
    pytest.param(values, func, {}, NotImplementedError, compose_dtype_refusal(func, values), id=f"{func} of {name}")
    for name, values, func in [
        ("ordered categories", GRADES, "min"),
        ("periods", _PERIODS, "count"),
        ("intervals", _INTERVALS, "first"),
        ("sparse numbers", _SPARSE, "sum"),
        ("dates with a time zone", _ZONED, "count"),
        ("missing dates", pd.Series([pd.NaT] * 3, dtype=_ZONED.dtype), "last"),
    ]
]
# a float holds 53 bits of an integer
_INTEGERS_NOT_HELD = [
    pytest.param(values, func, {}, npg.LossyConversionError, GROUPBY_INTEGERS_NOT_HELD, id=f"{func} of {name}")
    for name, values, func in [
        ("2**53 + 1", LARGE, "max"),
        ("2**53 + 1", LARGE, "nunique"),
        ("a negative one", pd.array([-(2**53) - 1, 0, None], dtype="Int64"), "min"),
        ("the largest unsigned one", pd.array([2**64 - 1, 0, None], dtype="UInt64"), "first"),
        ("categories", pd.Categorical([2**53 + 1, 2**53, None]), "nunique"),
    ]
]
_OTHER_VALUES_REFUSED = [
    pytest.param(
        pd.array([True, None, False], dtype="boolean"),
        "all",
        {"skipna": False},
        NotImplementedError,
        GROUPBY_FLAG_UNDECIDED.format(func="all"),
        id="flags",
    ),
    pytest.param(
        pd.Categorical(pd.array([0, None, 1], dtype="Int64")),
        "any",
        {"skipna": False},
        NotImplementedError,
        GROUPBY_FLAG_UNDECIDED.format(func="any"),
        id="any of categories",
    ),
    pytest.param(
        np.array([1, 2, 3], dtype=object), "count", {}, TypeError, OBJECT_COLUMN_NOT_STRINGS.format(type_name="int"), id="objects"
    ),
]


@pytest.mark.parametrize("compose", [pd.DataFrame, dict], ids=["frame", "mapping"])
@pytest.mark.parametrize(
    ("values", "func", "options", "error", "message"), [*_DTYPES_NOT_TAKEN, *_INTEGERS_NOT_HELD, *_OTHER_VALUES_REFUSED]
)
def test_groupby_refuses_values(compose, values, func, options, error, message):
    grouped = npg.groupby(compose({"k": np.array([0, 0, 1]), "x": values}), "k")
    with pytest.raises(error, match=re.escape(f"the column 'x' is not aggregated: {message}")):
        getattr(grouped["x"], func)(**options)


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize(
    "keys",
    [pytest.param([3.5, None, 1.5, 3.5], id="missing"), pytest.param([3, 1, 5, 3], id="labels without a row")],
)
def test_aggregate_with_the_labels_of_a_groupby(keys, sort):
    """The recipe of docs/pandas.md for a function of the caller's own."""
    data = pd.DataFrame({"k": keys, "x": [1, 2, 4, 8]})
    a = data["x"].to_numpy()
    labels = npg.groupby(data, "k", sort=sort).grouping
    by_label = npg.aggregate(labels.group_idx, a, func=np.sum, size=labels.size)
    actual = pd.Series(labels.select(by_label), index=labels.keys[0])
    pd.testing.assert_series_equal(actual, data.groupby("k", sort=sort)["x"].sum(), check_names=False)


@pytest.mark.parametrize("dtype", ["category", "Sparse[int]", "Int64"])
def test_groupby_label_false_reads_mapping_as_numpy(dtype):
    """A column of a mapping is an array of numpy first: integers, where a pandas object has categories or a sparse key."""
    actual = npg.groupby({"k": pd.Series([2, 0], dtype=dtype), "x": [5, 10]}, "k", label=False).sum()
    assert {name: values.tolist() for name, values in actual.items()} == {"k": [0, 1, 2], "x": [10, 0, 5]}


def test_groupby_keeps_name_of_column_called_size():
    """The row count of pandas has no name - a column called ``size`` has one."""
    data = pd.DataFrame({"k": [1, 1, 2], "size": [10, 20, 30]})
    assert data.npg.groupby("k")["size"].sum().name == "size"
    pd.testing.assert_series_equal(data.npg.groupby("k")["size"].sum(), data.groupby("k")["size"].sum())


def test_groupby_size_is_named_like_pandas_names_it():
    """The row count has no name - but the one of the column the groupby was
    narrowed to, where it was narrowed to one."""
    data = pd.DataFrame({"k": [1, 1, 2], "x": [1.0, 2.0, 3.0], "size": [10, 20, 30]})
    ours, theirs = data.npg.groupby("k"), data.groupby("k")
    for narrow in (lambda g: g, lambda g: g["x"], lambda g: g["size"], lambda g: g[["x", "size"]]):
        pd.testing.assert_series_equal(narrow(ours).size(), narrow(theirs).size())
