"""The groupby of the package on pandas objects, held against the groupby of pandas."""

import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.tests.helpers import GROUPBY_ACCESSORS, assert_refuses_alike, compose_missing_words
from numpy_groupies.validation import GROUPBY_KEY_NOT_TAKEN, LABEL_KEYS_LENGTHS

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
    ("func", "kwargs"), [pytest.param("mean", {"numeric_only": True}, id="mean"), pytest.param("first", {}, id="first")]
)
def test_groupby_all_columns(frame, func, kwargs):
    """Without a selection: every numeric column, and for ``first`` every column, the strings with missing
    ones included.  The categorical and the nullable column keep their dtype in pandas alone."""
    actual = getattr(frame.npg.groupby("num"), func)()
    desired = getattr(frame.groupby("num"), func)(**kwargs)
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
    # a Series key is read by its index: of rows in another order, and of every other row only
    shuffled = frame.sample(frac=1, random_state=0)
    actual = npg.groupby(shuffled[["x", "i"]], [frame["name"], frame["num"]]).sum()
    assert_same_groupby_result(actual, shuffled[["x", "i"]].groupby([frame["name"], frame["num"]]).sum())
    actual = npg.groupby(frame["x"], frame["num"][::2], dropna=False).mean()
    assert_same_groupby_result(actual, frame["x"].groupby(frame["num"][::2], dropna=False).mean())


def test_groupby_keys_as_array(frame):
    keys = frame["num"].to_numpy() % 2
    assert_same_groupby_result(frame.npg.groupby(keys)["i"].sum(), frame.groupby(keys)["i"].sum())


# the orders of the issue: four amounts, their channel by the same index, the two small ones kept, and the orders
# ranked by their amount, which puts both store orders first
AMOUNT = pd.Series([5, 10, 90, 80], index=list("ABCD"))
CHANNEL = pd.Series(["web", "web", "store", "store"], index=AMOUNT.index)
SMALL = AMOUNT[AMOUNT < 20]
RANKED = AMOUNT.sort_values(ascending=False)

# a Series key is read by its index, as pandas reads it: the issue's orders filtered, and ranked by their amount;
# the rows of a label the key lacks have a missing key
_SERIES_KEYS_BY_INDEX = [
    pytest.param(SMALL, CHANNEL, "size", {"web": 2}, id="size of the filtered orders"),
    pytest.param(SMALL, CHANNEL, "sum", {"web": 15}, id="sum of the filtered orders"),
    pytest.param(RANKED, CHANNEL, "sum", {"store": 170, "web": 15}, id="sum of the ranked orders"),
    pytest.param(RANKED.to_frame("x"), CHANNEL, "sum", {"x": {"store": 170, "web": 15}}, id="of a DataFrame"),
    pytest.param(AMOUNT, CHANNEL[SMALL.index], "sum", {"web": 15}, id="a key of two orders"),
]


@pytest.mark.parametrize(("data", "by", "func", "desired"), _SERIES_KEYS_BY_INDEX)
def test_groupby_reads_series_key_by_its_index(data, by, func, desired):
    actual = getattr(npg.groupby(data, by), func)().to_dict()
    assert actual == desired


# the orders as a frame of numbers, its index named, and the orders by a MultiIndex of their channel and their day
ORDERS = pd.DataFrame({"x": AMOUNT, "day": [1, 2, 1, 2]}).rename_axis("order")
BY_CHANNEL_AND_DAY = pd.MultiIndex.from_arrays([CHANNEL, ORDERS["day"]], names=["channel", "day"])
AMOUNT_BY_CHANNEL_AND_DAY = pd.Series(AMOUNT.to_numpy(), index=BY_CHANNEL_AND_DAY)

# a Series key by its index: of the same index, of another order, of other rows, with duplicate labels where its
# index is the one of the data
_SERIES_KEYS = [
    pytest.param(AMOUNT, CHANNEL, id="Series of the same index"),
    pytest.param(RANKED, CHANNEL, id="Series of another order"),
    pytest.param(AMOUNT, CHANNEL[SMALL.index], id="Series of fewer rows"),
    pytest.param(SMALL, CHANNEL, id="Series of more rows"),
    pytest.param(ORDERS.sort_values("x"), CHANNEL, id="Series for a DataFrame"),
    pytest.param(pd.Series([1, 2, 3], index=list("AAB")), pd.Series([0, 1, 1], index=list("AAB")), id="duplicate labels"),
]
# an Index, an array and the other arrays of pandas by position; a MultiIndex by its tuples, as one key
_POSITIONAL_KEYS = [
    pytest.param(AMOUNT, pd.Index(CHANNEL.to_numpy(), name="channel"), id="Index"),
    pytest.param(AMOUNT, AMOUNT.index, id="the index of the data"),
    pytest.param(RANKED, CHANNEL.to_numpy(), id="array"),
    pytest.param(RANKED, pd.Categorical(CHANNEL), id="Categorical"),
    pytest.param(RANKED, pd.array(CHANNEL.to_numpy(), dtype="string"), id="array of pandas"),
    pytest.param(AMOUNT, BY_CHANNEL_AND_DAY, id="MultiIndex"),
    pytest.param(AMOUNT_BY_CHANNEL_AND_DAY, BY_CHANNEL_AND_DAY, id="the MultiIndex of the data"),
    pytest.param(AMOUNT, [BY_CHANNEL_AND_DAY, ORDERS["day"].to_numpy()], id="MultiIndex and an array"),
    pytest.param(AMOUNT, pd.MultiIndex.from_arrays([["u", None, "u", "v"], [1, 1, 2, 2]]), id="MultiIndex with a None"),
]
# a name is a column, else a level of the index; a list is several keys, each read as alone
_NAMES_AND_LISTS = [
    pytest.param(ORDERS, "order", id="level of a DataFrame"),
    pytest.param(ORDERS["x"], "order", id="level of a Series"),
    pytest.param(AMOUNT_BY_CHANNEL_AND_DAY, "day", id="level of a MultiIndex"),
    pytest.param(AMOUNT_BY_CHANNEL_AND_DAY, ["channel", "day"], id="levels of a MultiIndex"),
    pytest.param(ORDERS, ["day", "order"], id="column and level"),
    pytest.param(ORDERS, ["day", RANKED.rank()], id="column and Series of another order"),
    pytest.param(ORDERS, ["day", CHANNEL.to_numpy()], id="column and array"),
]


@pytest.mark.parametrize("func", ["sum", "size"])
@pytest.mark.parametrize(("data", "by"), [*_SERIES_KEYS, *_POSITIONAL_KEYS, *_NAMES_AND_LISTS])
def test_groupby_key_forms_match_pandas(data, by, func):
    actual = getattr(npg.groupby(data, by), func)()
    desired = getattr(data.groupby(by, observed=True), func)()
    assert_same_groupby_result(actual, desired)


# refused in pandas' own words, as by its groupby: a Series key of duplicate labels to be aligned, a name of a
# column and of a level of the index alike
_KEYS_REFUSED_AS_PANDAS_REFUSES = [
    pytest.param(SMALL, pd.Series(["web", "web", "store"], index=list("AAB")), id="Series of duplicate labels"),
    pytest.param(ORDERS.assign(order=1), "order", id="name of a column and of a level"),
]


@pytest.mark.parametrize(("data", "by"), _KEYS_REFUSED_AS_PANDAS_REFUSES)
def test_groupby_refuses_key_as_pandas_does(data, by):
    assert_refuses_alike(lambda: npg.groupby(data, by).size(), lambda: data.groupby(by).size())


# keys that have not one value per row of the object grouped, refused when they are labeled; a Series key is
# read by its index instead
_KEYS_OF_ANOTHER_LENGTH = [
    pytest.param(SMALL, CHANNEL.to_numpy(), ValueError, LABEL_KEYS_LENGTHS.format(length=4, n_rows=2), id="array of 4"),
    pytest.param(SMALL, pd.Index(CHANNEL), ValueError, LABEL_KEYS_LENGTHS.format(length=4, n_rows=2), id="Index of 4"),
    pytest.param(SMALL, BY_CHANNEL_AND_DAY, ValueError, LABEL_KEYS_LENGTHS.format(length=4, n_rows=2), id="MultiIndex of 4"),
    pytest.param(
        SMALL.to_frame("x"),
        ["x", CHANNEL.to_numpy()],
        ValueError,
        LABEL_KEYS_LENGTHS.format(length=4, n_rows=2),
        id="a name and an array of 4",
    ),
]
# what is neither a name of the object nor the keys themselves: a name not found (a tuple is a name, as pandas
# reads it), the values of a list (a list is several keys), what pandas applies to the index, a 2-D array
_KEYS_NOT_TAKEN = [
    pytest.param(ORDERS, "nope", KeyError, GROUPBY_KEY_NOT_TAKEN.format(by="nope"), id="name not found"),
    pytest.param(ORDERS, ("x", "day"), KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=("x", "day")), id="tuple"),
    pytest.param(SMALL, ("web", "web"), KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=("web", "web")), id="tuple of 2 for 2"),
    pytest.param(SMALL, ["web", "store"], KeyError, GROUPBY_KEY_NOT_TAKEN.format(by="web"), id="list of values"),
    pytest.param(SMALL, str.lower, KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=str.lower), id="callable"),
    pytest.param(SMALL, {"A": 0, "B": 1}, KeyError, GROUPBY_KEY_NOT_TAKEN.format(by={"A": 0, "B": 1}), id="dict"),
    pytest.param(SMALL, pd.Grouper(level=0), KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=pd.Grouper(level=0)), id="Grouper"),
    pytest.param(SMALL, None, KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=None), id="None"),
    pytest.param(SMALL, np.zeros((1, 2)), KeyError, GROUPBY_KEY_NOT_TAKEN.format(by=np.zeros((1, 2))), id="2-D array"),
]


@pytest.mark.parametrize("accessor", GROUPBY_ACCESSORS)
@pytest.mark.parametrize(("data", "by", "error", "message"), [*_KEYS_OF_ANOTHER_LENGTH, *_KEYS_NOT_TAKEN])
def test_groupby_refuses_key(data, by, error, message, accessor):
    grouped = npg.groupby(data, by)
    with pytest.raises(error, match=re.escape(message)):
        accessor(grouped)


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
