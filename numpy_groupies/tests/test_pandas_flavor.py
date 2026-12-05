"""The groupby of the package on pandas objects, held against the groupby of pandas."""

from __future__ import annotations

import numpy as np
import pytest

import numpy_groupies as npg

pd = pytest.importorskip("pandas")
import numpy_groupies.pandas_flavor

FUNCS = ["sum", "prod", "mean", "median", "std", "var", "min", "max", "first", "last", "count", "nunique"]


def compose_frame(rows=500):
    rng = np.random.default_rng(0)
    floats = rng.standard_normal(rows).round(1)
    floats[rng.random(rows) < 0.2] = np.nan
    names = rng.choice(np.array(["a", "b", "c", None], dtype=object), rows)
    return pd.DataFrame(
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


FRAME = compose_frame()
KEYS = ["name", "num", "fkey", "cat", "day", ["name", "num"], ["cat", "fkey", "num"]]


def assert_same_answer(got, want):
    """The answer of pandas: the values (as floats), the index and the names."""
    if isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got.astype(float), want.astype(float), check_index_type=False)
    else:
        pd.testing.assert_frame_equal(got.astype(float), want.astype(float), check_index_type=False)


@pytest.mark.parametrize("dropna", [True, False])
@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("label", [None, True], ids=["as needed", "labelled"])
@pytest.mark.parametrize("by", KEYS, ids=str)
@pytest.mark.parametrize("func", FUNCS)
def test_groupby_matches_pandas(func, by, label, sort, dropna):
    values = ["x", "i", "nullable"]
    got = getattr(FRAME.npg.groupby(by, sort=sort, dropna=dropna, label=label)[values], func)()
    want = getattr(FRAME.groupby(by, sort=sort, dropna=dropna, observed=True)[values], func)()
    assert_same_answer(got, want)


@pytest.mark.parametrize("by", KEYS, ids=str)
def test_groupby_size_matches_pandas(by):
    assert_same_answer(FRAME.npg.groupby(by).size(), FRAME.groupby(by, observed=True).size())


def test_groupby_single_column_answers_series():
    got = npg.groupby(FRAME, "num")["x"].mean()
    assert isinstance(got, pd.Series)
    assert_same_answer(got, FRAME.groupby("num")["x"].mean())


def test_groupby_all_numeric_columns():
    got = FRAME.npg.groupby("num").mean()
    assert_same_answer(got, FRAME.groupby("num").mean(numeric_only=True))


def test_groupby_poisons_without_skipna():
    got = FRAME.npg.groupby("num", skipna=False)["x"].sum()
    assert_same_answer(got, FRAME.groupby("num")["x"].sum(skipna=False))


def test_groupby_agg_forms():
    assert_same_answer(
        FRAME.npg.groupby("num").agg({"x": "sum", "i": "max"}), FRAME.groupby("num").agg({"x": "sum", "i": "max"})
    )
    assert_same_answer(
        FRAME.npg.groupby("num").agg(total=("x", "sum"), top=("i", "max")),
        FRAME.groupby("num").agg(total=("x", "sum"), top=("i", "max")),
    )
    assert_same_answer(FRAME.npg.groupby("num")["x"].quantile(0.3), FRAME.groupby("num")["x"].quantile(0.3))


def test_series_groupby():
    got = FRAME["x"].npg.groupby(FRAME["num"]).mean()
    assert_same_answer(got, FRAME["x"].groupby(FRAME["num"]).mean())
    got = npg.groupby(FRAME["x"], [FRAME["num"], FRAME["cat"]]).max()
    assert_same_answer(got, FRAME["x"].groupby([FRAME["num"], FRAME["cat"]], observed=True).max())


def test_groupby_keys_as_array():
    keys = FRAME["num"].to_numpy() % 2
    assert_same_answer(FRAME.npg.groupby(keys)["i"].sum(), FRAME.groupby(keys)["i"].sum())
