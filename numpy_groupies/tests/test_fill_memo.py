"""The memo of ``resolve_call_fill_value``: a date or a duration is keyed by its exact
ticks, so neither hashing nor comparing keys converts units (which overflows).
"""

import numpy as np
import pytest

from numpy_groupies import fills
from numpy_groupies.fills import resolve_call_fill_value


def ticks(value):
    return value.dtype.str, int(value.view(np.int64))


@pytest.fixture(autouse=True)
def fresh_memo():
    fills._resolve_call_fill_value_cached.cache_clear()
    yield
    fills._resolve_call_fill_value_cached.cache_clear()


def test_date_beyond_the_hash_of_numpy():
    # hash(np.datetime64(2**63 - 1, "2s")) raises an OverflowError
    fill = np.datetime64(2**63 - 1, "2s")
    with pytest.raises(OverflowError):
        hash(fill)
    held = resolve_call_fill_value("max", fill, None, np.dtype("M8[s]"))
    assert isinstance(held, np.datetime64)
    assert ticks(held) == ticks(fill)
    again = resolve_call_fill_value("max", fill, None, np.dtype("M8[s]"))
    assert ticks(again) == ticks(fill)
    assert fills._resolve_call_fill_value_cached.cache_info().hits == 1


@pytest.mark.parametrize(
    "fill",
    [
        np.datetime64(5, "s"),
        np.datetime64("NaT", "s"),
        np.timedelta64(0, "M"),
        np.timedelta64(2**62, "D"),
        np.timedelta64("NaT", "ms"),
    ],
    ids=repr,
)
def test_temporal_fill_is_handed_back_as_it_is(fill):
    dtype = np.dtype("m8[s]" if isinstance(fill, np.timedelta64) else "M8[s]")
    for _ in range(2):
        held = resolve_call_fill_value("max", fill, None, dtype)
        assert type(held) is type(fill)
        assert ticks(held) == ticks(fill)
    assert fills._resolve_call_fill_value_cached.cache_info().hits == 1


def test_memo_key_holds_no_temporal_scalar(monkeypatch):
    # a key that holds the scalar is hashed and compared by numpy, which converts units: a
    # duration of years against one of months overflows where the hashes meet
    seen = []
    cached = fills._resolve_call_fill_value_cached

    def spy(*args):
        seen.append(args)
        return cached(*args)

    monkeypatch.setattr(fills, "_resolve_call_fill_value_cached", spy)
    for fill in (np.timedelta64(7, "Y"), np.timedelta64(84, "M"), np.datetime64(3, "D"), np.datetime64("NaT", "s")):
        resolve_call_fill_value("max", fill, None, None)
    assert len(seen) == 4
    assert not any(isinstance(arg, np.generic) for args in seen for arg in args)


def test_distinct_temporal_fills_never_share_a_key():
    fills_ = [
        np.timedelta64(7, "Y"),
        np.timedelta64(84, "M"),
        np.timedelta64(1, "s"),
        np.timedelta64(1000, "ms"),
        np.timedelta64("NaT", "s"),
        np.timedelta64("NaT", "ms"),
        np.timedelta64(np.iinfo(np.int64).min + 1, "s"),
        np.datetime64(1, "s"),
        np.datetime64(1, "ms"),
        np.datetime64("NaT", "s"),
        np.datetime64("NaT", "D"),
        np.datetime64(2**63 - 1, "2s"),
    ]
    keys = [fills.temporal_fill_key(fill) for fill in fills_]
    assert len(set(keys)) == len(fills_)
    for key, fill in zip(keys, fills_, strict=True):
        rebuilt = fills.temporal_fill_from_key(key)
        assert type(rebuilt) is type(fill)
        assert ticks(rebuilt) == ticks(fill)


def test_generic_unit_duration_stays_out_of_the_memo():
    with pytest.warns(DeprecationWarning):
        fill = np.timedelta64(5)
    assert fills.temporal_fill_key(fill) is None
    resolve_call_fill_value("max", fill, None, np.dtype("m8[s]"))
    assert fills._resolve_call_fill_value_cached.cache_info().currsize == 0
