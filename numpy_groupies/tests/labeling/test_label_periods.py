"""``label_periods``: the datetimes grouped into the periods of a calendar."""

from __future__ import annotations

import datetime
import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.validation import DATETIMES_NOT_1D, DATETIMES_NOT_DATETIME, FREQUENCY_UNKNOWN

DATES = np.array(["2021-01-15", "2021-02-17", "2021-02-18", "2022-03-01"], dtype="datetime64[D]")


@pytest.mark.parametrize(
    "freq, labels, starts",
    [
        ("day", [0, 1, 2, 3], ["2021-01-15", "2021-02-17", "2021-02-18", "2022-03-01"]),
        ("date", [0, 1, 2, 3], ["2021-01-15", "2021-02-17", "2021-02-18", "2022-03-01"]),
        # the 15th of january 2021 was a friday, the 17th and the 18th of february a wednesday and a thursday
        ("week", [0, 1, 1, 2], ["2021-01-11", "2021-02-15", "2022-02-28"]),
        ("month", [0, 1, 1, 2], ["2021-01", "2021-02", "2022-03"]),
        ("quarter", [0, 0, 0, 1], ["2021-01", "2022-01"]),
        ("year", [0, 0, 0, 1], ["2021", "2022"]),
    ],
)
def test_label_periods(freq, labels, starts):
    """The labels by default; with ``return_uniques`` the same labels and the start of every period."""
    assert npg.label_periods(DATES, freq).tolist() == labels
    actual = npg.label_periods(DATES, freq, return_uniques=True)
    assert actual.labels.tolist() == labels
    assert actual.uniques.tolist() == [np.datetime64(start).item() for start in starts]


def test_label_periods_quarter_starts():
    dates = np.array(["2021-01-05", "2021-03-31", "2021-04-01", "2021-09-30", "2021-12-31"], dtype="datetime64[D]")
    actual = npg.label_periods(dates, "quarter", return_uniques=True)
    assert actual.labels.tolist() == [0, 0, 1, 2, 3]
    assert actual.uniques.astype(str).tolist() == ["2021-01", "2021-04", "2021-07", "2021-10"]


def test_label_periods_weeks_before_epoch():
    # the last day of 1969 was a wednesday
    dates = np.array(["1969-12-31", "1970-01-01", "1969-12-28"], dtype="datetime64[D]")
    actual = npg.label_periods(dates, "week", return_uniques=True)
    assert actual.uniques.astype(str).tolist() == ["1969-12-22", "1969-12-29"]


def test_label_periods_below_day():
    stamps = np.array(["2021-01-01T10:15:30", "2021-01-01T10:45:00"], dtype="datetime64[s]")
    assert npg.label_periods(stamps, "hour").tolist() == [0, 0]
    assert npg.label_periods(stamps, "minute").tolist() == [0, 1]
    assert npg.label_periods(stamps, "second").tolist() == [0, 1]


# by default a NaT is in no period: the label -1, and no start of a period, at every frequency
_NAT_IN_NO_PERIOD = [
    pytest.param("year", {}, [0, -1, 0, 1], ["2021", "2023"], id="year"),
    pytest.param("quarter", {}, [0, -1, 0, 1], ["2021-04", "2023-10"], id="quarter"),
    pytest.param("month", {}, [0, -1, 0, 1], ["2021-05", "2023-11"], id="month"),
    pytest.param("week", {}, [0, -1, 0, 1], ["2021-05-03", "2023-11-20"], id="week"),
    pytest.param("day", {}, [0, -1, 0, 1], ["2021-05-03", "2023-11-20"], id="day"),
    pytest.param("hour", {}, [0, -1, 0, 1], ["2021-05-03T00", "2023-11-20T00"], id="hour"),
]
# missing= of the caller replaces the default; a date is compared before the dates are cut to their periods, so a day
# of a month no row has takes no row of the month
_NAT_AND_A_DATE = [np.datetime64("NaT", "s"), np.datetime64("2023-11-20T00:00", "m")]
_A_DAY_NO_ROW_HAS = np.datetime64("2021-05-17")
_A_DATE_OF_PYTHON = datetime.date(2021, 5, 3)
# the starts of the months with the NaT a value of its own
_MONTHS_AND_NAT = ["2021-05", "2023-11", "NaT"]
_NAMED_BY_THE_CALLER = [
    pytest.param("month", {"missing": ()}, [0, 2, 0, 1], _MONTHS_AND_NAT, id="nothing"),
    pytest.param("month", {"missing": _A_DAY_NO_ROW_HAS}, [0, 2, 0, 1], _MONTHS_AND_NAT, id="a day no row has"),
    pytest.param("month", {"missing": np.datetime64("2021-05-03")}, [-1, 1, -1, 0], ["2023-11", "NaT"], id="a day"),
    pytest.param("month", {"missing": _NAT_AND_A_DATE}, [0, -1, 0, -1], ["2021-05"], id="NaT and a date"),
    # a date of python is the one of numpy
    pytest.param("month", {"missing": _A_DATE_OF_PYTHON}, [-1, 1, -1, 0], ["2023-11", "NaT"], id="a python date"),
]


@pytest.mark.parametrize(
    ("freq", "kwargs", "labels", "starts"),
    [*_NAT_IN_NO_PERIOD, *_NAMED_BY_THE_CALLER],
)
def test_label_periods_missing(freq, kwargs, labels, starts):
    dates = np.array(["2021-05-03", "NaT", "2021-05-03", "2023-11-20"], dtype="datetime64[D]")
    actual = npg.label_periods(dates, freq, return_uniques=True, **kwargs)
    assert actual.labels.tolist() == labels
    assert actual.uniques.astype(str).tolist() == starts


def test_label_periods_refuses_unknown_freq():
    with pytest.raises(
        ValueError, match=re.escape(FREQUENCY_UNKNOWN.partition("{known}")[0].format(freq="fortnight"))
    ) as refusal:
        npg.label_periods(DATES, "fortnight")
    # the frequencies it names are the ones it takes - the two it computes
    # itself among them
    for known in ("day", "month", "quarter", "week", "year"):
        assert known in str(refusal.value)


def test_label_periods_refuses_non_datetimes():
    with pytest.raises(ValueError, match=re.escape(DATETIMES_NOT_DATETIME.format(dtype=np.dtype(np.int64)))):
        npg.label_periods([1, 2, 3])


def test_label_periods_refuses_2d():
    with pytest.raises(ValueError, match=re.escape(DATETIMES_NOT_1D)):
        npg.label_periods(DATES.reshape(2, 2))
