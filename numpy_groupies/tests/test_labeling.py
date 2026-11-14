"""The tests of the labelling: the labels of the values, of the strata and of the datetimes.

The labelling of the group indices - the runs, the dense relabelling and the
masked one - is part of it: those names are exported by ``numpy_groupies``.
"""

from __future__ import annotations

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.labeling import (
    combine_labels,
    factorize,
    label_periods,
    relabel_dense,
    to_labels,
)


class TestToLabels:
    def test_strings_get_a_label_each(self):
        result = to_labels(["b", "a", "b"])
        # the labels count in the order of the first appearance, as pandas does
        assert result.labels.tolist() == [0, 1, 0]
        # the values of the labels follow the labels: the order of the first appearance
        assert result.uniques.tolist() == ["b", "a"]

    def test_the_sorted_order_is_asked_for(self):
        result = to_labels(["b", "a", "b"], sort=True)
        assert result.labels.tolist() == [1, 0, 1]
        assert result.uniques.tolist() == ["a", "b"]

    def test_the_labels_of_pandas_are_the_same(self):
        pd = pytest.importorskip("pandas")
        values = pd.Series(["b", "a", "b", "c"])
        codes, uniques = pd.factorize(values)
        result = factorize(values)
        assert result.labels.tolist() == codes.tolist()
        assert result.uniques.tolist() == list(uniques)

    def test_the_values_come_back(self):
        values = np.array(["x", "y", "x", "z"])
        result = to_labels(values)
        assert result.uniques[result.labels].tolist() == values.tolist()

    def test_factorize_is_the_same_function(self):
        values = ["b", "a", "b"]
        assert factorize(values).labels.tolist() == to_labels(values).labels.tolist()
        assert factorize(values).uniques.tolist() == to_labels(values).uniques.tolist()

    def test_the_inverse_gives_the_values_back(self):
        result = to_labels(["b", "a", "b"])
        assert result.inverse().tolist() == ["b", "a"]
        assert result.inverse([1, 0, 1]).tolist() == ["a", "b", "a"]

    def test_floats_are_labelled_by_their_value(self):
        result = to_labels([0.7, 0.5, 0.7])
        assert result.labels.tolist() == [0, 1, 0]
        assert result.uniques.tolist() == [0.7, 0.5]

    def test_the_nans_share_one_label(self):
        result = to_labels([1.0, np.nan, np.nan])
        assert result.labels.tolist() == [0, 1, 1]

    def test_an_empty_array_labels_nothing(self):
        result = to_labels([])
        assert result.labels.size == 0
        assert result.uniques.size == 0

    def test_a_2d_array_is_refused(self):
        with pytest.raises(ValueError, match="1d"):
            factorize([[1, 2], [3, 4]])

    def test_the_labels_are_group_labels(self):
        result = to_labels(["a", "b", "a", "c"])
        values = np.array([1.0, 2.0, 3.0, 4.0])
        sums = npg.aggregate(result.labels, values, func="sum")
        # the labels count in the order of the first appearance
        assert sums.tolist() == [4.0, 2.0, 4.0]
        assert result.uniques.tolist() == ["a", "b", "c"]


class TestRelabelDense:
    def test_the_labels_become_dense(self):
        assert relabel_dense([3, 1, 3, 2]).tolist() == [2, 0, 2, 1]

    def test_the_order_is_ascending(self):
        assert relabel_dense([10, 20, 30]).tolist() == [0, 1, 2]

    def test_floats_are_relabelled_by_their_value(self):
        assert relabel_dense([1.5, 0.5, 1.5]).tolist() == [1, 0, 1]

    def test_a_2d_array_is_refused(self):
        with pytest.raises(ValueError, match="1d"):
            relabel_dense([[1, 2], [3, 4]])


class TestCombineLabels:
    def test_the_combinations_get_an_id_each(self):
        combined = combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
        assert combined.tolist() == [0, 1, 2, 3]

    def test_the_equal_combinations_share_the_id(self):
        combined = combine_labels([[0, 0, 1], [5, 5, 7]])
        assert combined[0] == combined[1]
        assert combined[0] != combined[2]

    def test_the_labels_are_factorized_first(self):
        # the labels of the columns do not have to be dense
        combined = combine_labels([[7, 7, 9], [1, 2, 1]])
        assert combined.tolist() == [0, 1, 2]

    def test_one_column_is_the_labels_themselves(self):
        assert combine_labels([[0, 1, 2]]).tolist() == [0, 1, 2]

    def test_the_lengths_must_match(self):
        with pytest.raises(ValueError, match="same lengths"):
            combine_labels([[0, 1], [0]])

    def test_no_column_is_refused(self):
        with pytest.raises(ValueError, match="at least one"):
            combine_labels([])

    def test_the_ids_are_dense(self):
        combined = combine_labels([[0, 0, 0], [1, 2, 1]])
        assert sorted(set(combined.tolist())) == [0, 1]


class TestLabelDatetime:
    dates = np.array(["2021-01-15", "2021-02-17", "2021-02-18", "2022-03-01"], dtype="datetime64[D]")

    def test_the_days_are_their_own(self):
        result = label_periods(self.dates, "day")
        assert result.labels.tolist() == [0, 1, 2, 3]
        assert result.uniques.tolist() == [
            np.datetime64("2021-01-15"),
            np.datetime64("2021-02-17"),
            np.datetime64("2021-02-18"),
            np.datetime64("2022-03-01"),
        ]

    def test_the_months_are_their_own(self):
        result = label_periods(self.dates, "month")
        assert result.labels.tolist() == [0, 1, 1, 2]
        assert result.uniques.tolist() == [
            np.datetime64("2021-01"),
            np.datetime64("2021-02"),
            np.datetime64("2022-03"),
        ]

    def test_the_years_are_their_own(self):
        result = label_periods(self.dates, "year")
        assert result.labels.tolist() == [0, 0, 0, 1]
        assert result.uniques.tolist() == [np.datetime64("2021"), np.datetime64("2022")]

    def test_the_quarters_start_in_january(self):
        dates = np.array(["2021-01-05", "2021-02-05", "2021-04-05", "2021-07-05"], dtype="datetime64[D]")
        result = label_periods(dates, "quarter")
        assert result.labels.tolist() == [0, 0, 1, 2]
        assert result.uniques.tolist() == [
            np.datetime64("2021-01"),
            np.datetime64("2021-04"),
            np.datetime64("2021-07"),
        ]

    def test_the_weeks_start_on_the_monday(self):
        dates = np.array(["2021-01-04", "2021-01-05", "2021-01-11"], dtype="datetime64[D]")  # mon, tue, mon
        result = label_periods(dates, "week")
        assert result.labels.tolist() == [0, 0, 1]
        assert result.uniques.tolist() == [np.datetime64("2021-01-04"), np.datetime64("2021-01-11")]

    def test_the_hours_and_the_smaller_ones(self):
        stamps = np.array(["2021-01-01T10:15:30", "2021-01-01T10:45:00"], dtype="datetime64[s]")
        assert label_periods(stamps, "hour").labels.tolist() == [0, 0]
        assert label_periods(stamps, "minute").labels.tolist() == [0, 1]
        assert label_periods(stamps, "second").labels.tolist() == [0, 1]

    def test_date_is_an_alias_of_day(self):
        assert label_periods(self.dates, "date").labels.tolist() == label_periods(self.dates, "day").labels.tolist()

    def test_an_unknown_frequency_is_refused(self):
        with pytest.raises(ValueError, match="unknown frequency"):
            label_periods(self.dates, "fortnight")

    def test_a_non_datetime_is_refused(self):
        with pytest.raises(ValueError, match="datetime dtype"):
            label_periods([1, 2, 3])

    def test_a_2d_array_is_refused(self):
        with pytest.raises(ValueError, match="1d"):
            label_periods(self.dates.reshape(2, 2))


def test_label_contiguous_numbers_blocks_of_mask():
    """Every block of true values gets a number of its own."""
    mask = np.array([False, True, True, False, False, True, False, False, False, True, True, True])
    np.testing.assert_array_equal(npg.label_contiguous(mask), [0, 1, 1, 0, 0, 2, 0, 0, 0, 3, 3, 3])


def test_label_contiguous_numbers_blocks_of_values():
    """Every block of equal values gets a number of its own."""
    values = np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2])
    np.testing.assert_array_equal(npg.label_contiguous(values), [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4])


def test_label_contiguous_refuses_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d"):
        npg.label_contiguous(np.zeros((2, 2), dtype=bool))


def test_relabel_dense_fills_gaps():
    """The groups that are named are numbered without a gap."""
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    np.testing.assert_array_equal(
        npg.relabel_dense(group_idx),
        [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4],
    )


def test_relabel_masked_removes_groups_of_mask():
    """The groups the mask drops are taken out, and the rest close the gap."""
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    keep_group = np.array([0, 1, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        npg.relabel_masked(group_idx, keep_group),
        [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4],
    )


def test_relabel_masked_keeps_first_group():
    """The first group cannot be removed - the mask drops it, the function keeps it.

    The mask of the caller asks for the group 0 to be gone, and the answer
    keeps it: the group 0 is the one every other group is counted from, so
    it stays - and the labels that name it stay the same.
    """
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    keep_group = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        npg.relabel_masked(group_idx, keep_group),
        [0, 1, 1, 1, 0, 0, 3, 0, 0, 0, 0, 0, 1, 3, 3],
    )
    # the mask of the caller is not changed by the call
    np.testing.assert_array_equal(keep_group, [0, 0, 0, 1, 1, 1])


def test_relabel_masked_takes_integer_mask():
    """A mask of the caller that is no boolean one is read as one."""
    group_idx = np.array([0, 1, 2])
    np.testing.assert_array_equal(npg.relabel_masked(group_idx, np.array([1, 0, 1])), [0, 0, 1])
