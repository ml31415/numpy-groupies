"""The tests of the labelling of numpy: the labels of the values and the strata.

The labelling of the group indices - the runs, the dense relabelling and the
masked one - is part of it: those names are exported by ``numpy_groupies``.
"""

from __future__ import annotations

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.npg_numpy.labeling import (
    combine_labels,
    factorize,
    label_periods,
    relabel_dense,
    to_labels,
)

# ---------------------------------------------------------------------------
# to_labels


def test_to_labels_gives_every_string_a_label():
    result = to_labels(["b", "a", "b"])
    # the labels count in the order of the first appearance, as pandas does
    assert result.labels.tolist() == [0, 1, 0]
    # the values of the labels follow the labels: the order of the first appearance
    assert result.uniques.tolist() == ["b", "a"]


def test_to_labels_asks_for_the_sorted_order():
    result = to_labels(["b", "a", "b"], sort=True)
    assert result.labels.tolist() == [1, 0, 1]
    assert result.uniques.tolist() == ["a", "b"]


def test_to_labels_answers_the_labels_of_pandas():
    pd = pytest.importorskip("pandas")
    values = pd.Series(["b", "a", "b", "c"])
    codes, uniques = pd.factorize(values)
    result = factorize(values)
    assert result.labels.tolist() == codes.tolist()
    assert result.uniques.tolist() == list(uniques)


def test_to_labels_gives_the_values_back():
    values = np.array(["x", "y", "x", "z"])
    result = to_labels(values)
    assert result.uniques[result.labels].tolist() == values.tolist()


def test_factorize_is_the_same_function():
    values = ["b", "a", "b"]
    assert factorize(values).labels.tolist() == to_labels(values).labels.tolist()
    assert factorize(values).uniques.tolist() == to_labels(values).uniques.tolist()


def test_to_labels_undoes_the_labelling():
    result = to_labels(["b", "a", "b"])
    assert result.inverse().tolist() == ["b", "a"]
    assert result.inverse([1, 0, 1]).tolist() == ["a", "b", "a"]


def test_to_labels_labels_the_floats_by_their_value():
    result = to_labels([0.7, 0.5, 0.7])
    assert result.labels.tolist() == [0, 1, 0]
    assert result.uniques.tolist() == [0.7, 0.5]


def test_to_labels_gives_the_nans_one_label():
    result = to_labels([1.0, np.nan, np.nan])
    assert result.labels.tolist() == [0, 1, 1]


def test_to_labels_counts_the_complex_nan_where_it_appears_first():
    # the nans of a complex column sort by their parts, and the smallest of them is not the first
    values = np.array([complex(np.nan, 9), 1 + 1j, complex(np.nan, 0), 1 + 1j, complex(2, np.nan)])
    result = to_labels(values)
    assert result.labels.tolist() == [0, 1, 0, 1, 0]
    assert np.isnan(result.uniques[0]) and result.uniques[0].imag == 9
    assert to_labels(values, sort=True).labels.tolist() == [1, 0, 1, 0, 1]


def test_to_labels_hashes_the_objects():
    # the values need not compare - a None among strings - and a missing value is told by its identity
    values = np.array(["b", None, "a", None, np.nan, 1, 1.0, np.nan], dtype=object)
    result = to_labels(values)
    assert result.labels.tolist() == [0, 1, 2, 1, 3, 4, 4, 3]
    assert result.uniques.tolist()[:3] == ["b", None, "a"]


def test_to_labels_sorts_the_objects_that_compare():
    result = to_labels(np.array(["b", "a", "b", "c"], dtype=object), sort=True)
    assert result.labels.tolist() == [1, 0, 1, 2]
    assert result.uniques.tolist() == ["a", "b", "c"]


def test_to_labels_refuses_the_objects_without_a_hash():
    with pytest.raises(TypeError, match="unhashable"):
        to_labels(np.array([[1], "a"], dtype=object))


def test_to_labels_of_an_empty_array_labels_nothing():
    result = to_labels([])
    assert result.labels.size == 0
    assert result.uniques.size == 0


def test_to_labels_refuses_an_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d"):
        to_labels([[1, 2], [3, 4]])


def test_the_labels_are_group_labels():
    result = to_labels(["a", "b", "a", "c"])
    values = np.array([1.0, 2.0, 3.0, 4.0])
    sums = npg.aggregate(result.labels, values, func="sum")
    # the labels count in the order of the first appearance
    assert sums.tolist() == [4.0, 2.0, 4.0]
    assert result.uniques.tolist() == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# relabel_dense


def test_relabel_dense_makes_the_labels_dense():
    assert relabel_dense([3, 1, 3, 2]).tolist() == [2, 0, 2, 1]


def test_relabel_dense_orders_by_the_value():
    assert relabel_dense([10, 20, 30]).tolist() == [0, 1, 2]


def test_relabel_dense_takes_the_floats_by_their_value():
    assert relabel_dense([1.5, 0.5, 1.5]).tolist() == [1, 0, 1]


def test_relabel_dense_refuses_an_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d"):
        relabel_dense([[1, 2], [3, 4]])


# ---------------------------------------------------------------------------
# combine_labels


def test_combine_labels_gives_every_combination_an_id():
    combined = combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
    assert combined.tolist() == [0, 1, 2, 3]


def test_combine_labels_gives_the_equal_combinations_one_id():
    combined = combine_labels([[0, 0, 1], [5, 5, 7]])
    assert combined[0] == combined[1]
    assert combined[0] != combined[2]


def test_combine_labels_factorizes_the_columns_first():
    # the labels of the columns do not have to be dense
    combined = combine_labels([[7, 7, 9], [1, 2, 1]])
    assert combined.tolist() == [0, 1, 2]


def test_combine_labels_takes_one_column_as_it_is():
    assert combine_labels([[0, 1, 2]]).tolist() == [0, 1, 2]


def test_combine_labels_refuses_lengths_that_differ():
    with pytest.raises(ValueError, match="same lengths"):
        combine_labels([[0, 1], [0]])


def test_combine_labels_refuses_no_column():
    with pytest.raises(ValueError, match="at least one"):
        combine_labels([])


def test_combine_labels_leaves_the_ids_of_the_absent_combinations_unused():
    # two columns of two labels each are four ids, and two of them occur
    assert combine_labels([[0, 1], [0, 1]]).tolist() == [0, 3]
    assert relabel_dense(combine_labels([[0, 1], [0, 1]])).tolist() == [0, 1]


# ---------------------------------------------------------------------------
# label_periods


DATES = np.array(["2021-01-15", "2021-02-17", "2021-02-18", "2022-03-01"], dtype="datetime64[D]")


def test_label_periods_gives_every_day_a_label():
    result = label_periods(DATES, "day")
    assert result.labels.tolist() == [0, 1, 2, 3]
    assert result.uniques.tolist() == [
        np.datetime64("2021-01-15"),
        np.datetime64("2021-02-17"),
        np.datetime64("2021-02-18"),
        np.datetime64("2022-03-01"),
    ]


def test_label_periods_gives_every_month_a_label():
    result = label_periods(DATES, "month")
    assert result.labels.tolist() == [0, 1, 1, 2]
    assert result.uniques.tolist() == [
        np.datetime64("2021-01"),
        np.datetime64("2021-02"),
        np.datetime64("2022-03"),
    ]


def test_label_periods_gives_every_year_a_label():
    result = label_periods(DATES, "year")
    assert result.labels.tolist() == [0, 0, 0, 1]
    assert result.uniques.tolist() == [np.datetime64("2021"), np.datetime64("2022")]


def test_label_periods_starts_the_quarters_in_january():
    dates = np.array(["2021-01-05", "2021-02-05", "2021-04-05", "2021-07-05"], dtype="datetime64[D]")
    result = label_periods(dates, "quarter")
    assert result.labels.tolist() == [0, 0, 1, 2]
    assert result.uniques.tolist() == [
        np.datetime64("2021-01"),
        np.datetime64("2021-04"),
        np.datetime64("2021-07"),
    ]


def test_label_periods_starts_the_weeks_on_the_monday():
    dates = np.array(["2021-01-04", "2021-01-05", "2021-01-11"], dtype="datetime64[D]")  # mon, tue, mon
    result = label_periods(dates, "week")
    assert result.labels.tolist() == [0, 0, 1]
    assert result.uniques.tolist() == [np.datetime64("2021-01-04"), np.datetime64("2021-01-11")]


def test_label_periods_answers_the_hours_and_the_smaller_ones():
    stamps = np.array(["2021-01-01T10:15:30", "2021-01-01T10:45:00"], dtype="datetime64[s]")
    assert label_periods(stamps, "hour").labels.tolist() == [0, 0]
    assert label_periods(stamps, "minute").labels.tolist() == [0, 1]
    assert label_periods(stamps, "second").labels.tolist() == [0, 1]


def test_label_periods_takes_date_as_an_alias_of_day():
    assert label_periods(DATES, "date").labels.tolist() == label_periods(DATES, "day").labels.tolist()


def test_label_periods_refuses_an_unknown_frequency():
    with pytest.raises(ValueError, match="unknown frequency"):
        label_periods(DATES, "fortnight")


@pytest.mark.parametrize("freq", ["year", "quarter", "month", "week", "day", "hour"])
def test_label_periods_keeps_the_nat_out_of_the_periods(freq):
    dates = np.array(["2021-05-03", "NaT", "2021-05-03", "2023-11-20"], dtype="datetime64[D]")
    result = label_periods(dates, freq)
    assert result.labels.tolist() == [0, 2, 0, 1]
    assert np.isnat(result.uniques).tolist() == [False, False, True]


def test_label_periods_starts_the_weeks_before_the_epoch_on_the_monday():
    # the last day of 1969 was a wednesday
    dates = np.array(["1969-12-31", "1970-01-01"], dtype="datetime64[D]")
    assert label_periods(dates, "week").uniques.tolist() == [np.datetime64("1969-12-29").item()]


def test_label_periods_refuses_values_that_are_no_datetimes():
    with pytest.raises(ValueError, match="datetime dtype"):
        label_periods([1, 2, 3])


def test_label_periods_refuses_an_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d"):
        label_periods(DATES.reshape(2, 2))


# ---------------------------------------------------------------------------
# the labelling of the group indices


def test_label_contiguous_numbers_the_blocks_of_a_mask():
    """Every block of true values gets a number of its own."""
    mask = np.array([False, True, True, False, False, True, False, False, False, True, True, True])
    np.testing.assert_array_equal(npg.label_contiguous(mask), [0, 1, 1, 0, 0, 2, 0, 0, 0, 3, 3, 3])


def test_label_contiguous_numbers_the_blocks_of_values():
    """Every block of equal values gets a number of its own."""
    values = np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2])
    np.testing.assert_array_equal(npg.label_contiguous(values), [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4])


def test_label_contiguous_refuses_an_array_of_more_than_one_dimension():
    with pytest.raises(ValueError, match="1d"):
        npg.label_contiguous(np.zeros((2, 2), dtype=bool))


def test_relabel_dense_fills_the_gaps():
    """The groups that are named are numbered without a gap."""
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    np.testing.assert_array_equal(
        npg.relabel_dense(group_idx),
        [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4],
    )


def test_relabel_masked_removes_the_groups_of_the_mask():
    """The groups the mask drops are taken out, and the rest close the gap."""
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    keep_group = np.array([0, 1, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        npg.relabel_masked(group_idx, keep_group),
        [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4],
    )


def test_relabel_masked_keeps_the_first_group():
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


def test_relabel_masked_takes_an_integer_mask():
    """A mask of the caller that is no boolean one is read as one."""
    group_idx = np.array([0, 1, 2])
    np.testing.assert_array_equal(npg.relabel_masked(group_idx, np.array([1, 0, 1])), [0, 0, 1])


# ---------------------------------------------------------------------------
# the names the functions had before


def test_the_old_names_are_the_functions():
    assert npg.label_contiguous_1d is npg.label_contiguous
    assert npg.relabel_groups_masked is npg.relabel_masked


def test_relabel_groups_unique_keeps_the_group_0():
    """The old name keeps its old answer: the group 0 stays, whether a value is in it or not."""
    group_idx = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])
    np.testing.assert_array_equal(npg.relabel_groups_unique(group_idx), [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4])
    np.testing.assert_array_equal(npg.relabel_groups_unique(np.array([3, 1, 3])), [2, 1, 2])
    np.testing.assert_array_equal(npg.relabel_dense(np.array([3, 1, 3])), [1, 0, 1])
