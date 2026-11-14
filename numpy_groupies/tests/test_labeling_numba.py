"""The tests of the labelling of the numba backend: the labels by equality, without sorting."""

from __future__ import annotations

import numba as nb
import numpy as np

import numpy_groupies as npg
from numpy_groupies.labeling import to_labels as numpy_to_labels
from numpy_groupies.npg_numba.labeling import _column_codes, to_labels


class TestToLabels:
    """The labelling of the numba backend: by equality, without sorting."""

    def test_the_integers_are_labelled_by_their_value(self):
        result = to_labels([3, 1, 3, 2])
        assert result.labels.tolist() == [0, 1, 0, 2]
        assert result.labels.dtype == np.int64

    def test_the_labels_are_dense(self):
        result = to_labels([10, 20, 10, 30])
        assert sorted(set(result.labels.tolist())) == [0, 1, 2]

    def test_a_sorted_input_answers_as_np_unique(self):
        values = np.array([1, 1, 2, 3, 3, 3])
        assert to_labels(values).labels.tolist() == np.unique(values, return_inverse=True)[1].tolist()

    def test_the_equal_values_share_the_label(self):
        values = np.array([5, 3, 5, 3, 7])
        labels = to_labels(values).labels
        assert labels[0] == labels[2]
        assert labels[1] == labels[3]
        assert labels[0] != labels[1] != labels[4]

    def test_the_floats_are_labelled_by_their_bits(self):
        labels = to_labels([0.5, 0.7, 0.5]).labels
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_nans_share_one_label(self):
        labels = to_labels([1.0, np.nan, np.nan]).labels
        assert labels[1] == labels[2]
        assert labels[1] != labels[0]

    def test_the_zeros_share_their_label(self):
        labels = to_labels([0.0, -0.0, 1.0]).labels
        assert labels[0] == labels[1]

    def test_the_strings_are_labelled_by_their_pattern(self):
        labels = to_labels(np.array([b"ab", b"cd", b"ab"])).labels
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_unicode_is_labelled_by_its_pattern(self):
        labels = to_labels(np.array(["ab", "cd", "ab"])).labels
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_large_unsigned_values_stay_apart(self):
        values = np.array([2**63, 2**63 + 1, 2**63], dtype=np.uint64)
        labels = to_labels(values).labels
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_values_of_the_labels_come_back(self):
        values = np.array(["b", "a", "b", "c"])
        result = to_labels(values)
        assert result.uniques[result.labels].tolist() == values.tolist()

    def test_the_labels_are_the_ones_of_the_numpy_backend(self):
        rng = np.random.default_rng(0)
        for values in (
            rng.integers(0, 1000, size=1000),
            rng.random(1000),
            np.array([f"id{i % 50}" for i in range(1000)]),
        ):
            assert to_labels(values).labels.tolist() == numpy_to_labels(values).labels.tolist()

    def test_the_labels_are_group_labels(self):
        labels = to_labels(np.array(["a", "b", "a", "c"])).labels
        values = np.array([1.0, 2.0, 3.0, 4.0])
        sums = npg.aggregate(labels, values, func="sum")
        assert sorted(sums.tolist()) == [2.0, 4.0, 4.0]

    def test_the_table_grows(self):
        # more distinct values than the table holds at first: the table grows,
        # and the labels and the values of the labels stay right
        values = np.arange(100_000, dtype=np.int64)
        result = to_labels(values)
        assert result.labels.tolist() == list(range(100_000))
        assert result.uniques.tolist() == list(range(100_000))

    def test_the_table_grows_with_the_strings(self):
        values = np.array([f"id{i:06d}".encode() for i in range(50_000)], dtype="S8")
        result = to_labels(values)
        assert result.labels.tolist() == list(range(50_000))
        assert result.uniques.tolist() == list(values)

    def test_an_empty_array_labels_nothing(self):
        result = to_labels(np.array([], dtype=np.int64))
        assert result.labels.size == 0
        assert result.uniques.size == 0


class TestJitted:
    """The labelling from inside a jitted kernel."""

    @staticmethod
    @nb.njit
    def _label(values):
        result = to_labels(values)
        return result.labels, result.uniques

    def test_the_integers_are_labelled(self):
        labels, uniques = self._label(np.array([3, 1, 3, 2], dtype=np.int64))
        assert labels.tolist() == [0, 1, 0, 2]
        assert uniques.tolist() == [3, 1, 2]

    def test_the_floats_are_labelled(self):
        labels, uniques = self._label(np.array([1.0, np.nan, np.nan, 2.0]))
        assert labels.tolist() == [0, 1, 1, 2]
        assert uniques[0] == 1.0
        assert uniques[2] == 2.0

    def test_the_strings_are_labelled(self):
        labels, uniques = self._label(np.array(["ab", "cd", "ab"]))
        assert labels.tolist() == [0, 1, 0]
        assert uniques.tolist() == ["ab", "cd"]

    def test_the_bytes_are_labelled(self):
        labels, uniques = self._label(np.array([b"ab", b"cd", b"ab"]))
        assert labels.tolist() == [0, 1, 0]
        assert uniques.tolist() == [b"ab", b"cd"]

    def test_the_table_grows(self):
        values = np.arange(100_000, dtype=np.int64)
        labels, uniques = self._label(values)
        assert labels.tolist() == list(range(100_000))
        assert uniques.tolist() == list(range(100_000))

    def test_the_labels_are_the_ones_of_the_python_entry(self):
        values = np.array([5, 3, 5, 7])
        labels, _uniques = self._label(values)
        assert labels.tolist() == to_labels(values).labels.tolist()


class TestColumnCodes:
    """The codes of a column: positive, one per distinct value."""

    def test_the_codes_are_positive(self):
        codes, radix = _column_codes(np.array([5, 5, 7]))
        assert codes.tolist() == [1, 1, 2]
        assert radix == 3

    def test_the_radix_leaves_room_for_a_zero(self):
        _codes, radix = _column_codes(np.array([1.0, 2.0, 3.0]))
        assert radix == 4

    def test_the_zeros_share_their_code(self):
        codes, _radix = _column_codes(np.array([0.0, -0.0]))
        assert codes[0] == codes[1]

    def test_the_nans_share_their_code(self):
        codes, _radix = _column_codes(np.array([1.0, np.nan, np.nan]))
        assert codes[1] == codes[2]
        assert codes[0] != codes[1]

    def test_the_floats_keep_their_equality(self):
        codes, _radix = _column_codes(np.array([0.5, 0.7, 0.5]))
        assert codes[0] == codes[2]
        assert codes[0] != codes[1]

    def test_the_strings_are_labelled_by_their_pattern(self):
        codes, radix = _column_codes(np.array([b"ab", b"cd", b"ab"]))
        assert codes[0] == codes[2]
        assert codes[0] != codes[1]
        assert radix == 3
