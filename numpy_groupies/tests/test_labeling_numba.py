"""The tests of the labelling of the numba backend: the labels by equality, without sorting."""

from __future__ import annotations

import numpy as np

import numpy_groupies as npg
from numpy_groupies.npg_numba.labeling import _column_codes, label_ids


class TestLabelIds:
    """The labelling of the numba backend: by equality, without sorting."""

    def test_the_integers_are_labelled_by_their_value(self):
        labels = label_ids([3, 1, 3, 2])
        assert labels.tolist() == [0, 1, 0, 2]
        assert labels.dtype == np.int64

    def test_the_labels_are_dense(self):
        labels = label_ids([10, 20, 10, 30])
        assert sorted(set(labels.tolist())) == [0, 1, 2]

    def test_a_sorted_input_answers_as_np_unique(self):
        values = np.array([1, 1, 2, 3, 3, 3])
        assert label_ids(values).tolist() == np.unique(values, return_inverse=True)[1].tolist()

    def test_the_equal_values_share_the_label(self):
        values = np.array([5, 3, 5, 3, 7])
        labels = label_ids(values)
        assert labels[0] == labels[2]
        assert labels[1] == labels[3]
        assert labels[0] != labels[1] != labels[4]

    def test_the_floats_are_labelled_by_their_bits(self):
        labels = label_ids([0.5, 0.7, 0.5])
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_nans_share_one_label(self):
        labels = label_ids([1.0, np.nan, np.nan])
        assert labels[1] == labels[2]
        assert labels[1] != labels[0]

    def test_the_strings_are_labelled_by_their_pattern(self):
        labels = label_ids(np.array([b"ab", b"cd", b"ab"]))
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_unicode_is_labelled_by_its_pattern(self):
        labels = label_ids(np.array(["ab", "cd", "ab"]))
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_large_unsigned_values_stay_apart(self):
        values = np.array([2**63, 2**63 + 1, 2**63], dtype=np.uint64)
        labels = label_ids(values)
        assert labels[0] == labels[2]
        assert labels[0] != labels[1]

    def test_the_labels_are_group_labels(self):
        labels = label_ids(np.array(["a", "b", "a", "c"]))
        values = np.array([1.0, 2.0, 3.0, 4.0])
        sums = npg.aggregate(labels, values, func="sum")
        assert sorted(sums.tolist()) == [2.0, 4.0, 4.0]

    def test_an_empty_array_labels_nothing(self):
        labels = label_ids(np.array([], dtype=np.int64))
        assert labels.size == 0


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
