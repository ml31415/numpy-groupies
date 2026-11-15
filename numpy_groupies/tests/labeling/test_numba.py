"""The tests of the labelling of the numba backend: the labels by equality, without sorting."""

from __future__ import annotations

import numpy as np

import numpy_groupies as npg
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.labeling import _column_codes, to_labels
from numpy_groupies.npg_numpy.labeling import to_labels as numpy_to_labels


@njit_stable
def _label_in_jitted_code(values, sort=False):
    """The labelling from inside a jitted kernel."""
    result = to_labels(values, sort=sort)
    return result.labels, result.uniques


# ---------------------------------------------------------------------------
# to_labels


def test_to_labels_labels_the_integers_by_their_value():
    result = to_labels([3, 1, 3, 2])
    assert result.labels.tolist() == [0, 1, 0, 2]
    assert result.labels.dtype == np.int64


def test_to_labels_makes_the_labels_dense():
    result = to_labels([10, 20, 10, 30])
    assert sorted(set(result.labels.tolist())) == [0, 1, 2]


def test_to_labels_answers_as_np_unique_for_a_sorted_input():
    values = np.array([1, 1, 2, 3, 3, 3])
    assert to_labels(values).labels.tolist() == np.unique(values, return_inverse=True)[1].tolist()


def test_to_labels_gives_the_equal_values_one_label():
    values = np.array([5, 3, 5, 3, 7])
    labels = to_labels(values).labels
    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1] != labels[4]


def test_to_labels_labels_the_floats_by_their_bits():
    labels = to_labels([0.5, 0.7, 0.5]).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_gives_the_nans_one_label():
    labels = to_labels([1.0, np.nan, np.nan]).labels
    assert labels[1] == labels[2]
    assert labels[1] != labels[0]


def test_to_labels_gives_the_zeros_one_label():
    labels = to_labels([0.0, -0.0, 1.0]).labels
    assert labels[0] == labels[1]


def test_to_labels_labels_the_strings_by_their_pattern():
    labels = to_labels(np.array([b"ab", b"cd", b"ab"])).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_labels_the_unicode_by_its_pattern():
    labels = to_labels(np.array(["ab", "cd", "ab"])).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_keeps_the_large_unsigned_values_apart():
    values = np.array([2**63, 2**63 + 1, 2**63], dtype=np.uint64)
    labels = to_labels(values).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_gives_the_values_of_the_labels_back():
    values = np.array(["b", "a", "b", "c"])
    result = to_labels(values)
    assert result.uniques[result.labels].tolist() == values.tolist()


def test_to_labels_asks_for_the_sorted_order():
    result = to_labels([3, 1, 3, 2], sort=True)
    assert result.labels.tolist() == [2, 0, 2, 1]
    assert result.uniques.tolist() == [1, 2, 3]


def test_to_labels_answers_the_labels_of_the_numpy_backend():
    rng = np.random.default_rng(0)
    for values in (
        rng.integers(0, 1000, size=1000),
        rng.random(1000),
        np.array([f"id{i % 50}" for i in range(1000)]),
    ):
        assert to_labels(values).labels.tolist() == numpy_to_labels(values).labels.tolist()


def test_the_labels_are_group_labels():
    labels = to_labels(np.array(["a", "b", "a", "c"])).labels
    values = np.array([1.0, 2.0, 3.0, 4.0])
    sums = npg.aggregate(labels, values, func="sum")
    assert sorted(sums.tolist()) == [2.0, 4.0, 4.0]


def test_to_labels_of_an_empty_array_labels_nothing():
    result = to_labels(np.array([], dtype=np.int64))
    assert result.labels.size == 0
    assert result.uniques.size == 0


def test_the_table_grows_with_the_values():
    # more distinct values than the table holds at first: the table grows,
    # and the labels and the values of the labels stay right
    values = np.arange(100_000, dtype=np.int64)
    result = to_labels(values)
    assert result.labels.tolist() == list(range(100_000))
    assert result.uniques.tolist() == list(range(100_000))


def test_the_table_grows_with_the_strings():
    values = np.array([f"id{i:06d}".encode() for i in range(50_000)], dtype="S8")
    result = to_labels(values)
    assert result.labels.tolist() == list(range(50_000))
    assert result.uniques.tolist() == list(values)


# ---------------------------------------------------------------------------
# the labelling from inside a jitted kernel


def test_the_jitted_code_labels_the_integers():
    labels, uniques = _label_in_jitted_code(np.array([3, 1, 3, 2], dtype=np.int64))
    assert labels.tolist() == [0, 1, 0, 2]
    assert uniques.tolist() == [3, 1, 2]


def test_the_jitted_code_labels_the_floats():
    labels, uniques = _label_in_jitted_code(np.array([1.0, np.nan, np.nan, 2.0]))
    assert labels.tolist() == [0, 1, 1, 2]
    assert uniques[0] == 1.0
    assert uniques[2] == 2.0


def test_the_jitted_code_labels_the_strings():
    labels, uniques = _label_in_jitted_code(np.array(["ab", "cd", "ab"]))
    assert labels.tolist() == [0, 1, 0]
    assert uniques.tolist() == ["ab", "cd"]


def test_the_jitted_code_labels_the_bytes():
    labels, uniques = _label_in_jitted_code(np.array([b"ab", b"cd", b"ab"]))
    assert labels.tolist() == [0, 1, 0]
    assert uniques.tolist() == [b"ab", b"cd"]


def test_the_jitted_code_asks_for_the_sorted_order():
    labels, uniques = _label_in_jitted_code(np.array([3, 1, 3, 2], dtype=np.int64), True)
    assert labels.tolist() == [2, 0, 2, 1]
    assert uniques.tolist() == [1, 2, 3]


def test_the_jitted_code_answers_the_labels_of_the_python_entry():
    values = np.array([5, 3, 5, 7])
    labels, _uniques = _label_in_jitted_code(values)
    assert labels.tolist() == to_labels(values).labels.tolist()


def test_the_table_grows_in_the_jitted_code():
    values = np.arange(100_000, dtype=np.int64)
    labels, uniques = _label_in_jitted_code(values)
    assert labels.tolist() == list(range(100_000))
    assert uniques.tolist() == list(range(100_000))


# ---------------------------------------------------------------------------
# the codes of a column


def test_the_codes_of_a_column_are_positive():
    codes, radix = _column_codes(np.array([5, 5, 7]))
    assert codes.tolist() == [1, 1, 2]
    assert radix == 3


def test_the_radix_leaves_room_for_a_zero():
    _codes, radix = _column_codes(np.array([1.0, 2.0, 3.0]))
    assert radix == 4


def test_the_codes_give_the_zeros_one_code():
    codes, _radix = _column_codes(np.array([0.0, -0.0]))
    assert codes[0] == codes[1]


def test_the_codes_give_the_nans_one_code():
    codes, _radix = _column_codes(np.array([1.0, np.nan, np.nan]))
    assert codes[1] == codes[2]
    assert codes[0] != codes[1]


def test_the_codes_keep_the_equality_of_the_floats():
    codes, _radix = _column_codes(np.array([0.5, 0.7, 0.5]))
    assert codes[0] == codes[2]
    assert codes[0] != codes[1]


def test_the_codes_label_the_strings_by_their_pattern():
    codes, radix = _column_codes(np.array([b"ab", b"cd", b"ab"]))
    assert codes[0] == codes[2]
    assert codes[0] != codes[1]
    assert radix == 3
