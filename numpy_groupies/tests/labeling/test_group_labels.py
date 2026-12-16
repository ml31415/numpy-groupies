"""The labels of the group indices: the blocks, the gaps, the masks and the combinations.

``label_contiguous``, ``relabel_dense``, ``relabel_masked`` and
``combine_labels`` are public names of the package, documented with an example
each.  The examples are the specification here.
"""

from __future__ import annotations

import numpy as np
import pytest

import numpy_groupies as npg

GROUP_IDX = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])


def test_label_contiguous_mask():
    """Every block of true values gets a number of its own."""
    mask = np.array([False, True, True, False, False, True, False, False, False, True, True, True])
    np.testing.assert_array_equal(npg.label_contiguous(mask), [0, 1, 1, 0, 0, 2, 0, 0, 0, 3, 3, 3])


def test_label_contiguous_values():
    """Every block of equal values gets a number of its own."""
    values = np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2])
    np.testing.assert_array_equal(npg.label_contiguous(values), [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4])


def test_label_contiguous_empty():
    assert npg.label_contiguous(np.array([], dtype=bool)).tolist() == []


@pytest.mark.parametrize(
    "values, labels",
    [
        ([3, 1, 3, 2], [2, 0, 2, 1]),
        ([10, 20, 30], [0, 1, 2]),
        ([1.5, 0.5, 1.5], [1, 0, 1]),
        (GROUP_IDX, [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4]),
    ],
    ids=["unordered", "ordered", "floats", "a gap"],
)
def test_relabel_dense(values, labels):
    np.testing.assert_array_equal(npg.relabel_dense(values), labels)


def test_relabel_masked():
    """The groups the mask drops are taken out, and the rest close the gap."""
    keep_group = np.array([0, 1, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        npg.relabel_masked(GROUP_IDX, keep_group), [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4]
    )


def test_relabel_masked_keeps_group_0():
    """The first group cannot be removed - the mask drops it, the function keeps it.

    The group 0 is the one every other group is counted from, so it stays -
    and the mask of the caller is not changed by the call.
    """
    keep_group = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        npg.relabel_masked(GROUP_IDX, keep_group), [0, 1, 1, 1, 0, 0, 3, 0, 0, 0, 0, 0, 1, 3, 3]
    )
    np.testing.assert_array_equal(keep_group, [0, 0, 0, 1, 1, 1])


def test_relabel_masked_integer_mask():
    """A mask of the caller that is no boolean one is read as one."""
    np.testing.assert_array_equal(npg.relabel_masked(np.array([0, 1, 2]), np.array([1, 0, 1])), [0, 0, 1])


def test_combine_labels():
    assert npg.combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]]).tolist() == [0, 1, 2, 3]


def test_combine_labels_equal_combinations():
    combined = npg.combine_labels([[0, 0, 1], [5, 5, 7]])
    assert combined[0] == combined[1] != combined[2]


def test_combine_labels_sorts_columns():
    # the labels of the columns do not have to be dense, and one column is the column relabelled
    assert npg.combine_labels([[7, 7, 9], [1, 2, 1]]).tolist() == [0, 1, 2]
    assert npg.combine_labels([[30, 10, 20]]).tolist() == [2, 0, 1]


def test_combine_labels_not_dense():
    # two columns of two labels each are four ids, and two of them occur
    assert npg.combine_labels([[0, 1], [0, 1]]).tolist() == [0, 3]
    assert npg.relabel_dense(npg.combine_labels([[0, 1], [0, 1]])).tolist() == [0, 1]


@pytest.mark.parametrize(
    "call, error, words",
    [
        (lambda: npg.label_contiguous(np.zeros((2, 2), dtype=bool)), ValueError, "1d"),
        (lambda: npg.relabel_dense([[1, 2], [3, 4]]), ValueError, "1d"),
        (lambda: npg.combine_labels([[[0, 1]], [[0, 1]]]), ValueError, "1d"),
        (lambda: npg.combine_labels([[0, 1], [0]]), ValueError, "same lengths"),
        (lambda: npg.combine_labels([]), ValueError, "at least one"),
        # 2**64 combinations of 64 columns of two labels each (#357)
        (lambda: npg.combine_labels([[0, 1]] * 64), npg.OutOfRangeError, "do not fit into an int64"),
    ],
    ids=[
        "label_contiguous 2d",
        "relabel_dense 2d",
        "combine_labels 2d",
        "combine_labels lengths",
        "combine_labels empty",
        "combine_labels beyond int64",
    ],
)
def test_group_labels_refuse_bad_input(call, error, words):
    with pytest.raises(error, match=words) as refusal:
        call()
    assert refusal.type is error


def test_old_names():
    assert npg.label_contiguous_1d is npg.label_contiguous
    assert npg.relabel_groups_masked is npg.relabel_masked


def test_relabel_groups_unique_keeps_group_0():
    """The old name keeps its old answer: the group 0 stays, whether a value is in it or not."""
    np.testing.assert_array_equal(npg.relabel_groups_unique(GROUP_IDX), [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4])
    np.testing.assert_array_equal(npg.relabel_groups_unique(np.array([3, 1, 3])), [2, 1, 2])
    np.testing.assert_array_equal(npg.relabel_dense(np.array([3, 1, 3])), [1, 0, 1])
