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


@pytest.mark.parametrize(
    "values, labels",
    [
        # every block of true values gets a number of its own
        (
            np.array([False, True, True, False, False, True, False, False, False, True, True, True]),
            [0, 1, 1, 0, 0, 2, 0, 0, 0, 3, 3, 3],
        ),
        # every block of equal values gets a number of its own
        (np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2]), [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4]),
        (np.array([], dtype=bool), []),
    ],
    ids=["mask", "values", "empty"],
)
def test_label_contiguous(values, labels):
    np.testing.assert_array_equal(npg.label_contiguous(values), labels)


@pytest.mark.parametrize(
    "values, labels",
    [
        ([3, 1, 3, 2], [2, 0, 2, 1]),
        ([10, 20, 30], [0, 1, 2]),
        ([1.5, 0.5, 1.5], [1, 0, 1]),
        (GROUP_IDX, [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4]),
        ([0, 3], [0, 1]),
    ],
    ids=["unordered", "ordered", "floats", "a gap", "ids of combine_labels"],
)
def test_relabel_dense(values, labels):
    np.testing.assert_array_equal(npg.relabel_dense(values), labels)


@pytest.mark.parametrize(
    ("group_idx", "keep_group", "labels"),
    [
        # the groups the mask drops are taken out, and the rest close the gap
        (GROUP_IDX, [0, 1, 0, 1, 1, 1], [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4]),
        # the group 0 is the one every other group is counted from: the mask
        # drops it, the function keeps it
        (GROUP_IDX, [0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 0, 0, 3, 0, 0, 0, 0, 0, 1, 3, 3]),
        # a mask that is no boolean one is read as one
        (np.array([0, 1, 2]), np.array([1, 0, 1]), [0, 0, 1]),
    ],
    ids=["gap closed", "group 0 kept", "integer mask"],
)
def test_relabel_masked(group_idx, keep_group, labels):
    keep_group = np.array(keep_group, dtype=bool) if isinstance(keep_group, list) else keep_group
    mask = keep_group.copy()
    np.testing.assert_array_equal(npg.relabel_masked(group_idx, keep_group), labels)
    # the mask of the caller is not changed by the call
    np.testing.assert_array_equal(keep_group, mask)


@pytest.mark.parametrize(
    ("columns", "labels"),
    [
        ([[0, 0, 1, 1], [0, 1, 0, 1]], [0, 1, 2, 3]),
        # equal combinations share an id
        ([[0, 0, 1], [5, 5, 7]], [0, 0, 3]),
        # the labels of the columns do not have to be dense, and one column is
        # the column relabelled
        ([[7, 7, 9], [1, 2, 1]], [0, 1, 2]),
        ([[30, 10, 20]], [2, 0, 1]),
        # two columns of two labels each are four ids, and two of them occur
        ([[0, 1], [0, 1]], [0, 3]),
    ],
    ids=["all combinations", "equal combinations", "not dense", "one column", "ids not dense"],
)
def test_combine_labels(columns, labels):
    assert npg.combine_labels(columns).tolist() == labels


@pytest.mark.parametrize(
    "call, error, words",
    [
        (lambda: npg.label_contiguous(np.zeros((2, 2), dtype=bool)), ValueError, "1d"),
        (lambda: npg.relabel_dense([[1, 2], [3, 4]]), ValueError, "1d"),
        (lambda: npg.combine_labels([[[0, 1]], [[0, 1]]]), ValueError, "1d"),
        (lambda: npg.combine_labels([[0, 1], [0]]), ValueError, "same lengths"),
        (lambda: npg.combine_labels([]), ValueError, "at least one"),
        # 2**64 combinations of 64 columns of two labels each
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
