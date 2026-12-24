"""The labels of the group indices: the gaps and the combinations, and the helpers that run out.

``relabel_dense`` and ``combine_labels`` take integer labels, where a negative label is in no group and stays
negative; they are public names of the package, documented with an example each.  The helpers of
``deprecations.py`` warn, name their replacement and answer what they answered so far.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.validation import (
    LABEL_CONTIGUOUS_DEPRECATED,
    LABEL_NEGATIVE_WITHOUT_VALUE,
    LABELS_NOT_INTEGER,
    MASK_WITHOUT_GROUP_0,
    MULTI_ARANGE_DEPRECATED,
    MULTI_ARANGE_NEGATIVE_COUNT,
    NEGATIVE_INDICES,
    RELABEL_GROUPS_UNIQUE_DEPRECATED,
    RELABEL_MASKED_DEPRECATED,
    STEP_COUNT_DEPRECATED,
    STEP_INDICES_DEPRECATED,
    STEPS_NOT_1D,
    VALUES_NOT_1D,
)

GROUP_IDX = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])

_rng = np.random.default_rng(555)


def _relabel_by_sort(labels):
    """The dense labels of the non-negative labels by ``np.unique``, the negative ones as they are - the yardstick
    of the paths of ``relabel_dense``."""
    labels = np.asarray(labels)
    is_kept = labels >= 0
    relabelled = labels.astype(np.intp)
    relabelled[is_kept] = np.unique(labels[is_kept], return_inverse=True)[1]
    return relabelled


# the labels counted densely in their ascending order; a negative label stays as it is and is in no group
_DENSE_LABELS = [
    ([3, 1, 3, 2], [2, 0, 2, 1]),
    ([10, 20, 30], [0, 1, 2]),
    (GROUP_IDX, [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4]),
    ([0, 3], [0, 1]),
    ([3, -1, 1, -5, 3], [1, -1, 0, -5, 1]),
    ([-1, -2], [-1, -2]),
    ([], []),
    (np.array([7, 2], dtype=np.uint8), [1, 0]),
]

# the paths: a table of the span for 1000 and for 100 000 groups, a sort for labels up to 1e9 - the same labels
_SPANS = {
    "1000 groups": np.where(_rng.random(5000) < 0.1, -1, _rng.integers(0, 1000, 5000)),
    "100 000 groups": np.where(_rng.random(60_000) < 0.1, -1, _rng.integers(0, 100_000, 60_000)),
    "labels up to 1e9": np.where(_rng.random(5000) < 0.1, -1, _rng.integers(0, 10**9, 5000)),
}
_LABELS_OF_A_SPAN = [(labels, _relabel_by_sort(labels)) for labels in _SPANS.values()]

_RELABELLED = [*_DENSE_LABELS, *_LABELS_OF_A_SPAN]


@pytest.mark.parametrize(
    ("labels", "desired"),
    _RELABELLED,
    ids=[
        "unordered",
        "ordered",
        "a gap",
        "ids of combine_labels",
        "negative labels",
        "negative labels only",
        "empty",
        "unsigned",
        *_SPANS,
    ],
)
def test_relabel_dense(labels, desired):
    actual = npg.relabel_dense(labels)
    assert actual.dtype == np.intp
    np.testing.assert_array_equal(actual, desired)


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
        # a row with a negative label in any column is in no group
        ([[0, -1, 1, 1], [0, 1, -3, 1]], [0, -1, -1, 3]),
        ([[-1, -1], [0, 1]], [-1, -1]),
        ([[], []], []),
    ],
    ids=[
        "all combinations",
        "equal combinations",
        "not dense",
        "one column",
        "ids not dense",
        "negative labels",
        "a column of negative labels",
        "empty",
    ],
)
def test_combine_labels(columns, labels):
    assert npg.combine_labels(columns).tolist() == labels


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(
    "call, error, words",
    [
        (lambda: npg.relabel_dense([[1, 2], [3, 4]]), ValueError, "1d"),
        (
            lambda: npg.relabel_dense([1.5, 0.5]),
            TypeError,
            LABELS_NOT_INTEGER.format(function="relabel_dense", dtype=np.dtype(float)),
        ),
        (
            lambda: npg.relabel_dense(np.array(["a", "b"])),
            TypeError,
            LABELS_NOT_INTEGER.format(function="relabel_dense", dtype=np.dtype("U1")),
        ),
        (lambda: npg.combine_labels([[[0, 1]], [[0, 1]]]), ValueError, "1d"),
        (lambda: npg.combine_labels([[0, 1], [0]]), ValueError, "same lengths"),
        (lambda: npg.combine_labels([]), ValueError, "at least one"),
        (
            lambda: npg.combine_labels([[0, 1], ["a", "b"]]),
            TypeError,
            LABELS_NOT_INTEGER.format(function="combine_labels", dtype=np.dtype("U1")),
        ),
        # 2**64 combinations of 64 columns of two labels each
        (lambda: npg.combine_labels([[0, 1]] * 64), npg.OutOfRangeError, "do not fit into an int64"),
        # the label -1 of a missing value has no value
        (
            lambda: npg.to_labels([1.0, np.nan]).inverse([0, -1]),
            ValueError,
            LABEL_NEGATIVE_WITHOUT_VALUE.format(label=-1),
        ),
        # the helpers that run out: a negative label in the words of aggregate, a negative count
        (lambda: npg.relabel_masked([0, 3, -1], [1, 1, 1, 1]), ValueError, NEGATIVE_INDICES),
        (lambda: npg.relabel_groups_masked([0, -1], [1, 0]), ValueError, NEGATIVE_INDICES),
        (lambda: npg.relabel_groups_unique([0, 3, -1]), ValueError, NEGATIVE_INDICES),
        (lambda: npg.relabel_groups_unique([-2, -1]), ValueError, NEGATIVE_INDICES),
        (lambda: npg.relabel_masked([0, 1], []), ValueError, MASK_WITHOUT_GROUP_0),
        (lambda: npg.multi_arange(np.array([2, -1, 3])), ValueError, MULTI_ARANGE_NEGATIVE_COUNT.format(count=-1)),
        (lambda: npg.multi_arange(np.zeros((2, 2), dtype=int)), ValueError, STEPS_NOT_1D),
        (lambda: npg.label_contiguous(np.zeros((2, 2), dtype=bool)), ValueError, VALUES_NOT_1D),
        (lambda: npg.step_count(np.zeros((2, 2), dtype=int)), ValueError, VALUES_NOT_1D),
    ],
    ids=[
        "relabel_dense 2d",
        "relabel_dense floats",
        "relabel_dense strings",
        "combine_labels 2d",
        "combine_labels lengths",
        "combine_labels empty",
        "combine_labels strings",
        "combine_labels beyond int64",
        "inverse of -1",
        "relabel_masked negative",
        "relabel_groups_masked negative",
        "relabel_groups_unique negative",
        "relabel_groups_unique negative only",
        "relabel_masked empty mask",
        "multi_arange negative count",
        "multi_arange 2d",
        "label_contiguous 2d",
        "step_count 2d",
    ],
)
def test_group_labels_refuse_bad_input(call, error, words):
    with pytest.raises(error, match=re.escape(words)) as refusal:
        call()
    assert refusal.type is error


# what the helpers that run out answer, as far as the line of numpy that replaces them gives it
_REPLACED_BY_THE_LINE = [
    (lambda g: npg.relabel_groups_unique(g), lambda g: npg.relabel_dense(np.r_[0, g])[1:], GROUP_IDX),
    (lambda g: npg.relabel_groups_unique(g), lambda g: npg.relabel_dense(np.r_[0, g])[1:], np.array([3, 1, 3])),
    (lambda g: npg.step_count(g), lambda g: 1 + np.count_nonzero(np.diff(g)), GROUP_IDX),
    (
        lambda g: npg.step_indices(g),
        lambda g: np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)],
        np.array([1, 1, 1, 2, 2, 3, 3, 4, 5, 2, 2], dtype=">i8"),
    ),
    (
        lambda n: npg.multi_arange(n),
        lambda n: np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n),
        np.array([0, 0, 3, 0, 0, 2, 0, 2, 1]),
    ),
]

# what they answer where the line of numpy answers otherwise: the examples of their documentation
_KEPT_AS_THEY_WERE = [
    # the groups the mask drops are taken out, the rest close the gap, the dropped rows go to the group 0
    (
        lambda: npg.relabel_masked(GROUP_IDX, np.array([0, 1, 0, 1, 1, 1], dtype=bool)),
        [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4],
    ),
    # a mask that is no boolean one is read as one, and the mask drops the group 0 that the function keeps
    (lambda: npg.relabel_groups_masked(np.array([0, 1, 2]), np.array([0, 0, 1])), [0, 0, 1]),
    # every block of true values gets a number of its own, the falsy values 0
    (
        lambda: npg.label_contiguous(np.array([False, True, True, False, False, True, False, True, True])),
        [0, 1, 1, 0, 0, 2, 0, 3, 3],
    ),
    (
        lambda: npg.label_contiguous_1d(np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2])),
        [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4],
    ),
    # an empty input gives an empty result; the edges of no run are the 0 alone
    (lambda: npg.relabel_groups_unique([]), []),
    (lambda: npg.relabel_masked([], [1]), []),
    (lambda: npg.label_contiguous([]), []),
    (lambda: npg.step_count([]), 0),
    (lambda: npg.step_indices([]), [0]),
    (lambda: npg.multi_arange(np.array([], dtype=int)), []),
]

_DEPRECATED_CALLS = [
    *[
        (lambda call=call, values=values: call(values), desired(values))
        for call, desired, values in _REPLACED_BY_THE_LINE
    ],
    *_KEPT_AS_THEY_WERE,
]

# the message each of them warns with, by the name it is called by
_WARNINGS = {
    "relabel_masked": RELABEL_MASKED_DEPRECATED.format(name="relabel_masked"),
    "relabel_groups_masked": RELABEL_MASKED_DEPRECATED.format(name="relabel_groups_masked"),
    "relabel_groups_unique": RELABEL_GROUPS_UNIQUE_DEPRECATED,
    "label_contiguous_1d": LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous_1d"),
    "label_contiguous": LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous"),
    "step_count": STEP_COUNT_DEPRECATED,
    "step_indices": STEP_INDICES_DEPRECATED,
    "multi_arange": MULTI_ARANGE_DEPRECATED,
}


@pytest.mark.parametrize(("call", "desired"), _DEPRECATED_CALLS)
def test_deprecated_helpers(call, desired):
    """Each warns at the line of its caller, with the replacement in the words, and answers as it did."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = call()
    assert len(caught) == 1
    (warning,) = caught
    assert warning.category is DeprecationWarning
    assert warning.filename == __file__
    message = str(warning.message)
    name = message.partition(" ")[0]
    assert message == _WARNINGS[name]
    np.testing.assert_array_equal(actual, desired)
