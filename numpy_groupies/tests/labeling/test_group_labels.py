"""The labels of the group indices: the gaps and the combinations, and the helpers that run out.

``relabel_dense`` and ``combine_labels`` take integer labels, where a negative label is in no group and stays
negative; they are public names of the package, documented with an example each.  The helpers of
``npg_numpy/deprecations.py`` warn, name their replacement and answer what they answered so far.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.validation import (
    LABEL_CONTIGUOUS_DEPRECATED,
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
    VALUES_MASKED,
    VALUES_NOT_1D,
)

GROUP_IDX = np.array([0, 3, 3, 3, 0, 2, 5, 2, 0, 1, 1, 0, 3, 5, 5])

_rng = np.random.default_rng(555)


def _relabel_by_sort(labels):
    """The dense labels of the non-negative labels by ``np.unique``, the negative ones as they are - the yardstick
    of the paths of ``relabel_dense``."""
    labels = np.asarray(labels)
    is_kept = labels >= 0
    relabeled = labels.astype(np.intp)
    relabeled[is_kept] = np.unique(labels[is_kept], return_inverse=True)[1]
    return relabeled


# the labels counted densely in their ascending order; a negative label stays as it is and is in no group
_DENSE_LABELS = [
    pytest.param([3, 1, 3, 2], [2, 0, 2, 1], id="unordered"),
    pytest.param([10, 20, 30], [0, 1, 2], id="ordered"),
    pytest.param(GROUP_IDX, [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4], id="a gap"),
    pytest.param([0, 3], [0, 1], id="ids of combine_labels"),
    pytest.param([3, -1, 1, -5, 3], [1, -1, 0, -5, 1], id="negative labels"),
    pytest.param([-1, -2], [-1, -2], id="negative labels only"),
    pytest.param([], [], id="empty"),
    pytest.param(np.array([7, 2], dtype=np.uint8), [1, 0], id="unsigned"),
]

# the paths: a table where the span is below twice the rows (or 1024), a sort from there on - the same labels; the
# largest label of a column puts it on its side of the boundary
_SPANS = {
    "1000 groups": np.r_[np.where(_rng.random(5000) < 0.1, -1, _rng.integers(0, 1000, 5000)), 999],
    "span below twice the rows": np.r_[np.where(_rng.random(4999) < 0.1, -1, _rng.integers(0, 9998, 4999)), 9998],
    "span at twice the rows": np.r_[np.where(_rng.random(4999) < 0.1, -1, _rng.integers(0, 9999, 4999)), 9999],
    "labels up to 1e9": np.where(_rng.random(5000) < 0.1, -1, _rng.integers(0, 10**9, 5000)),
}
_LABELS_OF_A_SPAN = [pytest.param(labels, _relabel_by_sort(labels), id=name) for name, labels in _SPANS.items()]

_RELABELED = [*_DENSE_LABELS, *_LABELS_OF_A_SPAN]


@pytest.mark.parametrize(("labels", "desired"), _RELABELED)
def test_relabel_dense(labels, desired):
    """The labels by default; with ``return_uniques`` the same labels and the label each of them was, the negative
    ones not among them."""
    actual = npg.relabel_dense(labels)
    assert actual.dtype == np.intp
    np.testing.assert_array_equal(actual, desired)
    actual_labels, actual_uniques = npg.relabel_dense(labels, return_uniques=True)
    np.testing.assert_array_equal(actual_labels, desired)
    labels = np.asarray(labels)
    np.testing.assert_array_equal(actual_uniques, np.unique(labels[labels >= 0]))


@pytest.mark.parametrize(
    ("columns", "labels"),
    [
        pytest.param([[0, 0, 1, 1], [0, 1, 0, 1]], [0, 1, 2, 3], id="all combinations"),
        # equal combinations share an id
        pytest.param([[0, 0, 1], [5, 5, 7]], [0, 0, 3], id="equal combinations"),
        # the labels of the columns do not have to be dense, and one column is
        # the column relabeled
        pytest.param([[7, 7, 9], [1, 2, 1]], [0, 1, 2], id="not dense"),
        pytest.param([[30, 10, 20]], [2, 0, 1], id="one column"),
        # two columns of two labels each are four ids, and two of them occur
        pytest.param([[0, 1], [0, 1]], [0, 3], id="ids not dense"),
        # a row with a negative label in any column is in no group
        pytest.param([[0, -1, 1, 1], [0, 1, -3, 1]], [0, -1, -1, 3], id="negative labels"),
        pytest.param([[-1, -1], [0, 1]], [-1, -1], id="a column of negative labels"),
        pytest.param([[], []], [], id="empty"),
    ],
)
def test_combine_labels(columns, labels):
    assert npg.combine_labels(columns).tolist() == labels


_MASKED = np.ma.array([0, 1], mask=[False, True])
# the labeling of labels refuses what is no integer label
_REFUSED_LABELING = [
    pytest.param(lambda: npg.relabel_dense([[1, 2], [3, 4]]), ValueError, "1d", id="relabel_dense 2d"),
    pytest.param(
        lambda: npg.relabel_dense([1.5, 0.5]),
        TypeError,
        LABELS_NOT_INTEGER.format(function="relabel_dense", dtype=np.dtype(float)),
        id="relabel_dense floats",
    ),
    pytest.param(
        lambda: npg.relabel_dense(np.array(["a", "b"])),
        TypeError,
        LABELS_NOT_INTEGER.format(function="relabel_dense", dtype=np.dtype("U1")),
        id="relabel_dense strings",
    ),
    pytest.param(lambda: npg.combine_labels([[[0, 1]], [[0, 1]]]), ValueError, "1d", id="combine_labels 2d"),
    pytest.param(lambda: npg.combine_labels([[0, 1], [0]]), ValueError, "same lengths", id="combine_labels lengths"),
    *(
        pytest.param(call, NotImplementedError, VALUES_MASKED, id=f"{name} masked")
        for name, call in [
            ("relabel_dense", lambda: npg.relabel_dense(_MASKED)),
            ("combine_labels", lambda: npg.combine_labels([[0, 1], _MASKED])),
            ("label_periods", lambda: npg.label_periods(_MASKED.astype("M8[D]"))),
        ]
    ),
    pytest.param(lambda: npg.combine_labels([]), ValueError, "at least one", id="combine_labels empty"),
    pytest.param(
        lambda: npg.combine_labels([[0, 1], ["a", "b"]]),
        TypeError,
        LABELS_NOT_INTEGER.format(function="relabel_dense", dtype=np.dtype("U1")),
        id="combine_labels strings",
    ),
    # 2**64 combinations of 64 columns of two labels each
    pytest.param(
        lambda: npg.combine_labels([[0, 1]] * 64),
        npg.OutOfRangeError,
        "do not fit into an int64",
        id="combine_labels beyond int64",
    ),
]

# the helpers that run out refuse a negative label in the words of aggregate, a negative count, what is not 1d;
# their warning is the one of ``test_deprecated_helpers``
_deprecated = pytest.mark.filterwarnings("ignore::DeprecationWarning")
_REFUSED_DEPRECATED = [
    pytest.param(*row[:3], id=row[3], marks=_deprecated)
    for row in [
        (lambda: npg.relabel_masked([0, 3, -1], [1, 1, 1, 1]), ValueError, NEGATIVE_INDICES, "relabel_masked"),
        (lambda: npg.relabel_groups_masked([0, -1], [1, 0]), ValueError, NEGATIVE_INDICES, "relabel_groups_masked"),
        (lambda: npg.relabel_groups_unique([0, 3, -1]), ValueError, NEGATIVE_INDICES, "relabel_groups_unique"),
        (lambda: npg.relabel_groups_unique([-2, -1]), ValueError, NEGATIVE_INDICES, "relabel_groups_unique only -1"),
        (lambda: npg.relabel_masked([0, 1], []), ValueError, MASK_WITHOUT_GROUP_0, "relabel_masked empty mask"),
        (
            lambda: npg.multi_arange(np.array([2, -1, 3])),
            ValueError,
            MULTI_ARANGE_NEGATIVE_COUNT.format(count=-1),
            "multi_arange negative count",
        ),
        (lambda: npg.multi_arange(np.zeros((2, 2), dtype=int)), ValueError, STEPS_NOT_1D, "multi_arange 2d"),
        (lambda: npg.label_contiguous(np.zeros((2, 2), dtype=bool)), ValueError, VALUES_NOT_1D, "label_contiguous 2d"),
        (lambda: npg.step_count(np.zeros((2, 2), dtype=int)), ValueError, VALUES_NOT_1D, "step_count 2d"),
        *(
            (call, NotImplementedError, VALUES_MASKED, f"{name} masked")
            for name, call in [
                ("relabel_groups_unique", lambda: npg.relabel_groups_unique(_MASKED)),
                ("relabel_masked mask", lambda: npg.relabel_masked([0, 1], _MASKED)),
                ("label_contiguous", lambda: npg.label_contiguous(_MASKED)),
                ("multi_arange", lambda: npg.multi_arange(_MASKED)),
            ]
        ),
    ]
]


@pytest.mark.parametrize(("call", "error", "words"), [*_REFUSED_LABELING, *_REFUSED_DEPRECATED])
def test_group_labels_refuse_bad_input(call, error, words):
    with pytest.raises(error, match=re.escape(words)) as refusal:
        call()
    assert refusal.type is error


# the labels whose runs ``step_count`` and ``step_indices`` count, of the other byte order than the machine's
_RUNS = np.array([1, 1, 1, 2, 2, 3, 3, 4, 5, 2, 2], dtype=">i8")
_COUNTS = np.array([0, 0, 3, 0, 0, 2, 0, 2, 1])

# what the helpers that run out answer, as far as the line of numpy that replaces them gives it
_REPLACED_BY_THE_LINE = [
    (npg.step_count, (_RUNS,), 1 + np.count_nonzero(np.diff(_RUNS)), STEP_COUNT_DEPRECATED),
    (npg.step_indices, (_RUNS,), np.r_[0, np.flatnonzero(np.diff(_RUNS)) + 1, len(_RUNS)], STEP_INDICES_DEPRECATED),
    (
        npg.multi_arange,
        (_COUNTS,),
        np.arange(_COUNTS.sum()) - np.repeat(np.cumsum(_COUNTS) - _COUNTS, _COUNTS),
        MULTI_ARANGE_DEPRECATED,
    ),
]

_MASKED_WARNING = RELABEL_MASKED_DEPRECATED.format(name="relabel_masked")
_GROUPS_MASKED_WARNING = RELABEL_MASKED_DEPRECATED.format(name="relabel_groups_masked")
_CONTIGUOUS_WARNING = LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous")
_CONTIGUOUS_1D_WARNING = LABEL_CONTIGUOUS_DEPRECATED.format(name="label_contiguous_1d")

# what they answer where the line of numpy answers otherwise: the examples of their documentation
_KEPT_AS_THEY_WERE = [
    # the groups the mask drops are taken out, the rest close the gap, the dropped rows go to the group 0
    (
        npg.relabel_masked,
        (GROUP_IDX, np.array([0, 1, 0, 1, 1, 1], dtype=bool)),
        [0, 2, 2, 2, 0, 0, 4, 0, 0, 1, 1, 0, 2, 4, 4],
        _MASKED_WARNING,
    ),
    # a mask that is no boolean one is read as one, and the mask drops the group 0 that the function keeps
    (npg.relabel_groups_masked, (np.array([0, 1, 2]), np.array([0, 0, 1])), [0, 0, 1], _GROUPS_MASKED_WARNING),
    # the gaps closed, the group 0 kept where no row is in it
    (npg.relabel_groups_unique, (GROUP_IDX,), [0, 3, 3, 3, 0, 2, 4, 2, 0, 1, 1, 0, 3, 4, 4], RELABEL_GROUPS_UNIQUE_DEPRECATED),
    (npg.relabel_groups_unique, (np.array([3, 1, 3]),), [2, 1, 2], RELABEL_GROUPS_UNIQUE_DEPRECATED),
    # every block of true values gets a number of its own, the falsy values 0
    (
        npg.label_contiguous,
        (np.array([False, True, True, False, False, True, False, True, True]),),
        [0, 1, 1, 0, 0, 2, 0, 3, 3],
        _CONTIGUOUS_WARNING,
    ),
    (
        npg.label_contiguous_1d,
        (np.array([0, 3, 3, 0, 0, 5, 5, 5, 1, 1, 0, 2]),),
        [0, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 4],
        _CONTIGUOUS_1D_WARNING,
    ),
    # an empty input gives an empty result; the edges of no run are the 0 alone
    (npg.relabel_groups_unique, ([],), [], RELABEL_GROUPS_UNIQUE_DEPRECATED),
    (npg.relabel_masked, ([], [1]), [], _MASKED_WARNING),
    (npg.label_contiguous, ([],), [], _CONTIGUOUS_WARNING),
    (npg.step_count, ([],), 0, STEP_COUNT_DEPRECATED),
    (npg.step_indices, ([],), [0], STEP_INDICES_DEPRECATED),
    (npg.multi_arange, (np.array([], dtype=int),), [], MULTI_ARANGE_DEPRECATED),
]


@pytest.mark.parametrize(("function", "args", "desired", "message"), [*_REPLACED_BY_THE_LINE, *_KEPT_AS_THEY_WERE])
def test_deprecated_helpers(function, args, desired, message):
    """Each warns once at the line of its caller, with the replacement in the words, and answers as it did."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = function(*args)
    assert [(warning.category, str(warning.message), warning.filename) for warning in caught] == [
        (DeprecationWarning, message, __file__)
    ]
    np.testing.assert_array_equal(actual, desired)
