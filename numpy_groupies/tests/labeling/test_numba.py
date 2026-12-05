"""What only the numba backend has of the labelling: the jitted callers, the table and the threads.

The answers are the ones of ``test_to_labels.py`` - the same columns, held
against the same reference and the same properties - reached the ways only
this backend knows.
"""

from __future__ import annotations

import numba as nb
import numpy as np
import pytest

from numpy_groupies.npg_numba import labeling, mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.labeling import factorize, to_labels
from numpy_groupies.tests.labeling.helpers import (
    COLUMN_SCALES,
    COLUMN_SHAPES,
    NO_NUMBA_TYPE,
    SMALL_COLUMNS,
    assert_same_labelling,
    assert_valid_labelling,
    key_columns,
    shaped_key_columns,
    small_column_labels,
)


@njit_stable
def _to_labels_jitted(values, sort=False):
    result = to_labels(values, sort=sort)
    return result.labels, result.uniques


@njit_stable
def _factorize_jitted(values, sort=False):
    result = factorize(values, sort=sort)
    return result.labels, result.uniques


@pytest.fixture
def threads(request):
    """The pool of numba with the number of threads the test asks for, and as it was afterwards."""
    before = nb.get_num_threads()
    nb.set_num_threads(min(request.param, nb.config.NUMBA_NUM_THREADS))
    yield nb.get_num_threads()
    nb.set_num_threads(before)


# ---------------------------------------------------------------------------
# the jitted callers


@pytest.mark.parametrize("call", [_to_labels_jitted, _factorize_jitted], ids=["to_labels", "factorize"])
@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("column", [name for name in SMALL_COLUMNS if name not in NO_NUMBA_TYPE])
def test_jitted_matches_reference(column, sort, call):
    assert_same_labelling(call(SMALL_COLUMNS[column], sort), small_column_labels(column, sort))


def test_jitted_table_growth():
    values = key_columns(700_000, None)["int64"]
    assert_valid_labelling(values, _to_labels_jitted(values), sort=False)


@pytest.mark.parametrize(
    "values, words",
    [(np.zeros((2, 2)), "1d array"), (np.zeros(2, dtype=np.dtype([("a", "i8")])), "no labelling of")],
    ids=["two dimensions", "a dtype without a labelling"],
)
def test_jitted_refuses_bad_input(values, words):
    with pytest.raises(nb.errors.TypingError, match=words):
        _to_labels_jitted(values)


# ---------------------------------------------------------------------------
# the table as it grows


def test_table_growth_steps():
    sizes = [labeling._MIN_TABLE_SLOTS]
    while sizes[-1] < 1 << 22:
        sizes.append(labeling._grown.py_func(sizes[-1]))
    assert sizes == [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 22]
    # a slot is a key and a label, sixteen bytes
    assert labeling._FAST_GROWTH_BELOW * 16 == 16 * 2**20


def test_pattern_table_growth():
    values = np.array([f"id{i:06d}".encode() for i in np.random.default_rng(0).permutation(50_000)], dtype="S8")
    assert_valid_labelling(values, to_labels(values), sort=False)


# ---------------------------------------------------------------------------
# the threads


@pytest.mark.parametrize("threads", [1, 2, 3, 6], indirect=True)
@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("scale", COLUMN_SCALES)
@pytest.mark.parametrize("shape", [shape for shape in COLUMN_SHAPES if shape != "every value once"])
def test_labels_independent_of_threads(threads, shape, scale, sort):
    """The labels are the ones of the sequential pass, whatever the number of the threads.

    Below the floor the threads are not asked at all; above it the parallel
    path answers the same labels - where it runs through, and where it gives up.
    """
    for values in shaped_key_columns(shape, scale).values():
        assert_valid_labelling(values, to_labels(values, sort=sort), sort)


@pytest.mark.mt
@pytest.mark.parametrize("threads", [2, 3, 6], indirect=True)
def test_chunks_give_up_on_many_new_values(threads):
    """One row in eight of a chunk may be a new value; beyond that the merge would cost what the pass costs."""
    rows = 240_000
    cap = rows // threads // mt.LABEL_MT_NEW_VALUE_SHARE
    few = np.random.default_rng(0).integers(0, cap // 2, rows)
    many = np.random.default_rng(0).integers(0, 4 * cap, rows)
    labels = np.empty(rows, dtype=np.int64)
    merged = labeling._label_keys_mt(few, labels, threads)
    assert merged is not None
    first_row, count = merged
    assert_valid_labelling(few, (labels, few[first_row[:count]]), sort=False)
    assert labeling._label_keys_mt(many, labels, threads) is None


def test_label_mt_floor():
    assert mt.LABEL_MT_MIN_VALUES == mt.MT_MIN_VALUES
