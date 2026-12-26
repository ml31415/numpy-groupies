"""What only the numba backend has of the labeling: the jitted callers, the table and the threads.

The answers are the ones of ``test_to_labels.py`` - the same columns, held
against the same reference and the same properties - reached the ways only
this backend knows.
"""

from __future__ import annotations

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies import OutOfRangeError
from numpy_groupies.npg_numba import labeling, mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.labeling import factorize, to_labels
from numpy_groupies.tests.labeling.helpers import (
    COLUMN_SCALES,
    COLUMN_SHAPES,
    EVERY_VALUE_ONCE,
    NO_NUMBA_TYPE,
    SMALL_COLUMN_NAMES,
    assert_same_labeling,
    assert_valid_labeling,
    key_columns,
    shaped_key_columns,
)
from numpy_groupies.validation import (
    LABEL_OF_MISSING_NOT_UNSIGNED,
    LABELS_DO_NOT_FIT_PREFIX,
    LABELS_DTYPE_NOT_INTEGER,
    TO_LABELS_MISSING_NOT_COMPILED,
    TO_LABELS_NOT_COMPILED,
    TO_LABELS_REFUSED,
    TO_LABELS_RETURN_UNIQUES_NOT_CONSTANT,
    TO_LABELS_VALUES_NOT_1D,
)


@njit_stable
def _to_labels_jitted(values, sort=False):
    result = to_labels(values, sort=sort, return_uniques=True)
    return result.labels, result.uniques


@njit_stable
def _label_every_value_jitted(values, sort=False):
    result = to_labels(values, sort=sort, missing=(), return_uniques=True)
    return result.labels, result.uniques


@njit_stable
def _label_but_minus_one_jitted(values):
    return to_labels(values, missing=-1)


@njit_stable
def _labels_of_runtime_flag_jitted(values):
    return to_labels(values, return_uniques=values.shape[0] > 0)


@njit_stable
def _labels_of_dtypes_jitted(values, sort=False):
    """The labels in a numpy type (the labels alone), in a dtype (of ``factorize``) and in the default one (of the
    labeling), every value labeled."""
    unsigned = to_labels(values, sort=sort, missing=(), dtype=np.uint16)
    signed = factorize(values, sort=sort, missing=None, dtype=np.dtype(np.int32))
    return unsigned, signed.labels, to_labels(values, sort=sort, missing=(), return_uniques=True).labels


@njit_stable
def _labels_int8_jitted(values):
    return to_labels(values, dtype=np.int8)


@njit_stable
def _labels_uint8_jitted(values):
    return to_labels(values, dtype=np.uint8)


@njit_stable
def _labels_float_jitted(values):
    return to_labels(values, dtype=np.float64)


@pytest.fixture
def threads(request):
    """The pool of numba with the number of threads the test asks for, and as it was afterwards."""
    before = nb.get_num_threads()
    nb.set_num_threads(min(request.param, nb.config.NUMBA_NUM_THREADS))
    yield nb.get_num_threads()
    nb.set_num_threads(before)


# ---------------------------------------------------------------------------
# the jitted callers


@pytest.mark.parametrize(
    ("call", "missing"),
    [
        pytest.param(_to_labels_jitted, "default", id="default"),
        pytest.param(_label_every_value_jitted, "nothing", id="missing=()"),
    ],
)
@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("column", [name for name in SMALL_COLUMN_NAMES if name not in NO_NUMBA_TYPE])
def test_jitted_matches_reference(small_columns, small_column_labels, column, sort, call, missing):
    """The default of ``missing`` and ``missing=()``, the two a jitted call takes."""
    desired = small_column_labels(column, sort, missing, return_uniques=True)
    assert_same_labeling(call(small_columns[column], sort), desired)


def test_jitted_table_growth(rng):
    values = key_columns(rng, 700_000, None)["int64"]
    assert_valid_labeling(values, _to_labels_jitted(values), sort=False)


# the compiled labeling refuses values of two dimensions, of a dtype it has no compiled form of, a missing value of the
# caller and a return_uniques that is no constant, in the words before their placeholders
_REFUSED_JITTED_CALLS = [
    pytest.param(_to_labels_jitted, np.zeros((2, 2)), TO_LABELS_VALUES_NOT_1D, id="two dimensions"),
    pytest.param(
        _to_labels_jitted,
        np.zeros(2, dtype=np.dtype([("a", "i8")])),
        TO_LABELS_NOT_COMPILED.split("{")[0],
        id="a dtype without a labeling",
    ),
    pytest.param(
        _label_but_minus_one_jitted,
        np.zeros(2, dtype=np.int64),
        TO_LABELS_MISSING_NOT_COMPILED.split("{")[0],
        id="missing of the caller",
    ),
    pytest.param(
        _labels_of_runtime_flag_jitted,
        np.zeros(2),
        TO_LABELS_RETURN_UNIQUES_NOT_CONSTANT.split("{")[0],
        id="return_uniques not constant",
    ),
]


@pytest.mark.parametrize("call, values, words", _REFUSED_JITTED_CALLS)
def test_jitted_refuses_bad_input(call, values, words):
    with pytest.raises(nb.errors.TypingError, match=re.escape(words)):
        call(values)


@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("column", [name for name in SMALL_COLUMN_NAMES if name not in NO_NUMBA_TYPE])
def test_jitted_labels_of_dtype(small_columns, column, sort):
    """A jitted caller names the dtype of the labels by a numpy type or a dtype; the labels alone, those of
    ``factorize`` and those of ``return_uniques=True`` are the same."""
    unsigned, signed, plain = _labels_of_dtypes_jitted(small_columns[column], sort)
    assert (unsigned.dtype, signed.dtype, plain.dtype) == (np.uint16, np.int32, np.intp)
    assert unsigned.tolist() == plain.tolist() == signed.tolist()


def test_jitted_refuses_dtype_of_labels():
    assert _labels_int8_jitted(np.zeros(128)).dtype == np.int8
    with pytest.raises(OutOfRangeError, match=re.escape(LABELS_DO_NOT_FIT_PREFIX + "int8.")):
        _labels_int8_jitted(np.zeros(129))
    with pytest.raises(OutOfRangeError, match=re.escape(LABEL_OF_MISSING_NOT_UNSIGNED.format(dtype="uint8"))):
        _labels_uint8_jitted(np.array([1.0, np.nan]))
    refusal = TO_LABELS_REFUSED.format(error=LABELS_DTYPE_NOT_INTEGER.format(dtype=np.dtype(np.float64)))
    with pytest.raises(nb.errors.TypingError, match=re.escape(refusal)):
        _labels_float_jitted(np.zeros(2))


@pytest.mark.mt
@pytest.mark.parametrize("threads", [3], indirect=True)
@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_labels_of_dtype_across_threads(rng, threads, dtype):
    """The chunks of the threads write the labels in the dtype asked for."""
    values = rng.integers(0, 1000, 2 * mt.LABEL_MT_MIN_VALUES)
    labels = to_labels(values, dtype=dtype)
    assert labels.dtype == dtype
    assert labels.tolist() == to_labels(values).tolist()


# ---------------------------------------------------------------------------
# the table as it grows


def test_table_growth_steps():
    sizes = [labeling._MIN_TABLE_SLOTS]
    while sizes[-1] < 1 << 22:
        sizes.append(labeling._grown.py_func(sizes[-1]))
    assert sizes == [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 22]
    # a slot is a key and a label, sixteen bytes
    assert labeling._FAST_GROWTH_BELOW * 16 == 16 * 2**20


def test_pattern_table_growth(rng):
    values = np.array([f"id{i:06d}".encode() for i in rng.permutation(50_000)], dtype="S8")
    assert_valid_labeling(values, to_labels(values, return_uniques=True), sort=False)


# ---------------------------------------------------------------------------
# the threads


@pytest.mark.parametrize("threads", [1, 2, 3, 6], indirect=True)
@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("scale", COLUMN_SCALES)
@pytest.mark.parametrize("shape", [shape for shape in COLUMN_SHAPES if shape != EVERY_VALUE_ONCE])
def test_labels_independent_of_threads(rng, threads, shape, scale, sort):
    """The labels are the ones of the sequential pass, whatever the number of the threads.

    Below the floor the threads are not asked at all; above it the parallel
    path answers the same labels - where it runs through, and where it gives up.
    """
    for values in shaped_key_columns(rng, shape, scale).values():
        assert_valid_labeling(values, to_labels(values, sort=sort, return_uniques=True), sort)


@pytest.mark.mt
@pytest.mark.parametrize("threads", [2, 3, 6], indirect=True)
def test_chunks_give_up_on_many_new_values(rng, threads):
    """One row in eight of a chunk may be a new value; beyond that the merge would cost what the pass costs."""
    rows = 240_000
    cap = rows // threads // mt.LABEL_MT_NEW_VALUE_SHARE
    few = rng.integers(0, cap // 2, rows)
    many = rng.integers(0, 4 * cap, rows)
    labels = np.empty(rows, dtype=np.int64)
    merged = labeling._label_keys_mt(few, labels, threads)
    assert merged is not None
    first_row, count = merged
    assert_valid_labeling(few, (labels, few[first_row[:count]]), sort=False)
    assert labeling._label_keys_mt(many, labels, threads) is None


def test_label_mt_floor():
    assert mt.LABEL_MT_MIN_VALUES == mt.MT_MIN_VALUES
