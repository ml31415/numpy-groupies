"""``to_labels`` of every backend that labels, against ``to_labels_ref`` and, for big
columns, the properties of a labelling, below and above the thread floor of numba.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.tests.labeling.helpers import (
    COLUMN_SCALES,
    COLUMN_SHAPES,
    SMALL_COLUMN_NAMES,
    assert_same_labelling,
    assert_valid_labelling,
    shaped_key_columns,
)
from numpy_groupies.validation import LABELS_DO_NOT_FIT, LABELS_DTYPE_NOT_INTEGER, byte_order_refusal

both_sort_orders = pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])

# the labels in int64 of the other byte order than the machine's
_NON_NATIVE_INT64 = np.dtype(np.int64).newbyteorder()
_NON_NATIVE_WORDS = re.escape(str(byte_order_refusal(_NON_NATIVE_INT64)))


@both_sort_orders
@pytest.mark.parametrize("column", SMALL_COLUMN_NAMES)
def test_to_labels_matches_reference(impl, small_columns, small_column_labels, column, sort):
    """Every dtype, with the values that are awkward in it: the labels and the values of the labels."""
    assert_same_labelling(impl.to_labels(small_columns[column], sort=sort), small_column_labels(column, sort))


@both_sort_orders
@pytest.mark.parametrize("scale", COLUMN_SCALES)
@pytest.mark.parametrize("shape", COLUMN_SHAPES)
def test_to_labels_key_columns(impl, rng, shape, scale, sort):
    """The sizes a backend decides about: the threads it takes, and the growth of what it keeps the values in.

    Every shape is asked below the floor of the threads and at it or above -
    the sequential pass and the parallel one answer the same questions.
    """
    for values in shaped_key_columns(rng, shape, scale).values():
        assert_valid_labelling(values, impl.to_labels(values, sort=sort), sort)


@pytest.mark.parametrize(
    ("sort", "labels", "uniques"),
    [(False, [0, 1, 0, 2], ["b", "a", "c"]), (True, [1, 0, 1, 2], ["a", "b", "c"])],
    ids=["first appearance", "sorted"],
)
def test_to_labels_of_list(impl, sort, labels, uniques):
    actual = impl.to_labels(["b", "a", "b", "c"], sort=sort)
    assert actual.labels.tolist() == labels
    assert actual.uniques.tolist() == uniques


def test_to_labels_matches_pandas(impl):
    pd = pytest.importorskip("pandas")
    column = pd.Series(["b", "a", None, "b", None, "c"])
    codes, uniques = pd.factorize(column, use_na_sentinel=False)
    actual = impl.to_labels(column)
    assert actual.labels.tolist() == codes.tolist()
    assert actual.uniques.tolist()[:2] == list(uniques[:2])


def test_to_labels_objects(impl):
    """The objects need not compare, and a missing one is told by its identity.

    What python calls equal shares a label - the 1 and the 1.0 - and the value
    of the label is the one that appeared first.
    """
    values = np.array(["b", None, "a", None, np.nan, 1, 1.0, np.nan], dtype=object)
    actual = impl.to_labels(values)
    assert actual.labels.tolist() == [0, 1, 2, 1, 3, 4, 4, 3]
    assert actual.uniques[:3].tolist() == ["b", None, "a"]
    assert type(actual.uniques[4]) is int


@pytest.mark.parametrize(
    ("values", "kwargs", "error", "words"),
    [
        (np.array(["b", None, "a"], dtype=object), {"sort": True}, TypeError, "not supported between"),
        (np.array([[1], "a"], dtype=object), {}, TypeError, "unhashable"),
        ([[1, 2], [3, 4]], {}, ValueError, "1d"),
        # a dtype of a non-native byte order, as aggregate refuses it, before the values are looked at
        (np.array([1.0, 2.0, 1.0]), {"dtype": _NON_NATIVE_INT64}, ValueError, _NON_NATIVE_WORDS),
        ([[1, 2], [3, 4]], {"dtype": _NON_NATIVE_INT64}, ValueError, _NON_NATIVE_WORDS),
        # and a dtype that is no integer dtype
        ([[1, 2], [3, 4]], {"dtype": np.float64}, TypeError, re.escape(LABELS_DTYPE_NOT_INTEGER.split("{")[0])),
    ],
    ids=[
        "sort of uncomparable objects",
        "unhashable objects",
        "2d",
        "non-native dtype",
        "non-native dtype of 2d",
        "float dtype of 2d",
    ],
)
def test_to_labels_refuses(impl, values, kwargs, error, words):
    with pytest.raises(error, match=words):
        impl.to_labels(values, **kwargs)


@both_sort_orders
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("column", SMALL_COLUMN_NAMES)
def test_to_labels_of_dtype(impl, small_columns, small_column_labels, column, dtype, sort):
    """The labels in the dtype asked for, signed or not, are the labels of the default one."""
    for call in (impl.to_labels, impl.factorize):
        assert_same_labelling(
            call(small_columns[column], sort=sort, dtype=dtype), small_column_labels(column, sort), dtype
        )


def test_to_labels_dtype_is_intp_by_default(impl):
    assert impl.to_labels(np.array(["b", "a"])).labels.dtype == np.intp
    assert impl.factorize(np.array([2.0, 1.0]), sort=True).labels.dtype == np.intp


def test_to_labels_refuses_dtype_too_narrow_for_values(impl):
    """Every value may be one of its own: the dtype has to count up to the
    number of the values, whatever the number of the distinct ones."""
    assert impl.to_labels(np.zeros(128), dtype=np.int8).labels.dtype == np.int8
    assert impl.to_labels(np.zeros(256), dtype=np.uint8).labels.dtype == np.uint8
    with pytest.raises(npg.OutOfRangeError, match=re.escape(LABELS_DO_NOT_FIT.format(rows=129, dtype="int8"))):
        impl.to_labels(np.zeros(129), dtype=np.int8)
    with pytest.raises(npg.OutOfRangeError, match=re.escape(LABELS_DO_NOT_FIT.format(rows=257, dtype="uint8"))):
        impl.factorize(np.zeros(257, dtype=object), dtype=np.uint8)


@pytest.mark.parametrize("dtype", [np.float64, np.bool_, "U3"])
def test_to_labels_refuses_dtype_that_is_no_integer_one(impl, dtype):
    with pytest.raises(TypeError, match=re.escape(LABELS_DTYPE_NOT_INTEGER.format(dtype=np.dtype(dtype)))):
        impl.to_labels([1, 2], dtype=dtype)


@both_sort_orders
def test_factorize_is_to_labels(impl, sort):
    values = np.array(["b", "a", "b", "c"])
    assert_same_labelling(impl.factorize(values, sort=sort), impl.to_labels(values, sort=sort))


def test_inverse(impl):
    actual = impl.to_labels(["b", "a", "b"])
    assert actual.inverse().tolist() == ["b", "a"]
    assert actual.inverse([1, 0, 1]).tolist() == ["a", "b", "a"]
    assert actual.inverse(actual.labels).tolist() == ["b", "a", "b"]


def test_labels_feed_aggregate(impl):
    labels, uniques = impl.to_labels(np.array(["a", "b", "a", "c"]))
    sums = impl.aggregate(labels, np.array([1.0, 2.0, 3.0, 4.0]), func="sum")
    assert dict(zip(uniques.tolist(), sums.tolist())) == {"a": 4.0, "b": 2.0, "c": 4.0}


def test_package_binds_numba_labelling():
    assert npg.to_labels is npg.npg_numba.to_labels
    assert npg.factorize is npg.npg_numba.factorize
    assert npg.to_labels_nb is npg.npg_numba.to_labels
    assert npg.to_labels_np is npg.npg_numpy.to_labels
