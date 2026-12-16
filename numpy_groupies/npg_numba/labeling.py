"""The labelling of values by equality, without sorting: the hash table.

The labelling of :mod:`numpy_groupies.npg_numpy.labeling` sorts the values to
find the distinct ones.  This module labels them by their equality alone, in
one pass over them, with a hash table:

- the integers and the booleans are the keys of the table themselves, and the
  dates and the durations are their ticks - a NaT is one tick, so it has one
  label;
- the floats are labelled by their bits, so that the equality stays exact:
  ``0.5`` and ``0.7`` do not merge into one label.  The negative and the
  positive zero are folded onto one pattern - they are one value - and so are
  the nans, whose bits differ by their payload;
- the complex values are labelled by the bits of their two parts, folded the
  same way; a nan in either part makes the value the one nan of the column;
- the fixed width byte and unicode columns (the ``|S`` and ``<U`` dtypes) are
  labelled by their whole byte pattern: two strings share a label where their
  bytes are the same, and a collision of the hashes merges nothing.

The hashes are in :mod:`numpy_groupies.npg_numba.hashing`; the table they land
in holds a key and its label side by side, grows with the number of the
distinct values, and only those move into the bigger table when it grows.

What numba cannot read is handed to the numpy backend, so the labelling takes
whatever that one takes: the objects, which are hashed there as well and not
sorted, and the dtypes numba has no type for - the long double and the void.

From python the keys of a big column are labelled across the threads: a chunk
and a table per thread, a merge of the distinct values and the labels of the
sequential pass, bit for bit - see ``mt.LABEL_MT_MIN_VALUES``.  The byte
patterns and the calls from jitted code are sequential.

The table is not a general replacement for sorting.  Measured over 1.2 million
rows against the labelling of the numpy backend, one thread and six, it wins
where the values repeat - ten distinct integers in 3.1 ms and 1.4 ms against
67 ms, a thousand distinct floats in 7.6 ms and 3.1 ms against 137 ms, a
thousand distinct strings of eight characters in 58 ms against 403 ms - and
where the sort has work to do: integers that are all distinct, in a random
order, take 88 ms against 211 ms.  A column that is sorted already and holds
every value once is the case of the sort, which finds nothing to do there:
35 ms, where the table takes its 87 ms all the same.

The labels are the ones of the aggregations of the package: non-negative,
dense and the same for the same values in every process.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.hashing import hash_key, hash_pattern
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numpy.labeling import Factorization, check_label_room, label_dtype, sort_labels
from numpy_groupies.npg_numpy.labeling import to_labels as to_labels_np
from numpy_groupies.validation import (
    LABELS_DO_NOT_FIT_PREFIX,
    TO_LABELS_DTYPE_NOT_INTEGER,
    TO_LABELS_NOT_COMPILED,
    TO_LABELS_REFUSED,
    TO_LABELS_VALUES_NOT_1D,
    VALUES_NOT_1D,
    OutOfRangeError,
)

__all__ = ["factorize", "to_labels"]

# the table starts small and grows: a table of the size of the data thrashes the
# cache where few distinct values repeat a lot
_MIN_TABLE_SLOTS = 1 << 12

# the table is at most three fifths full.  Measured with every value distinct,
# a fuller table costs time - 0.8 a tenth to a quarter more than 0.6 - and an
# emptier one memory: 0.5 is 7% quicker and a fifth bigger
_MAX_LOAD_NUM = 3
_MAX_LOAD_DEN = 5

# the table grows fourfold while it is small and doubles from here on, 16 MB.
# A value that moves into the bigger table costs what its insert cost once the
# table has left the cache, and doubling moves every value once more on
# average, growing fourfold a third of them: 500 000 distinct values take 13 ms
# instead of 35 ms.  Fourfold leaves the table up to four times too big though
# - 107 bytes a distinct value instead of 53 - and that is not paid above 16 MB,
# where the growth made no difference that could be measured any more
_FAST_GROWTH_BELOW = 1 << 20

# the bits of the canonical nan, the one every nan is folded onto
_NAN_BITS_64 = 0x7FF8000000000000
_NAN_BITS_32 = 0x7FC00000

# what a pass of the labelling answers instead of the number of the labels:
# the table is full enough to grow, or a chunk of the parallel labelling gave up
_TABLE_FULL = -1
_GAVE_UP = -2


def to_labels(values: npt.ArrayLike, *, sort: bool = False, dtype: npt.DTypeLike = np.intp) -> Factorization:
    """Label the values densely by equality, without sorting.

    The labels are the group labels of the aggregations of the package: every
    distinct value gets a label of its own, and the labels are numbered in the
    order of the first appearance of their values - the order
    :func:`numpy_groupies.npg_numpy.labeling.to_labels` counts them in as well.

        >>> to_labels([3, 1, 3, 2]).labels
        array([0, 1, 0, 2])

    The ``sort`` asks for the sorted order of the values instead - the labels
    then count in it, and the values of the labels are sorted as well.  Only
    the distinct values are sorted then, not the rows.

    Every dtype the numpy backend labels is labelled here, with the same
    labels: see the module docstring for the way each of them is told apart.
    From jitted code the function takes the dtypes numba has a type for.

    The labels are of the ``dtype`` asked for, ``intp`` unless another
    integer one is asked for - see
    :func:`numpy_groupies.npg_numpy.labeling.to_labels`.  The kernels write the
    labels in that dtype directly.  From jitted code the dtype is a numpy
    integer type (``np.int32``) or a dtype of one.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    labels_dtype = label_dtype(dtype)
    check_label_room(arr.shape[0], labels_dtype)
    kind = arr.dtype.kind
    width = arr.dtype.itemsize
    if kind in "iub":
        labels, first_row, count = _label_key_column(arr.astype(np.int64, copy=False), labels_dtype)
    elif kind in "mM":
        labels, first_row, count = _label_key_column(arr.view(np.int64), labels_dtype)
    elif kind == "f" and width == 8:
        bits = arr.view(np.int64).copy()
        _fold_floats(arr, bits, _NAN_BITS_64)
        labels, first_row, count = _label_key_column(bits, labels_dtype)
    elif kind == "f" and width <= 4:
        # a float16 is widened: numba has no type for it, and every one of its
        # values is a float32 with the same equalities
        floats = arr.astype(np.float32, copy=False)
        bits = floats.view(np.int32).astype(np.int64)
        _fold_floats(floats, bits, _NAN_BITS_32)
        labels, first_row, count = _label_key_column(bits, labels_dtype)
    elif kind == "c" and width == 16:
        patterns = _complex_patterns(arr, np.float64, np.int64, _NAN_BITS_64)
        labels, first_row, count = _label_pattern_column(patterns, labels_dtype)
    elif kind == "c" and width == 8:
        patterns = _complex_patterns(arr, np.float32, np.int32, _NAN_BITS_32)
        labels, first_row, count = _label_pattern_column(patterns, labels_dtype)
    elif kind in "SU":
        labels, first_row, count = _label_pattern_column(_byte_patterns(arr, width), labels_dtype)
    else:
        # the objects, which numba cannot read and the numpy backend hashes,
        # and the dtypes without a numba type
        return to_labels_np(arr, sort=sort, dtype=labels_dtype)
    # the value of every label is the value it appeared with first
    uniques = arr[first_row[:count]]
    if sort:
        labels, uniques = sort_labels(labels, uniques)
        labels = labels.astype(labels_dtype, copy=False)
    return Factorization(labels=labels, uniques=uniques)


def _label_key_column(
    keys: npt.NDArray[np.int64], dtype: np.dtype[np.integer[Any]]
) -> tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.int64], int]:
    """The labels of the keys of a column, in the chunks of the threads where that pays.

    The arrays of the answer are numpy's: numba takes its memory page by page,
    numpy a big array in huge pages, and the labels of five million rows cost
    27 ms to touch for the first time in the one and 3 ms in the other.  The
    labels are of the dtype given.
    """
    rows = keys.shape[0]
    labels = np.empty(rows, dtype=dtype)
    n_threads = mt.mt_thread_count()
    if n_threads > 1 and rows >= mt.LABEL_MT_MIN_VALUES:
        merged = mt.run_in_team(n_threads, _label_keys_mt, keys, labels, n_threads)
        if merged is not None:
            return labels, merged[0], merged[1]
    first_row = np.empty(rows, dtype=np.int64)
    count = _label_keys_into(keys, labels, first_row, rows + 1, np.zeros(1, dtype=np.int64))
    return labels, first_row, count


def _label_keys_mt(
    keys: npt.NDArray[np.int64], labels: npt.NDArray[np.integer[Any]], n_chunks: int
) -> tuple[npt.NDArray[np.int64], int] | None:
    """The labels of the keys across the threads, or None where the keys are too many.

    Every thread labels a chunk of the rows with a table of its own; the
    distinct values of the chunks are then merged in the order of the chunks -
    which is the order the values appear in first - and the labels of the
    chunks are renumbered to the merged ones.  The labels are the ones of the
    sequential pass, bit for bit.

    The merge is sequential and costs what the distinct values of all the
    chunks cost, so a chunk gives up - and all of them with it - where more
    than one row in ``mt.LABEL_MT_NEW_VALUE_SHARE`` is a new value.
    """
    rows = keys.shape[0]
    cap = rows // n_chunks // mt.LABEL_MT_NEW_VALUE_SHARE
    if cap == 0:
        return None
    first_rows = np.empty((n_chunks, cap), dtype=np.int64)
    counts = np.zeros(n_chunks, dtype=np.int64)
    gave_up = np.zeros(1, dtype=np.int64)
    _label_chunks(keys, labels, first_rows, counts, gave_up)
    if gave_up[0]:
        return None
    merged_labels = np.empty((n_chunks, cap), dtype=np.int64)
    first_row = np.empty(int(counts.sum()), dtype=np.int64)
    count = _merge_chunks(keys, first_rows, counts, merged_labels, first_row)
    _renumber_chunks(labels, merged_labels)
    return first_row, count


def _label_pattern_column(
    patterns: npt.NDArray[np.uint8], dtype: np.dtype[np.integer[Any]]
) -> tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.int64], int]:
    """The labels of the patterns of a column, in arrays of numpy - see :func:`_label_key_column`."""
    rows = patterns.shape[0]
    labels = np.empty(rows, dtype=dtype)
    first_row = np.empty(rows, dtype=np.int64)
    return labels, first_row, _label_patterns_into(patterns, labels, first_row)


def _complex_patterns(
    values: npt.NDArray[np.complexfloating], float_dtype: Any, int_dtype: Any, nan_bits: int
) -> npt.NDArray[np.uint8]:
    """The complex values as the rows of a byte matrix: the folded bits of their two parts."""
    parts = np.ascontiguousarray(values).view(float_dtype)
    bits = parts.view(int_dtype).copy()
    _fold_complex(parts, bits, nan_bits)
    patterns: npt.NDArray[np.uint8] = bits.view(np.uint8).reshape(values.shape[0], values.dtype.itemsize)
    return patterns


def factorize(values: npt.ArrayLike, *, sort: bool = False, dtype: npt.DTypeLike = np.intp) -> Factorization:
    """Label the values by their equality - :func:`to_labels` under the name of pandas.

    ``pandas.factorize`` labels the values the same way, the labels counting in
    the order of the first appearance; the name is kept for the pandas users,
    the function of the package is :func:`to_labels`.
    """
    return to_labels(values, sort=sort, dtype=dtype)


@register_overload(to_labels)
def _to_labels_overload(values: Any, sort: bool = False, dtype: Any = None) -> Callable[..., Factorization]:
    """The jitted body of the labelling - one per dtype of the values and of the labels.

    A jitted caller gets the labels without leaving the compiled code: the
    table is allocated there and the kernel runs there.  The answer is the one
    of the python entry, the labels and the values of the labels.
    """
    if not isinstance(values, nb.types.Array) or values.ndim != 1:
        raise nb.errors.TypingError(TO_LABELS_VALUES_NOT_1D)
    # the dtype of the labels is known at the compile: a numpy integer type or
    # a dtype of one, intp where none is given
    try:
        labels_dtype = label_dtype(_numpy_dtype_of(dtype))
    except TypeError as error:
        raise nb.errors.TypingError(TO_LABELS_REFUSED.format(error=error)) from None
    labels_type = labels_dtype.type
    labels_max = int(np.iinfo(labels_dtype).max)
    dtype_name = str(labels_dtype)
    values_dtype = nb.np.numpy_support.as_dtype(values.dtype)
    kind = values_dtype.kind
    width = values_dtype.itemsize
    body: Callable[..., Factorization]
    if kind in "iub":

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(values.astype(np.int64), labels)
            return _answer(labels, values[first_row[:count]], sort)

    elif kind in "mM":

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(values.view(np.int64), labels)
            uniques = values[first_row[:count]]
            if sort:
                # numba does not order dates: the ticks do, with the NaT - the
                # smallest tick - wrapped to the largest, so that it comes last
                # as numpy sorts it
                order = np.argsort(uniques.view(np.int64) - 1)
                return Factorization(_ranked(labels, order), uniques[order])
            return Factorization(labels, uniques)

    elif kind == "f" and width == 8:

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(_float_bits64(values), labels)
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "f" and width == 4:

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(_float_bits32(values), labels)
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "c" and width == 16:

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_complex_patterns128(values), labels)
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "c" and width == 8:

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_complex_patterns64(values), labels)
            return _answer(labels, values[first_row[:count]], sort)

    elif kind in "SU":

        def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_byte_patterns(values, width), labels)
            return _answer(labels, values[first_row[:count]], sort)

    else:
        raise nb.errors.TypingError(TO_LABELS_NOT_COMPILED.format(dtype=values_dtype))
    return body


def _numpy_dtype_of(dtype: Any) -> Any:
    """The numpy dtype a numba type of the ``dtype`` argument stands for:
    ``np.int32`` (a number class), ``np.dtype("int32")`` or none."""
    if dtype is None or isinstance(dtype, (nb.types.NoneType, nb.types.Omitted)):
        return np.intp
    if isinstance(dtype, nb.types.NumberClass):
        return nb.np.numpy_support.as_dtype(dtype.instance_type)
    if isinstance(dtype, nb.types.DType):
        return nb.np.numpy_support.as_dtype(dtype.dtype)
    raise nb.errors.TypingError(TO_LABELS_DTYPE_NOT_INTEGER.format(dtype=dtype))


@register_overload(factorize)
def _factorize_overload(values: Any, sort: bool = False, dtype: Any = None) -> Callable[..., Factorization]:
    """The jitted body of the pandas name - the one of :func:`to_labels`."""

    def body(values: Any, sort: bool = False, dtype: Any = None) -> Factorization:
        return to_labels(values, sort=sort, dtype=dtype)

    return body


@njit_stable
def _new_labels(rows: int, labels_type: Any, labels_max: int, dtype_name: str) -> npt.NDArray[np.integer[Any]]:
    """The labels of the rows to be written, refused where the dtype is too
    narrow for them - see :func:`numpy_groupies.npg_numpy.labeling.check_label_room`."""
    if rows - 1 > labels_max:
        raise OutOfRangeError(LABELS_DO_NOT_FIT_PREFIX + dtype_name + ".")
    return np.empty(rows, dtype=labels_type)


@njit_stable
def _answer(labels: npt.NDArray[np.integer[Any]], uniques: npt.NDArray[np.generic], sort: bool) -> Factorization:
    """The answer of the labelling to a jitted caller, in the order it asks for.

    The sorted order counts the labels in the sorted order of their values -
    the nan last, as numpy sorts it.
    """
    if sort:
        order = np.argsort(uniques)
        return Factorization(_ranked(labels, order), uniques[order])
    return Factorization(labels, uniques)


@njit_stable
def _ranked(labels: npt.NDArray[np.integer[Any]], order: npt.NDArray[np.int64]) -> Any:
    """The labels counted in the order given, in the dtype of the labels."""
    rank = _rank_of(order)
    ranked = np.empty_like(labels)
    for i in range(labels.shape[0]):
        ranked[i] = rank[labels[i]]
    return ranked


@njit_stable
def _rank_of(order: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """The place of every position in the order - the order undone."""
    rank = np.empty(order.shape[0], dtype=np.int64)
    for i in range(order.shape[0]):
        rank[order[i]] = i
    return rank


@njit_stable
def _label_keys(keys: npt.NDArray[np.int64], labels: npt.NDArray[np.integer[Any]]) -> tuple[npt.NDArray[np.int64], int]:
    """Write the labels of the keys; the first row of every label and the number of the labels.

    The entry of the jitted callers, which have no arrays of numpy to bring:
    sequential, with the arrays of numba.
    """
    rows = keys.shape[0]
    # the first row of every label: there are no more labels than rows
    first_row = np.empty(rows, dtype=np.int64)
    count = _label_keys_into(keys, labels, first_row, rows + 1, np.zeros(1, dtype=np.int64))
    return first_row, count


@njit_stable
def _label_patterns(
    patterns: npt.NDArray[np.uint8], labels: npt.NDArray[np.integer[Any]]
) -> tuple[npt.NDArray[np.int64], int]:
    """Write the labels of the rows of the byte matrix; the first row of every label and their number."""
    first_row = np.empty(patterns.shape[0], dtype=np.int64)
    count = _label_patterns_into(patterns, labels, first_row)
    return first_row, count


@njit_stable
def _grown(size: int) -> int:
    """The size of the table after the one given: fourfold while it is small, twice from there on."""
    if size < _FAST_GROWTH_BELOW:
        return size * 4
    return size * 2


@njit_stable
def _label_keys_into(
    keys: npt.NDArray[np.int64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    cap: int,
    gave_up: npt.NDArray[np.int64],
) -> int:
    """Label the keys by their value, in a table that grows with the distinct ones.

    The labels and the first row of every label are written into the arrays of
    the caller, the number of the labels is the answer - or -2 where there are
    more of them than the cap, which is the way a chunk of the parallel
    labelling gives up.
    """
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    # the row the pass stopped at, so that it continues where it left off
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_values(keys, table, labels, first_row, state, cap, gave_up)
        if count != _TABLE_FULL:
            return count
        # the table is full enough: a bigger one keeps the probes short.  Only
        # the distinct keys move into it, so the work is the number of them and
        # not the number of the rows
        size = _grown(size)
        table = _rehash_keys(table, size)


@njit_stable
def _label_patterns_into(
    patterns: npt.NDArray[np.uint8], labels: npt.NDArray[np.integer[Any]], first_row: npt.NDArray[np.int64]
) -> int:
    """Label the rows of the byte matrix by their pattern, in a table that grows.

    The labels and the first row of every label are written into the arrays of
    the caller, the number of the labels is the answer.
    """
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_rows(patterns, table, labels, first_row, state)
        if count != _TABLE_FULL:
            return count
        size = _grown(size)
        table = _rehash_patterns(table, size)


@njit_stable
def _label_values(
    keys: npt.NDArray[np.int64],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
    cap: int,
    gave_up: npt.NDArray[np.int64],
) -> int:
    """Label rows by equal values in one pass over a paired (key, label+1) table.

    Keeping key and label in one cache line halves the random misses per probe;
    the label of an empty slot is 0, so no key value needs a reserved marker.
    Two fifths of the slots stay empty, which ends every probe.

    The pass stops with a -1 where the table is three fifths full - the caller
    then hands a bigger table over and the pass continues where it stopped -
    and with a -2 where a new value is one more than the cap allows, or where
    another chunk of the parallel labelling has given up already: the flag is
    shared, and looked at only where a new value turns up."""
    mask = table.shape[0] - 1
    next_label = state[1]
    for j in range(state[0], keys.shape[0]):
        key = keys[j]
        slot = np.int64(hash_key(key) & mask)
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if next_label == cap or gave_up[0] != 0:
                    gave_up[0] = 1
                    return _GAVE_UP
                if _MAX_LOAD_DEN * (next_label + 1) > _MAX_LOAD_NUM * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return _TABLE_FULL
                next_label += 1
                table[slot, 0] = np.uint64(key)
                table[slot, 1] = np.uint64(next_label)
                first_row[next_label - 1] = j
                lab = np.uint64(next_label)
                break
            if table[slot, 0] == np.uint64(key):
                break
            slot = (slot + 1) & mask
        labels[j] = np.int64(lab - 1)
    state[1] = next_label
    return int(next_label)


@njit_stable(parallel=True)
def _label_chunks(
    keys: npt.NDArray[np.int64],
    labels: npt.NDArray[np.integer[Any]],
    first_rows: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    gave_up: npt.NDArray[np.int64],
) -> None:
    """Label every chunk of the rows by itself, a thread and a table each.

    The labels of a chunk count from zero and the first rows from the start of
    the chunk; ``first_rows`` has a row per chunk, as long as the labels a
    chunk may hand out.  One chunk per thread and not several: every chunk
    pays for a table of its own and for its share of the merge.
    """
    n_chunks = first_rows.shape[0]
    cap = first_rows.shape[1]
    rows = keys.shape[0]
    for c in nb.prange(n_chunks):
        start = c * rows // n_chunks
        stop = (c + 1) * rows // n_chunks
        counts[c] = _label_keys_into(keys[start:stop], labels[start:stop], first_rows[c], cap, gave_up)


@njit_stable
def _merge_chunks(
    keys: npt.NDArray[np.int64],
    first_rows: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    merged_labels: npt.NDArray[np.int64],
    first_row: npt.NDArray[np.int64],
) -> int:
    """Label the distinct values of the chunks, in the order of the chunks.

    A value appears first in the first chunk that holds it, and within a chunk
    the labels count in the order of the first appearance already - so the
    chunks in their order, each in the order of its labels, is the order of the
    first appearance in the whole column.  ``merged_labels`` answers the label
    of the column for every label of every chunk, ``first_row`` the row every
    label of the column appeared in first.
    """
    n_chunks = first_rows.shape[0]
    rows = keys.shape[0]
    size = _MIN_TABLE_SLOTS
    while _MAX_LOAD_DEN * counts.sum() > _MAX_LOAD_NUM * size:
        size *= 2
    mask = size - 1
    table = np.zeros((size, 2), dtype=np.uint64)
    next_label = 0
    for c in range(n_chunks):
        start = c * rows // n_chunks
        for local in range(counts[c]):
            row = start + first_rows[c, local]
            key = keys[row]
            slot = np.int64(hash_key(key) & mask)
            while True:
                lab = table[slot, 1]
                if lab == 0:
                    next_label += 1
                    table[slot, 0] = np.uint64(key)
                    table[slot, 1] = np.uint64(next_label)
                    first_row[next_label - 1] = row
                    lab = np.uint64(next_label)
                    break
                if table[slot, 0] == np.uint64(key):
                    break
                slot = (slot + 1) & mask
            merged_labels[c, local] = np.int64(lab - 1)
    return next_label


@njit_stable(parallel=True)
def _renumber_chunks(labels: npt.NDArray[np.integer[Any]], merged_labels: npt.NDArray[np.int64]) -> None:
    """Replace the labels of the chunks by the labels of the column, every thread in its chunk."""
    n_chunks = merged_labels.shape[0]
    rows = labels.shape[0]
    for c in nb.prange(n_chunks):
        of_chunk = merged_labels[c]
        for i in range(c * rows // n_chunks, (c + 1) * rows // n_chunks):
            labels[i] = of_chunk[labels[i]]


@njit_stable
def _label_rows(
    patterns: npt.NDArray[np.uint8],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
) -> int:
    """Label the rows of the byte matrix by their pattern, in one pass over the table.

    Every slot of the table holds the hash of the pattern and the label plus
    one; a slot with a zero label is empty.  Two patterns with the same hash are
    compared byte by byte, so a collision of the hashes costs a comparison and
    merges nothing.

    The pass gives up with a -1 where the table is three fifths full - the
    caller then hands a bigger table over and the pass continues where it
    stopped."""
    mask = table.shape[0] - 1
    width = patterns.shape[1]
    next_label = state[1]
    for j in range(state[0], patterns.shape[0]):
        key = np.uint64(hash_pattern(patterns[j], width))
        slot = np.int64(key & np.uint64(mask))
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if _MAX_LOAD_DEN * (next_label + 1) > _MAX_LOAD_NUM * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return _TABLE_FULL
                next_label += 1
                table[slot, 0] = key
                table[slot, 1] = np.uint64(next_label)
                first_row[next_label - 1] = j
                lab = np.uint64(next_label)
                break
            if table[slot, 0] == key and _rows_equal(patterns, first_row[lab - 1], j, width):
                break
            slot = (slot + 1) & mask
        labels[j] = np.int64(lab - 1)
    state[1] = next_label
    return int(next_label)


@njit_stable
def _rehash_keys(table: npt.NDArray[np.uint64], size: int) -> npt.NDArray[np.uint64]:
    """The table of the keys in a bigger one of the given size, with the same labels.

    Only the keys that are in the table move into the new one, so the work is
    the number of the distinct values and not the number of the rows.
    """
    new_table = np.zeros((size, 2), dtype=np.uint64)
    mask = size - 1
    for slot in range(table.shape[0]):
        lab = table[slot, 1]
        if lab == 0:
            continue
        key = table[slot, 0]
        target = np.int64(hash_key(int(np.int64(key))) & mask)
        while new_table[target, 1] != 0:
            target = (target + 1) & mask
        new_table[target, 0] = key
        new_table[target, 1] = lab
    return new_table


@njit_stable
def _rehash_patterns(table: npt.NDArray[np.uint64], size: int) -> npt.NDArray[np.uint64]:
    """The table of the patterns in a bigger one of the given size, with the same labels.

    The hash of a pattern does not depend on the size of the table, so the
    slots are only moved - and the patterns are not hashed again.
    """
    new_table = np.zeros((size, 2), dtype=np.uint64)
    mask = size - 1
    for slot in range(table.shape[0]):
        lab = table[slot, 1]
        if lab == 0:
            continue
        key = table[slot, 0]
        target = np.int64(key & np.uint64(mask))
        while new_table[target, 1] != 0:
            target = (target + 1) & mask
        new_table[target, 0] = key
        new_table[target, 1] = lab
    return new_table


@njit_stable
def _rows_equal(patterns: npt.NDArray[np.uint8], first: int, second: int, width: int) -> bool:
    """Whether the two rows of the byte matrix are the same pattern."""
    for column in range(width):
        if patterns[first, column] != patterns[second, column]:
            return False
    return True


@njit_stable
def _float_bits64(values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """The bits of the float64 values, as the keys of the hash labelling - see :func:`_fold_floats`."""
    bits = np.ascontiguousarray(values).view(np.int64).copy()
    _fold_floats(values, bits, _NAN_BITS_64)
    return bits


@njit_stable
def _float_bits32(values: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
    """The bits of the float32 values, as the keys of the hash labelling - see :func:`_fold_floats`."""
    bits = np.ascontiguousarray(values).view(np.int32).astype(np.int64)
    _fold_floats(values, bits, _NAN_BITS_32)
    return bits


@njit_stable
def _fold_floats(values: npt.NDArray[np.floating], bits: npt.NDArray[np.int64], nan_bits: int) -> None:
    """Fold the zeros and the nans of the floats onto one pattern each, in their bits.

    The negative and the positive zero share a value but not a bit pattern,
    and the bits of a nan carry a payload: without the folding the two zeros
    would have a label each, and so would every payload.
    """
    for i in range(values.shape[0]):
        value = values[i]
        if value == 0.0:
            bits[i] = 0
        elif value != value:  # a nan
            bits[i] = nan_bits


@njit_stable
def _complex_patterns128(values: npt.NDArray[np.complex128]) -> npt.NDArray[np.uint8]:
    """The complex128 values as the rows of a byte matrix: the bits of their two parts.

    The parts are folded as the floats are - the two zeros onto one pattern -
    and a nan in either part makes the value the one nan of the column, as
    numpy tells the complex values apart.
    """
    parts = np.ascontiguousarray(values).view(np.float64)
    bits = parts.view(np.int64).copy()
    _fold_complex(parts, bits, _NAN_BITS_64)
    return bits.view(np.uint8).reshape(values.shape[0], 16)


@njit_stable
def _complex_patterns64(values: npt.NDArray[np.complex64]) -> npt.NDArray[np.uint8]:
    """The complex64 values as the rows of a byte matrix: the bits of their two parts."""
    parts = np.ascontiguousarray(values).view(np.float32)
    bits = parts.view(np.int32).copy()
    _fold_complex(parts, bits, _NAN_BITS_32)
    return bits.view(np.uint8).reshape(values.shape[0], 8)


@njit_stable
def _fold_complex(parts: npt.NDArray[np.floating], bits: npt.NDArray[np.signedinteger], nan_bits: int) -> None:
    """Fold the zeros and the nans of the parts onto one pattern each, in the bits.

    The parts and their bits lie side by side: the real one and the imaginary
    one of a value follow each other.
    """
    for i in range(parts.shape[0] // 2):
        real = parts[2 * i]
        imag = parts[2 * i + 1]
        if real != real or imag != imag:
            bits[2 * i] = nan_bits
            bits[2 * i + 1] = nan_bits
        else:
            if real == 0.0:
                bits[2 * i] = 0
            if imag == 0.0:
                bits[2 * i + 1] = 0


@njit_stable
def _byte_patterns(values: npt.NDArray[np.generic], width: int) -> npt.NDArray[np.uint8]:
    """The values as the rows of a byte matrix, one row per value."""
    contiguous = np.ascontiguousarray(values)
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], width)
