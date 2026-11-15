"""The labelling of values by equality, without sorting: the hash table.

The labelling of :mod:`numpy_groupies.npg_numpy.labeling` sorts the values to find the
distinct ones - the price of a sort, paid over and over where the same values
are labelled again and again.  This module labels the values by their equality
alone, in one pass over them, with a hash table of the murmur flavour:

- the integers take the fast paired table kernel: for already sorted strata,
  which is the usual input, this reproduces
  ``np.unique(values, return_inverse=True)[1]`` exactly.  For unsorted input the
  labels only differ in the order of first appearance, which the equality based
  aggregation consumers do not care about.
- the fixed width byte and unicode columns (the ``|S``/``<U`` dtypes the
  container reads the parquet files into) are labelled by their whole byte
  pattern, so no hashing collision can merge distinct values.
- the float columns are labelled by their bit pattern, so that the equality
  stays exact: ``0.5`` and ``0.7`` do not merge into one label, the negative
  and the positive zero do - they are one value - and ``nan`` sits on a label of
  its own, away from every real value.

The hashes are in :mod:`numpy_groupies.npg_numba.hashing`; the table they land
in is a paired (key, label) table that grows with the number of the distinct
values, and only those move into the bigger table when it grows.

The table kernel is not a general replacement for sorting though.  Measured over
1.2 million rows of integers it wins by about eight times where few distinct
values repeat a lot (4 ms against 68 ms of the numpy labelling) and by about
four times where the distinct values are many (14 ms against 139 ms).  Where
every value is distinct the table has to hold all of them, and the sort of
numpy is the faster one there (75 ms against 133 ms).  The strings are the
exception as well: there the sort of numpy is the faster one (6 ms against
15 ms for 200 000 distinct strings), so the strings are labelled by numpy.
For a sorted integer stratum, ``np.unique`` remains the better call - it is the
sort that is nearly free there, and the labels come out sorted as well.

The ids of the table are the labels of the aggregations of the package: they are
non-negative, dense and stable - the same values always get the same labels,
in the same process and in the next one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.hashing import hash_key, hash_pattern
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numpy.labeling import Factorization

__all__ = ["factorize", "to_labels"]

# the table starts small and grows: a table of the size of the data thrashes the
# cache where few distinct values repeat a lot, and the growth keeps the load
# below four fifths, which keeps the probes short
_MIN_TABLE_SLOTS = 1 << 12

# the bits of the canonical nan, the one every nan is folded onto
_NAN_BITS_64 = 9221120237041090560  # 0x7FF8000000000000
_NAN_BITS_32 = 2143289344  # 0x7FC00000


def to_labels(values: npt.ArrayLike, *, sort: bool = False) -> Factorization:
    """Label the values densely by equality, without sorting.

    The labels are the group labels of the aggregations of the package: every
    distinct value gets a label of its own, and the labels are numbered in the
    order of the first appearance of their values - the order
    :func:`numpy_groupies.npg_numpy.labeling.to_labels` counts them in as well.

        >>> to_labels([3, 1, 3, 2]).labels
        array([0, 1, 0, 2])

    The ``sort`` asks for the sorted order of the values instead - the labels
    then count in it, and the values of the labels are sorted as well.

    The integers take the paired table kernel, the fixed width strings the
    pattern kernel and the floats their bit pattern - see the module docstring
    for the difference and for the cases where a sort is the better call.

    The byte strings are an exception to the equality of the values: they are
    labelled by their whole pattern, so two byte strings that numpy calls equal
    - the ones that differ in their trailing nulls alone - get a label each.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError("the values must be a 1d array.")
    kind = arr.dtype.kind
    if kind in "SU":
        patterns = _byte_patterns(arr, arr.dtype.itemsize)
        labels, first_row, count = _label_patterns(patterns)
    elif kind == "f":
        # the bits of the floats are the keys of the hash labelling: the
        # folding of the zeros and the nans happens in one compiled pass
        bits = _float_bits32(arr) if arr.dtype.itemsize == 4 else _float_bits64(arr)
        labels, first_row, count = _label_keys(bits)
    elif kind in "iub":
        labels, first_row, count = _label_keys(arr.astype(np.int64, copy=False))
    else:
        raise TypeError(f"the values must be of a numeric, string or unicode dtype, got {arr.dtype!r}.")
    # the value of every label is the value it appeared with first
    return _answer(labels, arr[first_row[:count]], sort)


@njit_stable
def _sort_labels(
    labels: npt.NDArray[np.int64], uniques: npt.NDArray[np.generic]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.generic]]:
    """The labels counted in the sorted order of their values.

    The labels of the answer count in the sorted order of the values, and the
    values of the labels are sorted as well - the order
    :func:`numpy_groupies.npg_numpy.labeling.to_labels` answers them in.
    """
    order = np.argsort(uniques)
    rank = np.empty(order.shape[0], dtype=np.int64)
    for i in range(order.shape[0]):
        rank[order[i]] = i
    return rank[labels], uniques[order]


def factorize(values: npt.ArrayLike, *, sort: bool = False) -> Factorization:
    """Label the values by their equality - :func:`to_labels` under the name of pandas.

    ``pandas.factorize`` labels the values the same way, the labels counting in
    the order of the first appearance; the name is kept for the pandas users,
    the function of the package is :func:`to_labels`.
    """
    return to_labels(values, sort=sort)


@register_overload(to_labels)
def _to_labels_overload(values: Any, sort: bool = False) -> Callable[..., Factorization]:
    """The jitted body of the labelling - one per dtype.

    A jitted caller gets the labels without leaving the compiled code: the
    table is allocated there and the kernel runs there.  The answer is the same
    as the one of the python entry, the labels and the values of the labels.
    """
    dtype = nb.np.numpy_support.as_dtype(values.dtype)
    if dtype.kind == "f":
        if dtype.itemsize == 4:

            def _to_labels_body(values: Any, sort: bool = False) -> Factorization:
                labels, first_row, count = _label_keys(_float_bits32(values))
                return _answer(labels, values[first_row[:count]], sort)

        else:

            def _to_labels_body(values: Any, sort: bool = False) -> Factorization:
                labels, first_row, count = _label_keys(_float_bits64(values))
                return _answer(labels, values[first_row[:count]], sort)

    elif dtype.kind in "iub":

        def _to_labels_body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_keys(values.astype(np.int64))
            return _answer(labels, values[first_row[:count]], sort)

    else:
        width = dtype.itemsize

        def _to_labels_body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_patterns(_byte_patterns(values, width))
            return _answer(labels, values[first_row[:count]], sort)

    return _to_labels_body


@njit_stable
def _answer(labels: npt.NDArray[np.int64], uniques: npt.NDArray[np.generic], sort: bool = False) -> Factorization:
    """The answer of the labelling - the labels and the values of the labels.

    The sorted order is asked for by the caller, and the labels are then
    counted in the sorted order of their values.
    """
    if sort:
        labels, uniques = _sort_labels(labels, uniques)
    return Factorization(labels, uniques)


def _column_codes(values: npt.ArrayLike) -> tuple[npt.NDArray[np.int64], int]:
    """Code every distinct value of one column with a positive number of its own.

    Numeric columns go through the hash labelling, float columns by their bit
    pattern so that equality stays exact and NaN keeps a code of its own, away
    from any real value.  Fixed-width byte and unicode columns (the ``|S``/``<U``
    dtypes the container reads parquet into) are labelled by their whole byte
    pattern, so no hashing collision can merge distinct values."""
    arr = np.asanyarray(values)
    kind = arr.dtype.kind
    if kind == "f" and arr.dtype.itemsize in (4, 8):
        bits = _float_bits32(arr) if arr.dtype.itemsize == 4 else _float_bits64(arr)
    elif kind in "iub":
        bits = arr.astype(np.int64, copy=False)
    else:
        codes = to_labels(arr).labels + 1
        return codes, int(codes.max()) + 1 if len(codes) else 1
    codes = to_labels(bits).labels + 1
    return codes, int(codes.max()) + 1 if len(codes) else 1


@njit_stable
def _label_keys(keys: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Label the keys by their value, in a table that grows with the distinct ones.

    The labels and the first row of every label come back, so that the values
    of the labels can be answered without a second pass.
    """
    rows = keys.shape[0]
    labels = np.empty(rows, dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    # the first row of every label: one per row, so that the array is big
    # enough for every label the table can hold
    first_row = np.empty(rows, dtype=np.int64)
    table = np.zeros((size, 2), dtype=np.uint64)
    # the row the pass stopped at, so that it continues where it left off
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_values(keys, table, labels, first_row, state)
        if count >= 0:
            return labels, first_row, count
        # the table is full enough: a bigger one keeps the probes short.  Only
        # the distinct keys move into it, so the work is the number of them and
        # not the number of the rows
        size *= 2
        table = _rehash_keys(table, size)
        first_row = np.concatenate((first_row, np.zeros(size, dtype=np.int64)))


@njit_stable
def _label_patterns(
    patterns: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Label the rows of the byte matrix by their pattern, in a table that grows.

    The labels and the first row of every label come back, so that the values
    of the labels can be answered without a second pass.
    """
    rows = patterns.shape[0]
    labels = np.empty(rows, dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    first_row = np.empty(rows, dtype=np.int64)
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_rows(patterns, table, labels, first_row, state)
        if count >= 0:
            return labels, first_row, count
        size *= 2
        table = _rehash_patterns(table, size)
        first_row = np.concatenate((first_row, np.zeros(size, dtype=np.int64)))


@njit_stable
def _label_values(
    keys: npt.NDArray[np.int64],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.int64],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
) -> int:
    """Label rows by equal values in one pass over a paired (key, label+1) table.

    Keeping key and label in one cache line halves the random misses per probe;
    the label of an empty slot is 0, so no key value needs a reserved marker.
    The table must be at least twice as large as the number of values, which
    also guarantees the probe loop terminates.

    The pass gives up with a -1 where the table is four fifths full - the
    caller then hands a bigger table over and the pass continues where it
    stopped."""
    mask = table.shape[0] - 1
    next_label = state[1]
    for j in range(state[0], keys.shape[0]):
        key = keys[j]
        slot = np.int64(hash_key(key) & mask)
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if 5 * (next_label + 1) > 4 * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return -1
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


@njit_stable
def _label_rows(
    patterns: npt.NDArray[np.uint8],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.int64],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
) -> int:
    """Label the rows of the byte matrix by their pattern, in one pass over the table.

    Every slot of the table holds the hash of the pattern and the label plus
    one; a slot with a zero label is empty.  Two patterns with the same hash are
    compared byte by byte, so a collision of the hashes costs a comparison and
    merges nothing.

    The pass gives up with a -1 where the table is four fifths full - the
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
                if 5 * (next_label + 1) > 4 * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return -1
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
    """The table of the keys, twice as big, with the same labels.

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
    """The table of the patterns, twice as big, with the same labels.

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
    """The bits of the float64 values, as the keys of the hash labelling.

    The negative and the positive zero share a value but not a bit pattern, so
    they are folded onto one pattern; the nans are folded onto one pattern as
    well, so that all of them share one label - the bits of a nan carry a
    payload, and the payloads would give every nan a label of its own.
    """
    rows = values.shape[0]
    bits = np.ascontiguousarray(values).view(np.int64).astype(np.int64)
    for i in range(rows):
        value = values[i]
        if value == 0.0:
            bits[i] = 0
        elif value != value:  # a nan
            bits[i] = _NAN_BITS_64
    return bits


@njit_stable
def _float_bits32(values: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
    """The bits of the float32 values, as the keys of the hash labelling."""
    rows = values.shape[0]
    bits = np.ascontiguousarray(values).view(np.int32).astype(np.int64)
    for i in range(rows):
        value = values[i]
        if value == 0.0:
            bits[i] = 0
        elif value != value:  # a nan
            bits[i] = _NAN_BITS_32
    return bits


@njit_stable
def _byte_patterns(values: npt.NDArray[np.generic], width: int) -> npt.NDArray[np.uint8]:
    """The values as the rows of a byte matrix, one row per value."""
    contiguous = np.ascontiguousarray(values)
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], width)
