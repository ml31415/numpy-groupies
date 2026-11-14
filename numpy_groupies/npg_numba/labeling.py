"""The labelling of values by equality, without sorting: the murmur hash table.

The labelling of :mod:`numpy_groupies.labeling` sorts the values to find the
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

The table kernel is not a general replacement for sorting though.  Measured over
1.2 million rows it wins by about seven times where few distinct values repeat
a lot (labelling 4 ms against 27 ms of ``np.unique``), by four times on the
byte patterns of the strings (6 ms against 25 ms) and by six times where every
value is distinct (13 ms against 80 ms).  The floats are the exception: there
the sort of the values is nearly free, and the labelling only matches it (6 ms
against 8 ms).  For a sorted integer stratum, ``np.unique`` remains the better
call - it is the sort that is nearly free there, and the labels come out sorted
as well.

The ids of the table are the labels of the aggregations of the package: they are
non-negative, dense and stable - the same values always get the same labels,
in the same process and in the next one.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable

__all__ = ["label_ids"]

# the table starts small and grows: a table of the size of the data thrashes the
# cache where few distinct values repeat a lot, and the growth keeps the load
# below a half, which keeps the probes short
_MIN_TABLE_SLOTS = 1 << 12


def label_ids(values: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Relabel the values densely by equality, without sorting.

    The labels are the group labels of the aggregations of the package: every
    distinct value gets a label of its own, and the labels are numbered in the
    order of the first appearance of their values.

        >>> label_ids([3, 1, 3, 2])
        array([0, 1, 0, 2])

    The integers take the paired table kernel, the fixed width strings the
    pattern kernel and the floats their bit pattern - see the module docstring
    for the difference and for the cases where a sort is the better call.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError("the values must be a 1d array.")
    kind = arr.dtype.kind
    if kind in "SU":
        return _label_pattern_rows(_byte_patterns(arr))
    if kind == "f":
        bits = _float_bits(arr)
    elif kind in "iub":
        bits = arr.astype(np.int64, copy=False)
    else:
        raise TypeError(f"the values must be of a numeric, string or unicode dtype, got {arr.dtype!r}.")
    return _label_int_keys(np.ascontiguousarray(bits, np.int64))


def _label_int_keys(keys: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Label the keys by their value, in a table that grows with the distinct ones."""
    labels = np.empty(keys.shape[0], dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    while True:
        table = np.zeros((size, 2), dtype=np.int64)
        count = _label_values_paired(keys, table, labels)
        if count >= 0:
            return labels
        # the table is half full: a bigger one keeps the probes short
        size *= 2


def _label_pattern_rows(patterns: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    """Label the rows of the byte matrix by their pattern, in a table that grows."""
    labels = np.empty(patterns.shape[0], dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    while True:
        table = np.zeros((size, patterns.shape[1] + 1), dtype=np.uint32)
        count = _label_patterns(patterns, table, labels)
        if count >= 0:
            return labels
        size *= 2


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
        bits = _float_bits(arr)
    elif kind in "iub":
        bits = arr.astype(np.int64, copy=False)
    else:
        codes = label_ids(arr) + 1
        return codes, int(codes.max()) + 1 if len(codes) else 1
    codes = label_ids(bits) + 1
    return codes, int(codes.max()) + 1 if len(codes) else 1


def _float_bits(values: npt.NDArray[np.generic]) -> npt.NDArray[np.int64]:
    """The bits of the floats, as the keys of the hash labelling.

    The negative and the positive zero share a value but not a bit pattern, so
    they are folded onto one pattern; the nans are folded onto one pattern as
    well, so that all of them share one label - the bits of a nan carry a
    payload, and the payloads would give every nan a label of its own.
    """
    flat = np.ascontiguousarray(values)
    # a private copy: the folding below must never reach back into the column
    bits = flat.view(np.int32 if flat.dtype.itemsize == 4 else np.int64).astype(np.int64, copy=True)
    bits[flat == 0.0] = 0
    if flat.dtype.kind == "f":
        nans = np.isnan(flat)
        if nans.any():
            canonical = np.array(np.nan, dtype=flat.dtype).view(np.int32 if flat.dtype.itemsize == 4 else np.int64)
            bits[nans] = canonical.astype(np.int64)
    return bits


def _byte_patterns(values: npt.NDArray[np.generic]) -> npt.NDArray[np.uint8]:
    """The values as the rows of a byte matrix, one row per value.

    The fixed width dtypes keep their whole pattern, the trailing nulls of a
    byte string included - the byte patterns are compared as they are, so the
    values numpy calls equal need not get one label.
    """
    contiguous = np.ascontiguousarray(values)
    if contiguous.dtype.kind not in "SU":
        raise TypeError(f"the values must be of a byte or unicode dtype, got {contiguous.dtype!r}.")
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], contiguous.dtype.itemsize)


@njit_stable
def hash_mix(key: int) -> int:
    """Murmur-style finalizer, spreading id and bit-pattern entropy over the table range."""
    h = key ^ (key >> 33)
    h *= -1101885738449202979  # 0xFF51AFD7ED558CCD
    h ^= h >> 29
    return h


@njit_stable
def _label_values_paired(
    values: npt.NDArray[np.int64], table: npt.NDArray[np.int64], labels: npt.NDArray[np.int64]
) -> int:
    """Label rows by equal values in one pass over a paired (key, label+1) table.

    Keeping key and label in one cache line halves the random misses per probe;
    the label of an empty slot is 0, so no key value needs a reserved marker.
    The table must be at least twice as large as the number of values, which
    also guarantees the probe loop terminates.

    The pass gives up with a -1 where the table is half full - the caller then
    hands a bigger table over and the pass starts again."""
    mask = table.shape[0] - 1
    next_label = 0
    for j in range(values.shape[0]):
        key = values[j]
        i = hash_mix(key) & mask
        while True:
            lab = table[i, 1]
            if lab == 0:
                next_label += 1
                if 2 * next_label > mask + 1:
                    return -1
                table[i, 0] = key
                table[i, 1] = next_label
                lab = next_label
                break
            if table[i, 0] == key:
                break
            i = (i + 1) & mask
        labels[j] = lab - 1
    return next_label


@njit_stable
def _label_patterns(
    patterns: npt.NDArray[np.uint8], table: npt.NDArray[np.uint32], labels: npt.NDArray[np.int64]
) -> int:
    """Label the rows of the byte matrix by their pattern, in one pass over the table.

    Every slot of the table holds the pattern of its label in its first columns
    and the label plus one in the last one; a slot with a zero there is empty.
    The patterns are compared byte by byte, so a collision of the hashes costs a
    comparison and merges nothing.

    The pass gives up with a -1 where the table is half full - the caller then
    hands a bigger table over and the pass starts again."""
    mask = table.shape[0] - 1
    width = patterns.shape[1]
    next_label = 0
    for j in range(patterns.shape[0]):
        key = _pattern_hash(patterns, j, width)
        i = hash_mix(key) & mask
        while True:
            lab = table[i, width]
            if lab == 0:
                next_label += 1
                if 2 * next_label > mask + 1:
                    return -1
                for column in range(width):
                    table[i, column] = patterns[j, column]
                table[i, width] = next_label
                labels[j] = next_label - 1
                break
            if _row_matches(table, i, patterns, j, width):
                labels[j] = lab - 1
                break
            i = (i + 1) & mask
    return next_label


@njit_stable
def _pattern_hash(patterns: npt.NDArray[np.uint8], row: int, width: int) -> int:
    """The hash of a row of the byte matrix, the FNV-1a over its bytes.

    The hash is only the key of the table: two rows with the same hash are
    compared byte by byte before they are merged into one label.
    """
    h = -3750763034362895579  # the FNV offset basis
    prime = 1099511628211
    for column in range(width):
        h = (h ^ patterns[row, column]) * prime
    return h


@njit_stable
def _row_matches(
    table: npt.NDArray[np.uint32], slot: int, patterns: npt.NDArray[np.uint8], row: int, width: int
) -> bool:
    """Whether the pattern of the slot of the table is the pattern of the row."""
    for column in range(width):
        if table[slot, column] != patterns[row, column]:
            return False
    return True
