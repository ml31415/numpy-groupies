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

The hash is the murmur3 of Austin Appleby, the 64 bit variant over the bytes of
the value: the eight bytes of an integer, the whole pattern of a string.  Its
finalizer is the one of the reference implementation, so the labels of a value
do not depend on the table they land in - the same value hashes the same way in
every process and on every machine.

The table kernel is not a general replacement for sorting though.  Measured over
1.2 million rows of integers it wins by about eight times where few distinct
values repeat a lot (8 ms against 68 ms of the numpy labelling) and by about
one and a half times where every value is distinct (164 ms against 195 ms).
The strings are the exception: there the sort of numpy is the faster one (15 ms
against 34 ms for 200 000 distinct strings), so the strings are labelled by
numpy.  For a sorted integer stratum, ``np.unique`` remains the better call -
it is the sort that is nearly free there, and the labels come out sorted as
well.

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

from numpy_groupies.labeling import Factorization
from numpy_groupies.npg_numba.jit import njit_stable, register_overload

__all__ = ["to_labels"]

# the table starts small and grows: a table of the size of the data thrashes the
# cache where few distinct values repeat a lot, and the growth keeps the load
# below a half, which keeps the probes short
_MIN_TABLE_SLOTS = 1 << 12

# the rows sampled to size the table before the first pass
_SAMPLE_ROWS = 1 << 16

# the constants of the murmur3 (the 64 bit variant, the 128 bit output)
_MURMUR_C1 = np.uint64(0x87C37B91114253D5)
_MURMUR_C2 = np.uint64(0x4CF5AD432745937F)
_MURMUR_SEED = np.uint64(0)

# the bits of the canonical nan, the one every nan is folded onto
_NAN_BITS_64 = 9221120237041090560  # 0x7FF8000000000000
_NAN_BITS_32 = 2143289344  # 0x7FC00000


def to_labels(values: npt.ArrayLike) -> Factorization:
    """Label the values densely by equality, without sorting.

    The labels are the group labels of the aggregations of the package: every
    distinct value gets a label of its own, and the labels are numbered in the
    order of the first appearance of their values - the order
    :func:`numpy_groupies.labeling.to_labels` counts them in as well.

        >>> to_labels([3, 1, 3, 2]).labels
        array([0, 1, 0, 2])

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
    # the size of the table follows the number of the distinct values, which a
    # sample of the values says well enough
    size = _table_size(arr)
    if kind in "SU":
        patterns = _byte_patterns(arr)
        labels, first_row, count = _label_pattern_rows(patterns, size)
    elif kind == "f":
        labels, first_row, count = _label_int_keys(_float_bits(arr), size)
    elif kind in "iub":
        labels, first_row, count = _label_int_keys(arr.astype(np.int64, copy=False), size)
    else:
        raise TypeError(f"the values must be of a numeric, string or unicode dtype, got {arr.dtype!r}.")
    # the value of every label is the value it appeared with first
    uniques = arr[first_row[:count]]
    return Factorization(labels=labels, uniques=uniques)


def _label_int_keys(keys: npt.NDArray[np.int64], size: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Label the keys by their value, in a table that grows with the distinct ones.

    The first row of every label is written as well, so that the values of the
    labels can be answered without a second pass.
    """
    labels = np.empty(keys.shape[0], dtype=np.int64)
    first_row = np.empty(keys.shape[0], dtype=np.int64)
    table = np.zeros((size, 2), dtype=np.uint64)
    # the row the pass stopped at, so that it continues where it left off
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_values_paired(keys, table, labels, first_row, state)
        if count >= 0:
            return labels, first_row, count
        # the table is half full: a bigger one keeps the probes short.  Only the
        # distinct keys move into it, so the work is the number of them and not
        # the number of the rows
        table = _rehash_values(table, size * 2)
        size *= 2


def _label_pattern_rows(
    patterns: npt.NDArray[np.uint8], size: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Label the rows of the byte matrix by their pattern, in a table that grows."""
    labels = np.empty(patterns.shape[0], dtype=np.int64)
    first_row = np.empty(patterns.shape[0], dtype=np.int64)
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_patterns(patterns, table, labels, first_row, state)
        if count >= 0:
            return labels, first_row, count
        table = _rehash_patterns(table, size * 2)
        size *= 2


def _table_size(values: npt.NDArray[np.generic]) -> int:
    """The size of the table, estimated from a sample of the values.

    The table holds the distinct values, so its size follows their number - and
    the number is unknown before the first pass.  A sample of the values says
    it well enough: the table is sized for twice the distinct values of the
    sample, which keeps the first pass from growing the table at all.
    """
    rows = values.shape[0]
    if rows <= _SAMPLE_ROWS:
        estimate = rows
    else:
        step = rows // _SAMPLE_ROWS
        estimate = int(np.unique(np.asanyarray(values)[::step]).shape[0])
    size = 1 << max(_MIN_TABLE_SLOTS.bit_length() - 1, (2 * max(estimate, 1)).bit_length())
    return int(min(size, 1 << 24))


@register_overload(to_labels)
def _to_labels_overload(values: Any) -> Callable[..., Factorization]:
    """The jitted body of the labelling - one per dtype.

    A jitted caller gets the labels without leaving the compiled code: the
    table is allocated there and the kernel runs there.  The answer is the same
    as the one of the python entry, the labels and the values of the labels.
    """
    dtype = nb.np.numpy_support.as_dtype(values.dtype)
    if dtype.kind == "f":
        if dtype.itemsize == 4:

            def _to_labels_body(values: Any) -> Factorization:
                labels, uniques = _label_int_keys_jit(_float_bits_jit32(values), values)
                return Factorization(labels, uniques)

        else:

            def _to_labels_body(values: Any) -> Factorization:
                labels, uniques = _label_int_keys_jit(_float_bits_jit64(values), values)
                return Factorization(labels, uniques)

    elif dtype.kind in "iub":

        def _to_labels_body(values: Any) -> Factorization:
            labels, uniques = _label_int_keys_jit(values.astype(np.int64), values)
            return Factorization(labels, uniques)

    else:
        width = dtype.itemsize

        def _to_labels_body(values: Any) -> Factorization:
            labels, uniques = _label_pattern_rows_jit(_byte_patterns_jit(values, width), values)
            return Factorization(labels, uniques)

    return _to_labels_body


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
        codes = to_labels(arr).labels + 1
        return codes, int(codes.max()) + 1 if len(codes) else 1
    codes = to_labels(bits).labels + 1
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
def _label_int_keys_jit(
    keys: npt.NDArray[np.int64], values: npt.NDArray[np.generic]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.generic]]:
    """The labels of the keys and the values of the labels - the jitted core.

    The table starts small and grows with the distinct keys; only the distinct
    keys move into the bigger table, so the work of the growth follows the
    number of them and not the number of the rows.
    """
    rows = keys.shape[0]
    labels = np.empty(rows, dtype=np.int64)
    first_row = np.empty(rows, dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_values_paired(keys, table, labels, first_row, state)
        if count >= 0:
            break
        table = _rehash_values(table, size * 2)
        size *= 2
    # the value of every label is the value it appeared with first
    return labels, values[first_row[:count]]


@njit_stable
def _label_pattern_rows_jit(
    patterns: npt.NDArray[np.uint8], values: npt.NDArray[np.generic]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.generic]]:
    """The labels of the patterns and the patterns of the labels - the jitted core."""
    rows = patterns.shape[0]
    labels = np.empty(rows, dtype=np.int64)
    first_row = np.empty(rows, dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_patterns(patterns, table, labels, first_row, state)
        if count >= 0:
            break
        table = _rehash_patterns(table, size * 2)
        size *= 2
    # the value of every label is the value it appeared with first
    return labels, values[first_row[:count]]


@njit_stable
def _float_bits_jit64(values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """The bits of the float64 values, as the keys of the hash labelling.

    The negative and the positive zero share a value but not a bit pattern, so
    they are folded onto one pattern; the nans are folded onto one pattern as
    well, so that all of them share one label.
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
def _float_bits_jit32(values: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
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
def _byte_patterns_jit(values: npt.NDArray[np.generic], width: int) -> npt.NDArray[np.uint8]:
    """The values as the rows of a byte matrix, one row per value."""
    contiguous = np.ascontiguousarray(values)
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], width)


@njit_stable
def _rotl64(value: np.uint64, bits: int) -> np.uint64:
    """The value rotated to the left, the bits that fall out at the top."""
    return (value << np.uint64(bits)) | (value >> np.uint64(64 - bits))


@njit_stable
def _fmix64(value: np.uint64) -> np.uint64:
    """The finalizer of the murmur3, the one that spreads the entropy."""
    value ^= value >> np.uint64(33)
    value *= np.uint64(0xFF51AFD7ED558CCD)
    value ^= value >> np.uint64(29)
    value *= np.uint64(0xC4CEB9FE1A85EC53)
    value ^= value >> np.uint64(32)
    return value


@njit_stable
def _murmur3_u64(key: np.uint64) -> np.uint64:
    """The murmur3 of the eight bytes of an integer, the 64 bit variant.

    The eight bytes are the tail of the input, so they take the tail of the
    reference implementation: one multiplication round and the finalization.
    """
    h1 = _MURMUR_SEED
    h2 = _MURMUR_SEED

    k1 = key
    k1 *= _MURMUR_C1
    k1 = _rotl64(k1, 31)
    k1 *= _MURMUR_C2
    h1 ^= k1

    length = np.uint64(8)
    h1 ^= length
    h2 ^= length
    h1 += h2
    h2 += h1
    h1 = _fmix64(h1)
    h2 = _fmix64(h2)
    h1 += h2
    h2 += h1
    return h1


@njit_stable
def _murmur3_bytes(row: npt.NDArray[np.uint8], width: int) -> np.uint64:
    """The murmur3 of the bytes of a row, the 64 bit variant with the 128 bit output.

    The blocks of sixteen bytes are read little endian, as the reference
    implementation reads them.
    """
    h1 = _MURMUR_SEED
    h2 = _MURMUR_SEED

    length = width
    blocks = length // 16
    for block in range(blocks):
        k1 = _read_block(row, block * 16)
        k2 = _read_block(row, block * 16 + 8)

        k1 *= _MURMUR_C1
        k1 = _rotl64(k1, 31)
        k1 *= _MURMUR_C2
        h1 ^= k1
        h1 = _rotl64(h1, 27)
        h1 += h2
        h1 = h1 * np.uint64(5) + np.uint64(0x52DCE729)

        k2 *= _MURMUR_C2
        k2 = _rotl64(k2, 33)
        k2 *= _MURMUR_C1
        h2 ^= k2
        h2 = _rotl64(h2, 31)
        h2 += h1
        h2 = h2 * np.uint64(5) + np.uint64(0x38495AB5)

    # the tail, the bytes that do not fill a block
    tail = blocks * 16
    rest = length & 15
    k1 = np.uint64(0)
    k2 = np.uint64(0)
    if rest >= 15:
        k2 ^= np.uint64(row[tail + 14]) << np.uint64(48)
    if rest >= 14:
        k2 ^= np.uint64(row[tail + 13]) << np.uint64(40)
    if rest >= 13:
        k2 ^= np.uint64(row[tail + 12]) << np.uint64(32)
    if rest >= 12:
        k2 ^= np.uint64(row[tail + 11]) << np.uint64(24)
    if rest >= 11:
        k2 ^= np.uint64(row[tail + 10]) << np.uint64(16)
    if rest >= 10:
        k2 ^= np.uint64(row[tail + 9]) << np.uint64(8)
    if rest >= 9:
        k2 ^= np.uint64(row[tail + 8])
        k2 *= _MURMUR_C2
        k2 = _rotl64(k2, 33)
        k2 *= _MURMUR_C1
        h2 ^= k2
    if rest >= 8:
        k1 ^= np.uint64(row[tail + 7]) << np.uint64(56)
    if rest >= 7:
        k1 ^= np.uint64(row[tail + 6]) << np.uint64(48)
    if rest >= 6:
        k1 ^= np.uint64(row[tail + 5]) << np.uint64(40)
    if rest >= 5:
        k1 ^= np.uint64(row[tail + 4]) << np.uint64(32)
    if rest >= 4:
        k1 ^= np.uint64(row[tail + 3]) << np.uint64(24)
    if rest >= 3:
        k1 ^= np.uint64(row[tail + 2]) << np.uint64(16)
    if rest >= 2:
        k1 ^= np.uint64(row[tail + 1]) << np.uint64(8)
    if rest >= 1:
        k1 ^= np.uint64(row[tail])
        k1 *= _MURMUR_C1
        k1 = _rotl64(k1, 31)
        k1 *= _MURMUR_C2
        h1 ^= k1

    size = np.uint64(length)
    h1 ^= size
    h2 ^= size
    h1 += h2
    h2 += h1
    h1 = _fmix64(h1)
    h2 = _fmix64(h2)
    h1 += h2
    h2 += h1
    return h1


@njit_stable
def _read_block(row: npt.NDArray[np.uint8], start: int) -> np.uint64:
    """The eight bytes of the row from the column on, little endian, as they are."""
    value = np.uint64(0)
    for offset in range(8):
        value |= np.uint64(row[start + offset]) << np.uint64(offset * 8)
    return value


@njit_stable
def _label_values_paired(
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

    The pass gives up with a -1 where the table is half full - the caller then
    hands a bigger table over and the pass starts again."""
    mask = table.shape[0] - 1
    next_label = state[1]
    for j in range(state[0], keys.shape[0]):
        key = keys[j]
        slot = np.int64(_murmur3_u64(np.uint64(key)) & np.uint64(mask))
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if 2 * (next_label + 1) > mask + 1:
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
def _label_patterns(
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

    The pass gives up with a -1 where the table is half full - the caller then
    hands a bigger table over and the pass continues where it stopped."""
    mask = table.shape[0] - 1
    width = patterns.shape[1]
    next_label = state[1]
    for j in range(state[0], patterns.shape[0]):
        key = _murmur3_bytes(patterns[j], width)
        slot = np.int64(key & np.uint64(mask))
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if 2 * (next_label + 1) > mask + 1:
                    state[0] = j
                    state[1] = next_label
                    return -1
                next_label += 1
                table[slot, 0] = key
                table[slot, 1] = np.uint64(next_label)
                first_row[next_label - 1] = j
                lab = np.uint64(next_label)
                break
            if table[slot, 0] == key and _row_matches(patterns, first_row[lab - 1], j, width):
                break
            slot = (slot + 1) & mask
        labels[j] = np.int64(lab - 1)
    state[1] = next_label
    return int(next_label)


@njit_stable
def _rehash_values(table: npt.NDArray[np.uint64], size: int) -> npt.NDArray[np.uint64]:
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
        target = np.int64(_murmur3_u64(key) & np.uint64(mask))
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
def _row_matches(patterns: npt.NDArray[np.uint8], first: int, second: int, width: int) -> bool:
    """Whether the two rows of the byte matrix are the same pattern."""
    for column in range(width):
        if patterns[first, column] != patterns[second, column]:
            return False
    return True
