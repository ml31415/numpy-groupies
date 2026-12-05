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

The table is not a general replacement for sorting.  Measured over 1.2 million
rows against the labelling of the numpy backend, it wins where the values
repeat - ten distinct integers in 3 ms against 70 ms, a thousand distinct
floats in 7 ms against 143 ms, a thousand distinct strings of eight characters
in 56 ms against 393 ms - and where the sort has work to do: integers that are
all distinct, in a random order, take 111 ms against 213 ms.  A column that is
sorted already and holds every value once is the case of the sort, which finds
nothing to do there: 30 ms, where the table takes its 109 ms all the same.

The labels are the ones of the aggregations of the package: non-negative,
dense and the same for the same values in every process.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.hashing import hash_key, hash_pattern
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numpy.labeling import Factorization, sort_labels
from numpy_groupies.npg_numpy.labeling import to_labels as to_labels_np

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
    then count in it, and the values of the labels are sorted as well.  Only
    the distinct values are sorted then, not the rows.

    Every dtype the numpy backend labels is labelled here, with the same
    labels: see the module docstring for the way each of them is told apart.
    From jitted code the function takes the dtypes numba has a type for.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError("the values must be a 1d array.")
    kind = arr.dtype.kind
    width = arr.dtype.itemsize
    if kind in "iub":
        labels, first_row, count = _label_keys(arr.astype(np.int64, copy=False))
    elif kind in "mM":
        labels, first_row, count = _label_keys(arr.view(np.int64))
    elif kind == "f" and width == 8:
        labels, first_row, count = _label_keys(_float_bits64(arr))
    elif kind == "f" and width <= 4:
        # a float16 is widened: numba has no type for it, and every one of its
        # values is a float32 with the same equalities
        labels, first_row, count = _label_keys(_float_bits32(arr.astype(np.float32, copy=False)))
    elif kind == "c" and width == 16:
        labels, first_row, count = _label_patterns(_complex_patterns128(arr))
    elif kind == "c" and width == 8:
        labels, first_row, count = _label_patterns(_complex_patterns64(arr))
    elif kind in "SU":
        labels, first_row, count = _label_patterns(_byte_patterns(arr, width))
    else:
        # the objects, which numba cannot read and the numpy backend hashes,
        # and the dtypes without a numba type
        return to_labels_np(arr, sort=sort)
    # the value of every label is the value it appeared with first
    uniques = arr[first_row[:count]]
    if sort:
        labels, uniques = sort_labels(labels, uniques)
    return Factorization(labels=labels, uniques=uniques)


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
    table is allocated there and the kernel runs there.  The answer is the one
    of the python entry, the labels and the values of the labels.
    """
    if not isinstance(values, nb.types.Array) or values.ndim != 1:
        raise nb.errors.TypingError("to_labels: the values must be a 1d array.")
    dtype = nb.np.numpy_support.as_dtype(values.dtype)
    kind = dtype.kind
    width = dtype.itemsize
    body: Callable[..., Factorization]
    if kind in "iub":

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_keys(values.astype(np.int64))
            return _answer(labels, values[first_row[:count]], sort)

    elif kind in "mM":

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_keys(values.view(np.int64))
            uniques = values[first_row[:count]]
            if sort:
                # numba does not order dates: the ticks do, with the NaT - the
                # smallest tick - wrapped to the largest, so that it comes last
                # as numpy sorts it
                order = np.argsort(uniques.view(np.int64) - 1)
                return Factorization(_rank_of(order)[labels], uniques[order])
            return Factorization(labels, uniques)

    elif kind == "f" and width == 8:

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_keys(_float_bits64(values))
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "f" and width == 4:

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_keys(_float_bits32(values))
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "c" and width == 16:

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_patterns(_complex_patterns128(values))
            return _answer(labels, values[first_row[:count]], sort)

    elif kind == "c" and width == 8:

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_patterns(_complex_patterns64(values))
            return _answer(labels, values[first_row[:count]], sort)

    elif kind in "SU":

        def body(values: Any, sort: bool = False) -> Factorization:
            labels, first_row, count = _label_patterns(_byte_patterns(values, width))
            return _answer(labels, values[first_row[:count]], sort)

    else:
        raise nb.errors.TypingError(f"to_labels: no labelling of {dtype!r} values in jitted code.")
    return body


@register_overload(factorize)
def _factorize_overload(values: Any, sort: bool = False) -> Callable[..., Factorization]:
    """The jitted body of the pandas name - the one of :func:`to_labels`."""

    def body(values: Any, sort: bool = False) -> Factorization:
        return to_labels(values, sort=sort)

    return body


@njit_stable
def _answer(labels: npt.NDArray[np.int64], uniques: npt.NDArray[np.generic], sort: bool) -> Factorization:
    """The answer of the labelling to a jitted caller, in the order it asks for.

    The sorted order counts the labels in the sorted order of their values -
    the nan last, as numpy sorts it.
    """
    if sort:
        order = np.argsort(uniques)
        return Factorization(_rank_of(order)[labels], uniques[order])
    return Factorization(labels, uniques)


@njit_stable
def _rank_of(order: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """The place of every position in the order - the order undone."""
    rank = np.empty(order.shape[0], dtype=np.int64)
    for i in range(order.shape[0]):
        rank[order[i]] = i
    return rank


@njit_stable
def _label_keys(keys: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Label the keys by their value, in a table that grows with the distinct ones.

    The labels and the first row of every label come back, so that the values
    of the labels can be answered without a second pass.
    """
    rows = keys.shape[0]
    labels = np.empty(rows, dtype=np.int64)
    size = _MIN_TABLE_SLOTS
    # the first row of every label: there are no more labels than rows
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
    A fifth of the slots stays empty, which ends every probe.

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
