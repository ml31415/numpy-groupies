"""The hashes of the numba implementation, for the hash tables of the labelling, the
distinct count and the mode: :func:`hash_key` mixes a 64 bit key,
:func:`hash_value` hashes a number, :func:`hash_pattern` the bytes of a
pattern, :func:`hash_code_points` a string with the multipliers of
:func:`make_position_multipliers`; :func:`rows_equal` compares two rows whose
hashes met.  None depends on the process or the machine.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable

__all__ = ["hash_code_points", "hash_key", "hash_pattern", "hash_value", "make_position_multipliers", "rows_equal"]

# the constants of the murmur3 (the 64 bit variant, the 128 bit output)
_MURMUR_C1 = np.uint64(0x87C37B91114253D5)
_MURMUR_C2 = np.uint64(0x4CF5AD432745937F)
_MURMUR_SEED = np.uint64(0)


@njit_stable
def hash_key(key: int) -> int:
    """The hash of a 64 bit key, mixed so that every bit reaches the low bits
    the table takes as the slot (a whole-number float has its bits in the high
    half only): xor-shift, one multiplication, xor-shift - half of the murmur3
    finalizer with a multiplier of its own.  It found the slots after 1.0 to
    3.0 probes on keys of every kind, where a single multiplication needed
    thousands for multiples of 2**45.
    """
    h = key ^ (key >> 33)
    h *= -1101885738449202979  # 0xF0B550C248AA90DD
    h ^= h >> 29
    return h


# the bits of -0.0 - the two zeros are one value, so they have one hash
_NEGATIVE_ZERO_BITS = np.int64(-9223372036854775808)

# the golden ratio of the 64 bits, an odd constant: the hash of the imaginary
# part is spread with it before the two parts are mixed, so that a value and
# its mirror (1+2j, 2+1j) do not meet in one slot; and the positions of a
# string with it into their multipliers
_GOLDEN_RATIO = -7046029254386353131  # 0x9E3779B97F4A7C15


@njit_stable
def _float_bits(v: Any) -> int:
    """The bits of a float, the two zeros on the same bits."""
    bits = np.float64(v).view(np.int64)
    if bits == _NEGATIVE_ZERO_BITS:
        return 0
    return int(bits)


@njit_stable
def hash_value(v: Any) -> int:
    """The hash of a number, the same for equal values: a float by its bits,
    a complex value by the bits of both parts, an integer as it is, mixed by
    :func:`hash_key`."""
    if isinstance(v, (complex, np.complex64, np.complex128)):
        return hash_key(_float_bits(v.real) ^ (hash_key(_float_bits(v.imag)) * _GOLDEN_RATIO))
    if isinstance(v, (float, np.float32, np.float64)):
        return hash_key(_float_bits(v))
    return hash_key(int(np.int64(v)))


@njit_stable
def make_position_multipliers(width: int) -> npt.NDArray[np.uint64]:
    """The multipliers of the ``width`` positions of a string for
    :func:`hash_code_points`: the multiples of the golden ratio mixed by
    :func:`hash_key`, so that the positions differ in all their bits, and
    odd, so that a code point changed at one position always changes the
    sum.  Made once for a column, not for every string.
    """
    multipliers = np.empty(width, np.uint64)
    for c in range(width):
        multipliers[c] = np.uint64(hash_key((c + 1) * _GOLDEN_RATIO) | 1)
    return multipliers


@njit_stable
def hash_code_points(code_points: npt.NDArray[np.uint32], row: int, multipliers: npt.NDArray[np.uint64]) -> int:
    """The hash of a string, a row of a matrix of code points: the sum of its
    code points, each times the multiplier of its position, mixed by
    :func:`hash_key`.

    The products do not wait for each other, so the sum over the whole width
    of a wide dtype runs in vector registers, not in one chain of
    multiplications; the nuls that pad a short string add nothing to it.
    """
    h = np.uint64(0)
    for c in range(code_points.shape[1]):
        h += np.uint64(code_points[row, c]) * multipliers[c]
    return hash_key(int(np.int64(h)))


@njit_stable
def rows_equal(rows: npt.NDArray[np.integer], first: int, second: int, width: int) -> bool:
    """Whether the first ``width`` entries of two rows of a matrix are the
    same: two byte patterns, or the code points of two strings."""
    for column in range(width):
        if rows[first, column] != rows[second, column]:
            return False
    return True


@njit_stable
def hash_pattern(row: npt.NDArray[np.uint8], width: int) -> int:
    """The hash of the first ``width`` bytes of a row: the first half of
    ``MurmurHash3_x64_128`` with the seed 0, the blocks read little endian on
    every machine; the tests hold it against the published test vectors.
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
    return int(np.int64(h1))


@njit_stable
def _rotl64(value: np.uint64, bits: int) -> np.uint64:
    """The value rotated to the left, the bits that fall out at the top."""
    return (value << np.uint64(bits)) | (value >> np.uint64(64 - bits))


@njit_stable
def _fmix64(value: np.uint64) -> np.uint64:
    """The finalizer of the murmur3, ``fmix64`` of the MurmurHash3 C++ source."""
    value ^= value >> np.uint64(33)
    value *= np.uint64(0xFF51AFD7ED558CCD)
    value ^= value >> np.uint64(33)
    value *= np.uint64(0xC4CEB9FE1A85EC53)
    value ^= value >> np.uint64(33)
    return value


@njit_stable
def _read_block(row: npt.NDArray[np.uint8], start: int) -> np.uint64:
    """The eight bytes of the row from the column on, little endian, as they are."""
    value = np.uint64(0)
    for offset in range(8):
        value |= np.uint64(row[start + offset]) << np.uint64(offset * 8)
    return value
