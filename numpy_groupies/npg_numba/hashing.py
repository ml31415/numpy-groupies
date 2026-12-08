"""The hashes of the numba backend: the mixer of a key, the hash of a value
and the murmur3 of a pattern.

The labelling of the numba backend places the values in a hash table, and so
do the distinct count and the mode of a group; the hash decides where.  Three
hashes are at work:

- :func:`hash_key` mixes the 64 bits of a key - an integer, the ticks of a
  date, the bits of a float.  It is no hash of a name: a xor-shift, one
  multiplication and a xor-shift - the shape of half of the finalizer of the
  murmur3, with a multiplier of its own, trimmed for the pass over the keys,
  which pays for it once per value.
- :func:`hash_value` is the hash of a number as the kernels meet it - a
  float by its bits, the two zeros as one value, a complex value by its two
  parts - mixed by :func:`hash_key`.
- :func:`hash_pattern` hashes the bytes of a pattern - a string, the two parts
  of a complex value.  It is the MurmurHash3 of Austin Appleby, the 128 bit
  variant for 64 bit machines with the seed 0, and answers the first half of
  it: the tests hold it against the vectors of the reference implementation.

Neither depends on the process or the machine: the labels of a value do not
depend on the table it lands in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable

__all__ = ["hash_key", "hash_pattern", "hash_value"]

# the constants of the murmur3 (the 64 bit variant, the 128 bit output)
_MURMUR_C1 = np.uint64(0x87C37B91114253D5)
_MURMUR_C2 = np.uint64(0x4CF5AD432745937F)
_MURMUR_SEED = np.uint64(0)


@njit_stable
def hash_key(key: int) -> int:
    """The hash of a 64 bit key, mixed so that its low bits tell the keys apart.

    The table takes the low bits of the hash as the slot, and the keys of a
    column keep their differences anywhere: a float that is a whole number has
    them in its exponent and the top of its mantissa, with the low half of its
    bits all zero.  The first shift folds the high half of the key onto the low
    one, the multiplication spreads it upwards and the second shift brings the
    middle of the product down again - every bit of the key reaches the slot of
    a table of eight slots or more.

    Measured over 100 000 distinct keys in a table three quarters full, the
    slots are found after 1.0 to 3.0 probes on average - whole numbers,
    negative ones, multiples of 0.01 and of 0.25, neighbouring floats, float32
    bits, multiples of 2**32 and of 2**45, the ticks of days and of seconds -
    where the full finalizer of the murmur3 needs 2.6 for any of them, at
    0.57 ns a key against the 0.50 ns of this one.  A single multiplication
    that takes the top of the product is quicker still and fails here: 15
    probes for the whole numbers, thousands for the multiples of 2**45.
    """
    h = key ^ (key >> 33)
    h *= -1101885738449202979  # 0xF0B550C248AA90DD
    h ^= h >> 29
    return h


# the bits of -0.0 - the two zeros are one value, so they have one hash
_NEGATIVE_ZERO_BITS = np.int64(-9223372036854775808)

# the odd constant the hash of the imaginary part is spread with before the
# two parts are mixed: the golden ratio of the 64 bits, so that a value and
# its mirror (1+2j, 2+1j) do not meet in one slot
_PART_SPREAD = -7046029254386353131  # 0x9E3779B97F4A7C15


@njit_stable
def _float_bits(v: Any) -> int:
    """The bits of a floating point value, which name the value - the two
    zeros are the one exception, the same value on the same bits.  The bits
    beat the frexp of the mantissa and the exponent: 2.0ms against 0.3ms per
    500k values."""
    bits = np.float64(v).view(np.int64)
    if bits == _NEGATIVE_ZERO_BITS:
        return 0
    return int(bits)


@njit_stable
def hash_value(v: Any) -> int:
    """The hash of a number: the values that are equal have the same hash.

    A float is hashed over its bits, a complex value over the bits of its two
    parts, an integer as it is - all of them mixed by :func:`hash_key`, so the
    low bits of the hash are the slot of a table.
    """
    if isinstance(v, (complex, np.complex64, np.complex128)):
        return hash_key(_float_bits(v.real) ^ (hash_key(_float_bits(v.imag)) * _PART_SPREAD))
    if isinstance(v, (float, np.float32, np.float64)):
        return hash_key(_float_bits(v))
    return hash_key(int(np.int64(v)))


@njit_stable
def hash_pattern(row: npt.NDArray[np.uint8], width: int) -> int:
    """The hash of the first ``width`` bytes of a row: the first half of ``MurmurHash3_x64_128``.

    The blocks of sixteen bytes are read little endian whatever the machine,
    as the reference implementation reads them on the machines it is written
    for; the tail and the finalization follow it as well, with the seed 0.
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
    """The finalizer of the murmur3, ``fmix64`` of the reference implementation."""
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
