"""The hashes of the labelling: the murmur hash of a key and of a pattern.

The labelling of the numba backend places the values in a hash table, and the
hash decides where.  Two hashes are at work, and they are both of the murmur
family of Austin Appleby:

- :func:`hash_key` hashes the eight bytes of an integer key.  The finalizer of
  the murmur3 alone is enough there: the key is already a number, so the body
  of the murmur3 - which mixes the bytes of a message - has nothing to do.  The
  finalizer alone spreads the entropy of the key over the whole range, which is
  what the probe of the table wants.
- :func:`hash_pattern` hashes the bytes of a pattern - the whole pattern of a
  byte string, the bits of a float.  There the murmur3 does its work: the
  blocks of sixteen bytes are mixed as the reference implementation mixes them,
  and the tail follows the reference implementation as well.

Both hashes are the same in every process and on every machine: the labels of a
value do not depend on the table it lands in.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.jit import njit_stable

__all__ = ["hash_key", "hash_pattern"]

# the constants of the murmur3 (the 64 bit variant, the 128 bit output)
_MURMUR_C1 = np.uint64(0x87C37B91114253D5)
_MURMUR_C2 = np.uint64(0x4CF5AD432745937F)
_MURMUR_SEED = np.uint64(0)


@njit_stable
def hash_key(key: int) -> int:
    """The hash of an integer key: the finalizer of the murmur3.

    The finalizer avalanches the key over the whole 64 bit range, so that the
    slots of the table are spread over it.
    """
    h = key ^ (key >> 33)
    h *= -1101885738449202979  # 0xFF51AFD7ED558CCD
    h ^= h >> 29
    return h


@njit_stable
def hash_pattern(row: npt.NDArray[np.uint8], width: int) -> int:
    """The hash of the bytes of a pattern: the murmur3 over the bytes.

    The blocks of sixteen bytes are read little endian, as the reference
    implementation reads them; the tail follows the reference implementation as
    well.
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
    """The finalizer of the murmur3, the one that spreads the entropy."""
    value ^= value >> np.uint64(33)
    value *= np.uint64(0xFF51AFD7ED558CCD)
    value ^= value >> np.uint64(29)
    value *= np.uint64(0xC4CEB9FE1A85EC53)
    value ^= value >> np.uint64(32)
    return value


@njit_stable
def _read_block(row: npt.NDArray[np.uint8], start: int) -> np.uint64:
    """The eight bytes of the row from the column on, little endian, as they are."""
    value = np.uint64(0)
    for offset in range(8):
        value |= np.uint64(row[start + offset]) << np.uint64(offset * 8)
    return value
