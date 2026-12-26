"""The tests of the hashes of the numba backend: the mixer of a key, the hash of a value and the murmur3 of a pattern."""

from __future__ import annotations

import numpy as np
import pytest

from numpy_groupies.npg_numba.hashing import (
    hash_code_points,
    hash_key,
    hash_pattern,
    hash_value,
    make_position_multipliers,
)
from numpy_groupies.npg_numba.jit import njit_stable


def test_hash_key_deterministic():
    assert hash_key(12345) == hash_key(12345)


def test_hash_key_spreads_neighbours():
    # two keys that differ in one bit must not land in the same place
    hashes = {hash_key(key) for key in range(1000)}
    assert len(hashes) == 1000


def test_hash_key_spreads_low_bits():
    # the low bits are the ones the table looks at: they must differ
    slots = {hash_key(key) & 0xFFF for key in range(1000)}
    assert len(slots) > 900


def test_hash_key_negative_keys():
    # the keys are signed, and the negative ones must spread as well
    hashes = {hash_key(-key) for key in range(1, 1000)}
    assert len(hashes) == 999


@pytest.mark.parametrize(
    "floats",
    [
        np.arange(4096, dtype=np.float64),
        -np.arange(1, 4097, dtype=np.float64),
        np.arange(4096) * 0.01,
        np.arange(4096) * 0.25,
        1e12 + np.arange(4096, dtype=np.float64),
    ],
    ids=["whole numbers", "negative ones", "multiples of 0.01", "multiples of 0.25", "huge ones"],
)
def test_hash_key_spreads_float_bits(floats):
    """The floats of a column differ in the high half of their bits, the slot is the low end of the hash.

    The table is at most four fifths full, so 4096 keys have 8192 slots or
    more.  Thrown in at random they would take about 3200 of them; a hash that
    takes the low bits of the keys as they are puts every one of these columns
    into a handful.
    """
    slots = {hash_key(int(key)) & 0x1FFF for key in floats.view(np.int64)}
    assert len(slots) > 2800


def test_hash_value_holds_two_zeros_for_one():
    assert hash_value(0.0) == hash_value(-0.0)
    assert hash_value(complex(0.0, -0.0)) == hash_value(complex(-0.0, 0.0))


def test_hash_value_tells_parts_of_complex_apart():
    """A value and its mirror are two values, and so are the ones that differ in one part only."""
    values = [complex(re, im) for re in range(30) for im in range(30)]
    assert len({hash_value(value) for value in values}) == len(values)


def _hash_strings(words):
    """The hashes of strings, as the rows of the matrix of their code points."""
    code_points = np.array(words).view(np.uint32).reshape(len(words), -1)
    multipliers = make_position_multipliers(code_points.shape[1])
    return [hash_code_points(code_points, row, multipliers) for row in range(len(words))]


def test_hash_spreads_low_bits():
    """The slot is the low end of the hash, whatever the number is carried in
    and wherever two strings differ (at the front or the back)."""
    for hashes in (
        [hash_value(key) for key in range(1000)],
        [hash_value(float(key)) for key in range(1000)],
        [hash_value(np.float32(key) * 0.25) for key in range(1000)],
        _hash_strings([f"{key:04d}" for key in range(1000)]),
        _hash_strings([f"{key:04d}"[::-1] + "x" for key in range(1000)]),
    ):
        slots = {h & 0xFFF for h in hashes}
        assert len(slots) > 800


# the published test vectors of MurmurHash3_x64_128 with the
# seed 0: the first half of the hash of the text
_MURMUR3_VECTORS = [
    pytest.param(b"", 0x0000000000000000, id="0"),
    pytest.param(b"hello", 0xCBD8A7B341BD9B02, id="5"),
    pytest.param(b"hello, world", 0x342FAC623A5EBC8E, id="12"),
    pytest.param(b"19 Jan 2038 at 3:14:07 AM", 0xB89E5988B737AFFC, id="25"),
    pytest.param(b"The quick brown fox jumps over the lazy dog", 0xE34BBC7BBC071B6C, id="43"),
    pytest.param(b"The quick brown fox jumps over the lazy dog.", 0xCD99481F9EE902C9, id="44"),
]


@pytest.mark.parametrize("text, first_half", _MURMUR3_VECTORS)
def test_hash_pattern_murmur3_vectors(text, first_half):
    """The lengths cover no block, a tail of every half, whole blocks and a block with a tail."""
    pattern = np.frombuffer(text, dtype=np.uint8)
    assert hash_pattern(pattern, len(text)) & 0xFFFFFFFFFFFFFFFF == first_half


def test_hash_pattern_deterministic():
    pattern = np.frombuffer(b"abc", dtype=np.uint8)
    assert hash_pattern(pattern, 3) == hash_pattern(pattern, 3)


def test_hash_pattern_spreads_neighbours():
    hashes = {hash_pattern(np.frombuffer(f"{i:04d}".encode(), dtype=np.uint8), 4) for i in range(1000)}
    assert len(hashes) == 1000


def test_hash_pattern_depends_on_every_byte():
    # a byte changed anywhere changes the hash
    first = np.frombuffer(b"abcd", dtype=np.uint8)
    second = np.frombuffer(b"abce", dtype=np.uint8)
    assert hash_pattern(first, 4) != hash_pattern(second, 4)


def test_hash_pattern_depends_on_length():
    # the length goes into the hash, so a pattern and its prefix differ
    pattern = np.frombuffer(b"abcd", dtype=np.uint8)
    assert hash_pattern(pattern, 4) != hash_pattern(pattern, 3)


def test_hash_key_jitted():
    @njit_stable
    def _hashes(keys):
        hashes = np.empty(keys.shape[0], dtype=np.int64)
        for i in range(keys.shape[0]):
            hashes[i] = hash_key(keys[i])
        return hashes

    assert _hashes(np.array([1, 2, 3])).tolist() == [hash_key(1), hash_key(2), hash_key(3)]
