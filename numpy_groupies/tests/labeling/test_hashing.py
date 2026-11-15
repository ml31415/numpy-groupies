"""The tests of the hashes of the labelling: the murmur hash of a key and of a pattern."""

from __future__ import annotations

import numpy as np

from numpy_groupies.npg_numba.hashing import hash_key, hash_pattern
from numpy_groupies.npg_numba.jit import njit_stable


def test_the_hash_of_a_key_is_the_same_every_time():
    assert hash_key(12345) == hash_key(12345)


def test_the_hash_of_a_key_spreads_the_neighbours():
    # two keys that differ in one bit must not land in the same place
    hashes = {hash_key(key) for key in range(1000)}
    assert len(hashes) == 1000


def test_the_hash_of_a_key_uses_the_whole_range():
    # the low bits are the ones the table looks at: they must differ
    slots = {hash_key(key) & 0xFFF for key in range(1000)}
    assert len(slots) > 900


def test_the_hash_of_a_key_keeps_the_sign():
    # the keys are signed, and the negative ones must spread as well
    hashes = {hash_key(-key) for key in range(1, 1000)}
    assert len(hashes) == 999


def test_the_hash_of_a_pattern_is_the_same_every_time():
    pattern = np.frombuffer(b"abc", dtype=np.uint8)
    assert hash_pattern(pattern, 3) == hash_pattern(pattern, 3)


def test_the_hash_of_a_pattern_spreads_the_neighbours():
    hashes = {hash_pattern(np.frombuffer(f"{i:04d}".encode(), dtype=np.uint8), 4) for i in range(1000)}
    assert len(hashes) == 1000


def test_the_hash_of_a_pattern_depends_on_every_byte():
    # a byte changed anywhere changes the hash
    first = np.frombuffer(b"abcd", dtype=np.uint8)
    second = np.frombuffer(b"abce", dtype=np.uint8)
    assert hash_pattern(first, 4) != hash_pattern(second, 4)


def test_the_hash_of_a_pattern_depends_on_the_length():
    # the length goes into the hash, so a pattern and its prefix differ
    pattern = np.frombuffer(b"abcd", dtype=np.uint8)
    assert hash_pattern(pattern, 4) != hash_pattern(pattern, 3)


def test_the_hashes_work_inside_a_jitted_kernel():
    @njit_stable
    def _hashes(keys):
        return [hash_key(key) for key in keys]

    assert _hashes([1, 2, 3]) == [hash_key(1), hash_key(2), hash_key(3)]
