"""The selection and the placement the order statistics of the numba backend are built on.

``_select`` finds the k-th smallest value of a block and ``_place_values_mt``
puts the values of every group into a block, over the threads.  The median,
the quantile, the topk, the sort, the nunique and the mode answer through
them, so their shapes of data are asked here once, below the functions.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from numpy_groupies.npg_numba import specials


def compose_block(shape: str, size: int) -> np.ndarray:
    """A block of values in one of the orders a selection has to get through - the same one for the same arguments."""
    rng = np.random.default_rng([SHAPES.index(shape), size])
    rising = np.sort(rng.random(size))
    if shape == "no order":
        return rng.random(size)
    if shape == "rising":
        return rising
    if shape == "falling":
        return rising[::-1].copy()
    if shape == "rising then falling":
        return np.concatenate([rising[: size // 2], rising[size // 2 :][::-1]])
    if shape == "two rising runs":
        return np.concatenate([rising[::2], rising[1::2]])
    if shape == "nearly rising":
        block = rising.copy()
        places = rng.integers(0, size, max(size // 100, 1))
        block[places] = rng.random(places.size)
        return block
    if shape == "constant":
        return np.ones(size)
    if shape == "few values":
        return rng.integers(0, 3, size).astype(float)
    if shape == "one value apart":
        block = np.zeros(size)
        block[size // 3] = 1.0
        return block
    if shape == "integers":
        return rng.integers(-50, 50, size)
    if shape == "complex":
        return rng.integers(0, 4, size) + 1j * rng.integers(0, 4, size)
    if shape == "complex falling":
        return (np.arange(size, 0, -1) // 3 + 1j * rng.integers(0, 4, size)).astype(np.complex64)
    if shape == "float32":
        return rng.random(size).astype(np.float32)
    raise ValueError(shape)


SHAPES = [
    "no order",
    "rising",
    "falling",
    "rising then falling",
    "two rising runs",
    "nearly rising",
    "constant",
    "few values",
    "one value apart",
    "integers",
    "complex",
    "complex falling",
    "float32",
]
# around the lengths the selection decides at: the insertion, the probes of the order, the ninther
SIZES = [1, 2, 3, 24, 25, 64, 65, 128, 129, 1000, 20_000]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("shape", SHAPES)
def test_select_finds_kth_and_partitions(shape, size):
    block = compose_block(shape, size)
    ordered = np.sort(block)
    # the values beside the block: the ones a selection that leaves it would move
    before, behind = (10**6, -(10**6)) if block.dtype.kind == "i" else (np.inf, -np.inf)
    for k in sorted({0, size // 4, size // 2, size - 1}):
        work = np.concatenate([[before], block, [behind]]).astype(block.dtype)
        got = specials._select(work, 1, size + 1, k + 1)
        assert got == ordered[k]
        assert work[k + 1] == ordered[k]
        # the values of the block, each on its side of the k-th - and nothing written beside the block
        np.testing.assert_array_equal(np.sort(work[1 : size + 1]), ordered)
        np.testing.assert_array_equal(np.sort(work[1 : k + 1]), ordered[:k])
        assert work[0] == before
        assert work[-1] == behind


@pytest.mark.parametrize("size", [25, 26, 40, 65, 130, 300])
def test_select_every_k_within_a_range(size):
    """Every place of a block that does not start at the start of its array, on the shapes that break pivots."""
    rng = np.random.default_rng(size)
    rising = np.sort(rng.integers(0, size // 2, size)).astype(float)
    largest_last = rng.random(size)
    largest_last[-1] = 2.0
    for block in (rising[::-1].copy(), np.concatenate([rising[::2], rising[1::2][::-1]]), largest_last):
        ordered = np.sort(block)
        for k in range(size):
            work = np.concatenate([[9.0] * 5, block, [-9.0] * 5])
            assert specials._select(work, 5, size + 5, k + 5) == ordered[k]
            np.testing.assert_array_equal(np.sort(work[5 : k + 5]), ordered[:k])
            np.testing.assert_array_equal(work[:5], [9.0] * 5)
            np.testing.assert_array_equal(work[-5:], [-9.0] * 5)


def test_select_answers_same_every_call():
    block = compose_block("no order", 5000)
    first, second = block.copy(), block.copy()
    specials._select(first, 0, 5000, 1234)
    specials._select(second, 0, 5000, 1234)
    np.testing.assert_array_equal(first, second)
    assert first[1234] == np.sort(block)[1234]


@pytest.mark.parametrize("shape", ["no order", "rising then falling", "few values"])
def test_select_orders_block_past_pass_limit(shape, monkeypatch):
    """The net below the partitions: a block that runs out of passes is ordered as a whole.

    No block of a test runs out of them by itself, so the limit is taken away -
    from the function as python runs it, which reads the limit at the call.
    """
    monkeypatch.setattr(specials, "_SELECT_PASSES", -1000)
    block = compose_block(shape, 200)
    ordered = np.sort(block)
    for k in (0, 77, 199):
        work = np.concatenate([[9.0] * 5, block, [-9.0] * 5])
        assert specials._select_kth(work, 5, 205, k + 5) == ordered[k]
        np.testing.assert_array_equal(work[5:205], ordered)
        np.testing.assert_array_equal(work[:5], [9.0] * 5)
        np.testing.assert_array_equal(work[-5:], [-9.0] * 5)


@pytest.mark.mt
@pytest.mark.parametrize("n_chunks", [1, 2, 3, 6, 7])
@pytest.mark.parametrize(
    "n_values, size", [(0, 3), (1, 1), (5, 3), (20, 1000), (1000, 7), (100_003, 1000), (50_000, 50_000)]
)
def test_place_values_mt_matches_sequential(n_values, size, n_chunks):
    rng = np.random.default_rng([n_values, size, n_chunks])
    group_idx = rng.integers(0, size, n_values)
    values = rng.random(n_values)
    counts, starts, placed = specials._place_values(group_idx, values, size)
    mt_counts, mt_starts, mt_placed = specials._place_values_mt(group_idx, values, size, n_chunks)
    np.testing.assert_array_equal(mt_counts, counts)
    np.testing.assert_array_equal(mt_starts, starts)
    # bit for bit: the values of a block keep the order of the input
    np.testing.assert_array_equal(mt_placed, placed)


@pytest.mark.mt
@pytest.mark.parametrize("bad, words", [(-1, "negative indices"), (3, "too large"), (40, "too large")])
def test_place_values_mt_refuses_index_out_of_range(bad, words):
    group_idx = np.array([0, 1, bad, 2] * 10)
    with pytest.raises(ValueError, match=words):
        specials._place_values_mt(group_idx, np.ones(40), 3, 4)
