"""The selection, the sort of a block and the placement the order statistics
of the numba backend are built on.

``select_value`` finds the k-th smallest value of a block, ``sort_block`` puts
a block in order with the same steps, and ``place_values_mt`` puts the values
of every group into a block, over the threads.  The median, the quantile, the
topk, the sort, the nunique and the mode answer through them, so their shapes
of data are asked here once, below the functions.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from numpy_groupies.npg_numba.grouped import place, select


def compose_block(rng: np.random.Generator, shape: str, size: int) -> np.ndarray:
    """A block of values in one of the orders a selection has to get through, drawn from the generator."""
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
# a block without order, one rising and falling, one of few values: the shapes
# the tests of the pass limit and of the stack of the partitions take
PARTITION_SHAPES = ["no order", "rising then falling", "few values"]
# around the lengths the selection decides at: the insertion, the probes of the order, the ninther
SIZES = [1, 2, 3, 24, 25, 64, 65, 128, 129, 1000, 20_000]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("shape", SHAPES)
def test_select_finds_kth_and_partitions(rng, shape, size):
    block = compose_block(rng, shape, size)
    ordered = np.sort(block)
    # the values beside the block: the ones a selection that leaves it would move
    before, behind = (10**6, -(10**6)) if block.dtype.kind == "i" else (np.inf, -np.inf)
    for k in sorted({0, size // 4, size // 2, size - 1}):
        work = np.concatenate([[before], block, [behind]]).astype(block.dtype)
        actual = select.select_value(work, 1, size + 1, k + 1)
        assert actual == ordered[k]
        assert work[k + 1] == ordered[k]
        # the values of the block, each on its side of the k-th - and nothing written beside the block
        np.testing.assert_array_equal(np.sort(work[1 : size + 1]), ordered)
        np.testing.assert_array_equal(np.sort(work[1 : k + 1]), ordered[:k])
        assert work[0] == before
        assert work[-1] == behind


@pytest.mark.parametrize("size", [25, 26, 40, 65, 130, 300])
def test_select_every_k_within_a_range(rng, size):
    """Every place of a block that does not start at the start of its array, on the shapes that break pivots."""
    rising = np.sort(rng.integers(0, size // 2, size)).astype(float)
    largest_last = rng.random(size)
    largest_last[-1] = 2.0
    for block in (rising[::-1].copy(), np.concatenate([rising[::2], rising[1::2][::-1]]), largest_last):
        ordered = np.sort(block)
        for k in range(size):
            work = np.concatenate([[9.0] * 5, block, [-9.0] * 5])
            assert select.select_value(work, 5, size + 5, k + 5) == ordered[k]
            np.testing.assert_array_equal(np.sort(work[5 : k + 5]), ordered[:k])
            np.testing.assert_array_equal(work[:5], [9.0] * 5)
            np.testing.assert_array_equal(work[-5:], [-9.0] * 5)


def test_select_answers_same_every_call(rng):
    block = compose_block(rng, "no order", 5000)
    first, second = block.copy(), block.copy()
    select.select_value(first, 0, 5000, 1234)
    select.select_value(second, 0, 5000, 1234)
    np.testing.assert_array_equal(first, second)
    assert first[1234] == np.sort(block)[1234]


@pytest.mark.parametrize("shape", PARTITION_SHAPES)
def test_select_orders_block_past_pass_limit(rng, shape, monkeypatch):
    """The net below the partitions: a block that runs out of passes is ordered as a whole.

    No block of a test runs out of them by itself, so the budget is taken away -
    from the function as python runs it, which asks for the budget at the call.
    """
    monkeypatch.setattr(select, "_count_pass_budget", lambda span: 0)
    block = compose_block(rng, shape, 200)
    ordered = np.sort(block)
    for k in (0, 77, 199):
        work = np.concatenate([[9.0] * 5, block, [-9.0] * 5])
        assert select.select_value.py_func(work, 5, 205, k + 5) == ordered[k]
        np.testing.assert_array_equal(work[5:205], ordered)
        np.testing.assert_array_equal(work[:5], [9.0] * 5)
        np.testing.assert_array_equal(work[-5:], [-9.0] * 5)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("shape", SHAPES)
def test_sort_block_orders_like_numpy(rng, shape, size):
    block = compose_block(rng, shape, size)
    before, behind = (10**6, -(10**6)) if block.dtype.kind == "i" else (np.inf, -np.inf)
    work = np.concatenate([[before], block, [behind]]).astype(block.dtype)
    assert select.sort_block(work, 1, size + 1) == size
    np.testing.assert_array_equal(work[1 : size + 1], np.sort(block))
    # nothing written beside the block
    assert work[0] == before
    assert work[-1] == behind


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sort_block_puts_nans_last(rng, size, dtype):
    block = compose_block(rng, "few values", size).astype(dtype)
    block[rng.random(size) < 0.3] = np.nan
    n_values = int(np.count_nonzero(block == block))
    work = block.copy()
    assert select.sort_block(work, 0, size) == n_values
    np.testing.assert_array_equal(work, np.sort(block))


def test_sort_block_of_nans_alone():
    work = np.full(40, np.nan)
    assert select.sort_block(work, 0, 40) == 0
    assert np.isnan(work).all()


def test_sort_block_orders_strings(rng):
    words = np.array(["pear", "apple", "fig", "kiwi", "date", "", "Zebra", "Äpfel"])
    block = words[rng.integers(0, words.size, 300)]
    work = block.copy()
    assert select.sort_block(work, 0, 300) == 300
    np.testing.assert_array_equal(work, np.sort(block))


@pytest.mark.parametrize("shape", PARTITION_SHAPES)
@pytest.mark.parametrize("budget", [1, 3], ids=["whole block", "ranges"])
def test_sort_block_orders_range_past_pass_limit(rng, shape, budget, monkeypatch):
    """The net below the partitions of the sort: a range that runs out of
    passes is handed to the library sort - the whole block where it has no
    pass at all, the ranges it was cut into where it has a few.  Asked of the
    function as python runs it, which asks for the budget at the call."""
    monkeypatch.setattr(select, "_count_pass_budget", lambda span: budget)
    block = compose_block(rng, shape, 2000)
    block[::7] = np.nan
    work = block.copy()
    assert select.sort_block.py_func(work, 0, 2000) == np.count_nonzero(block == block)
    np.testing.assert_array_equal(work, np.sort(block))


@pytest.mark.parametrize("shape", PARTITION_SHAPES)
def test_sort_block_fits_its_stack(rng, shape, monkeypatch):
    """The larger half waits, the smaller one is worked on: the waiting ranges
    are fewer than the doublings of the length.  numba checks no bound of the
    stack, so the python body runs with a stack of just that size, where a
    range too many raises."""
    size = 2000
    depth = 2 + int(np.ceil(np.log2(size / select._INSERTION_SPAN)))
    monkeypatch.setattr(select, "_SORT_STACK", depth)
    block = compose_block(rng, shape, size)
    work = block.copy()
    assert select.sort_block.py_func(work, 0, size) == size
    np.testing.assert_array_equal(work, np.sort(block))


def test_sort_block_answers_same_every_call(rng):
    block = compose_block(rng, "no order", 5000)
    first, second = block.copy(), block.copy()
    select.sort_block(first, 0, 5000)
    select.sort_block(second, 0, 5000)
    np.testing.assert_array_equal(first, second)


@pytest.mark.mt
@pytest.mark.parametrize("n_chunks", [1, 2, 3, 6, 7])
@pytest.mark.parametrize(
    "n_values, size", [(0, 3), (1, 1), (5, 3), (20, 1000), (1000, 7), (100_003, 1000), (50_000, 50_000)]
)
def test_place_values_mt_matches_sequential(rng, n_values, size, n_chunks):
    group_idx = rng.integers(0, size, n_values)
    values = rng.random(n_values)
    counts, starts, placed = place.place_values(group_idx, values, size, False)
    mt_counts, mt_starts, mt_placed = place.place_values_mt(group_idx, values, size, n_chunks, False)
    np.testing.assert_array_equal(mt_counts, counts)
    np.testing.assert_array_equal(mt_starts, starts)
    # bit for bit: the values of a block keep the order of the input
    np.testing.assert_array_equal(mt_placed, placed)


@pytest.mark.mt
@pytest.mark.parametrize("n_chunks", [1, 3, 7])
def test_place_values_skips_negative_index(rng, n_chunks):
    """A skipped negative index places its value in no block - the same in
    the chunks of the threads as in the sequential pass."""
    group_idx = rng.integers(-2, 50, 10_000)
    values = rng.random(10_000)
    counts, starts, placed = place.place_values(group_idx, values, 50, True)
    mt_counts, mt_starts, mt_placed = place.place_values_mt(group_idx, values, 50, n_chunks, True)
    np.testing.assert_array_equal(counts, np.bincount(group_idx[group_idx >= 0], minlength=50))
    np.testing.assert_array_equal(mt_counts, counts)
    np.testing.assert_array_equal(mt_starts, starts)
    n_placed = counts.sum()
    np.testing.assert_array_equal(mt_placed[:n_placed], placed[:n_placed])


@pytest.mark.mt
@pytest.mark.parametrize(
    "bad, skip_negative_idx, words",
    [(-1, False, "negative indices"), (3, False, "too large"), (40, False, "too large"), (40, True, "too large")],
)
def test_place_values_mt_refuses_index_out_of_range(bad, skip_negative_idx, words):
    group_idx = np.array([0, 1, bad, 2] * 10)
    with pytest.raises(ValueError, match=words):
        place.place_values_mt(group_idx, np.ones(40), 3, 4, skip_negative_idx)
