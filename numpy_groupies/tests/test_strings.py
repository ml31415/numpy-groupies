"""Columns of strings, in every backend.

A string is no number: nothing is computed with it.  The functions that count
the values, order them or hand them out take a column of strings (numpy's
``U`` dtype, or python strings for the pure python backend) and answer what
they answer for numbers - the others refuse it by name.  A group without a
value holds the string of nothing, ``""``: a result of strings holds no nan.
"""

import numpy as np
import pytest

from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.tests.helpers import is_numba, is_purepy

STRING_FUNCS = sorted(name for name, spec in FUNCTIONS.items() if spec.strings)
OTHER_FUNCS = sorted(set(FUNCTIONS) - set(STRING_FUNCS))

GROUP_IDX = np.array([0, 0, 1, 1, 3, 1])
VALUES = np.array(["pear", "apple", "fig", "kiwi", "date", "fig"])
# group 2 holds no value
EXPECTED = {
    "len": [2, 3, 0, 1],
    "first": ["pear", "fig", "", "date"],
    "last": ["apple", "fig", "", "date"],
    "min": ["apple", "fig", "", "date"],
    "max": ["pear", "kiwi", "", "date"],
    "argmin": [1, 2, -1, 4],
    "argmax": [0, 3, -1, 4],
    "sort": ["apple", "pear", "fig", "fig", "date", "kiwi"],
}


def aggregate_strings(impl, group_idx, values, **kwargs):
    """The call of a backend with a column of strings - the pure python one
    takes the sequences of python."""
    if not is_purepy(impl):
        return impl.aggregate(group_idx, values, **kwargs)
    got = impl.aggregate(group_idx.tolist(), values.tolist(), **kwargs)
    # the groups of the collecting function are lists of different length
    return got if kwargs.get("func") == "array" else np.array(got)


def compose_words(rng, n_values, n_words):
    """Random words of different length, some of them equal."""
    letters = np.array(list("abcdefghij"))
    words = np.array(["".join(rng.choice(letters, size=rng.integers(1, 7))) for _ in range(n_words)])
    return words[rng.integers(0, n_words, n_values)]


@pytest.mark.parametrize("func", sorted(EXPECTED))
def test_function_answers_strings(impl, func):
    got = aggregate_strings(impl, GROUP_IDX, VALUES, func=func)
    np.testing.assert_array_equal(got, EXPECTED[func])


@pytest.mark.parametrize("func", ["nanlen", "nanfirst", "nanlast", "nanmin", "nanmax", "nanargmin", "nanargmax"])
def test_nan_function_answers_strings_like_plain_one(impl, func):
    """A string is no missing value: the nan form answers what the plain one does."""
    got = aggregate_strings(impl, GROUP_IDX, VALUES, func=func)
    np.testing.assert_array_equal(got, EXPECTED[func.removeprefix("nan")])


def test_array_hands_out_strings_of_every_group(impl):
    got = aggregate_strings(impl, GROUP_IDX, VALUES, func="array")
    for group, expected in enumerate((["pear", "apple"], ["fig", "kiwi", "fig"], [], ["date"])):
        assert list(got[group]) == expected


# few values, and more than the numba backend spreads over its threads from
SIZES = pytest.mark.parametrize("n_values", [500, 250_000], ids=["few", "many"])


@SIZES
@pytest.mark.parametrize("func", ["min", "max", "first", "last", "argmin", "argmax", "len"])
def test_function_answers_strings_like_group_loop(impl, rng, func, n_values):
    group_idx = rng.integers(0, 40, n_values)
    values = compose_words(rng, n_values, 60)
    got = aggregate_strings(impl, group_idx, values, func=func, size=40)
    for group in range(40):
        positions = np.flatnonzero(group_idx == group)
        block = values[positions].tolist()
        if func == "len":
            assert got[group] == len(block)
        elif not block:
            assert got[group] == ("" if not func.startswith("arg") else -1)
        elif func == "first":
            assert got[group] == block[0]
        elif func == "last":
            assert got[group] == block[-1]
        elif func in ("min", "max"):
            assert got[group] == (min(block) if func == "min" else max(block))
        else:
            # the first of the strings that are the extreme
            extreme = min(block) if func == "argmin" else max(block)
            assert got[group] == positions[block.index(extreme)]


@SIZES
@pytest.mark.parametrize("reverse", [False, True])
def test_sort_orders_strings_within_every_group(impl, rng, reverse, n_values):
    group_idx = rng.integers(0, 10, n_values)
    values = compose_words(rng, n_values, 30)
    got = aggregate_strings(impl, group_idx, values, func="sort", reverse=reverse)
    for group in range(10):
        positions = np.flatnonzero(group_idx == group)
        assert got[positions].tolist() == sorted(values[positions].tolist(), reverse=reverse)


def test_array_and_gather_take_many_strings(impl, rng):
    if is_purepy(impl):
        pytest.skip("the pure python backend gathers nothing")
    group_idx = rng.integers(0, 40, 250_000)
    values = compose_words(rng, 250_000, 60)
    blocks = impl.aggregate(group_idx, values, func="array", size=40)
    for group in range(40):
        assert blocks[group].tolist() == values[group_idx == group].tolist()
    largest = impl.aggregate(group_idx, values, func="max", size=40)
    np.testing.assert_array_equal(impl.unpack(group_idx, largest), largest[group_idx])


def test_strings_are_ordered_by_their_characters(impl):
    """The order is the one of the code points, as python and numpy order strings."""
    values = np.array(["Zebra", "apple", "Äpfel", "", "zoo", "apple pie"])
    got = aggregate_strings(impl, np.zeros(6, dtype=int), values, func="sort")
    assert got.tolist() == sorted(values.tolist())
    assert aggregate_strings(impl, np.zeros(6, dtype=int), values, func="min")[0] == ""
    assert aggregate_strings(impl, np.zeros(6, dtype=int), values, func="max")[0] == "Äpfel"


def test_result_of_strings_keeps_dtype_of_values(impl):
    if is_purepy(impl):
        pytest.skip("the pure python backend answers a list")
    for func in ("min", "first", "sort"):
        assert impl.aggregate(GROUP_IDX, VALUES, func=func).dtype == VALUES.dtype


def test_fill_value_of_strings_is_a_string(impl):
    got = aggregate_strings(impl, GROUP_IDX, VALUES, func="min", fill_value="n/a")
    np.testing.assert_array_equal(got, ["apple", "fig", "n/a", "date"])
    # a count and a position are numbers, and filled with one
    np.testing.assert_array_equal(aggregate_strings(impl, GROUP_IDX, VALUES, func="len", fill_value=-1), [2, 3, -1, 1])


def test_fill_value_longer_than_strings_widens_result(impl):
    """The width of the strings is a fact of the data and no bound of the fill."""
    got = aggregate_strings(impl, GROUP_IDX, VALUES, func="min", fill_value="no value at all")
    np.testing.assert_array_equal(got, ["apple", "fig", "no value at all", "date"])
    got = aggregate_strings(impl, np.array([0, 2]), np.array(["a", "b"]), func="first", fill_value="n/a")
    np.testing.assert_array_equal(got, ["a", "n/a", "b"])


@pytest.mark.parametrize("fill_value", [5, np.nan], ids=["number", "nan"])
def test_fill_value_no_result_of_strings_holds_is_refused(impl, fill_value):
    if is_purepy(impl):
        pytest.skip("a list holds whatever it is filled with")
    with pytest.raises(ValueError, match="fill value"):
        impl.aggregate(GROUP_IDX, VALUES, func="min", fill_value=fill_value)


@pytest.mark.parametrize("func", OTHER_FUNCS)
def test_function_that_computes_refuses_strings(impl, func):
    """Nothing is computed with a string: the sum, the mean and the others say
    so by name, and name the functions that take one."""
    with pytest.raises(TypeError, match=f"{func} is not defined for strings.*first, last"):
        aggregate_strings(impl, GROUP_IDX, VALUES, func=func)


def test_strings_along_axis(impl):
    if is_purepy(impl):
        pytest.skip("the pure python backend knows no axis")
    values = VALUES.reshape(2, 3)
    got = impl.aggregate(np.array([0, 0, 1]), values, func="max", axis=1)
    np.testing.assert_array_equal(got, [["pear", "fig"], ["kiwi", "fig"]])


def test_kernel_answers_strings_from_jitted_code(impl):
    """The kernels of the numba backend take strings from compiled code as
    they take numbers."""
    if not is_numba(impl):
        pytest.skip("only the numba backend has kernels")
    nb = pytest.importorskip("numba")
    from numpy_groupies import npg_numba  # noqa: PLC0415 - the kernels are attributes of the backend

    @nb.njit
    def call(group_idx, values):
        return (
            npg_numba.min(group_idx, values),
            npg_numba.first(group_idx, values, -1, "none"),
            npg_numba.len(group_idx, values),
            npg_numba.argmax(group_idx, values),
        )

    smallest, first, counts, positions = call(GROUP_IDX, VALUES)
    np.testing.assert_array_equal(smallest, EXPECTED["min"])
    np.testing.assert_array_equal(first, ["pear", "fig", "none", "date"])
    np.testing.assert_array_equal(counts, EXPECTED["len"])
    np.testing.assert_array_equal(positions, EXPECTED["argmax"])

    @nb.njit
    def call_sum(group_idx, values):
        return npg_numba.sum(group_idx, values)

    with pytest.raises(nb.TypingError, match="sum is not defined for strings"):
        call_sum(GROUP_IDX, VALUES)
