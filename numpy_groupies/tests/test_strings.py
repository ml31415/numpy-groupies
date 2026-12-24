"""Columns of strings in every backend: the functions that count, order or hand out values
take them, the others refuse them by name; an absent group holds ``""``.
"""

import re

import numba as nb
import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import (
    assert_refuses_alike,
    assert_result_dtype,
    assert_same_result,
    deselect_when,
    is_numpy_dtype_for_purepy,
    is_purepy,
    not_purepy,
    numba_only,
)
from numpy_groupies.validation import (
    FILL_IS_STRING_OF_ARRAY,
    STRINGS_NOT_TAKEN,
    is_string_dtype,
)

STRING_FUNCS = sorted(name for name, spec in FUNCTIONS.items() if spec.strings)
OTHER_FUNCS = sorted(set(FUNCTIONS) - set(STRING_FUNCS))

# group 2 holds no value
GROUP_IDX = np.array([0, 0, 1, 1, 3, 1])
VALUES = np.array(["pear", "apple", "fig", "kiwi", "date", "fig"])
# two values, with an absent group between them
GAPPED_GROUP_IDX = np.array([0, 2])
GAPPED_VALUES = np.array(["a", "b"])
# the answers of GROUP_IDX and VALUES checked by hand
DESIRED = {
    "len": [2, 3, 0, 1],
    "first": ["pear", "fig", "", "date"],
    "last": ["apple", "fig", "", "date"],
    "min": ["apple", "fig", "", "date"],
    "max": ["pear", "kiwi", "", "date"],
    "argmin": [1, 2, -1, 4],
    "argmax": [0, 3, -1, 4],
    "sort": ["apple", "pear", "fig", "fig", "date", "kiwi"],
    "nunique": [2, 2, 0, 1],
    # the smallest of the strings that share the highest count
    "mode": ["apple", "fig", "", "date"],
}


def aggregate_strings(impl, group_idx, values, **kwargs):
    """The call of a backend with a column of strings - the pure python one
    takes the sequences of python, or the object column it is given."""
    if not is_purepy(impl):
        return impl.aggregate(group_idx, values, **kwargs)
    actual = impl.aggregate(group_idx.tolist(), values if values.dtype == object else values.tolist(), **kwargs)
    # the groups of the collecting function are lists of different length
    return actual if kwargs.get("func") == "array" else np.array(actual)


# strings whose order is the one of their code points: the empty one, a
# prefix, a nul inside, capitals before small letters, an umlaut after them
ORDERED_WORDS = np.array(["", "a", "a\0b", "ab", "Zebra", "apple", "apple pie", "Äpfel"])


def compose_words(rng, n_values, n_words, letters="abcdefghij", prefix=""):
    """Random words of different length, some of them equal, all starting with ``prefix``."""
    letters = np.array(list(letters))
    words = np.array([prefix + "".join(rng.choice(letters, size=rng.integers(1, 7))) for _ in range(n_words)])
    return words[rng.integers(0, n_words, n_values)]


# the arguments of their own that functions over strings need
OWN_ARGUMENTS = {"topk": {"k": 3}}


# the forms of a column of strings: numpy's strings, and the objects pandas hands over (cast into them)
all_string_forms = pytest.mark.parametrize("form", [str, object], ids=["str", "object"])


def _calls(group_idx, values):
    """Calls of every set of keywords handed over, on the same labels and values."""

    def calls(*keywords):
        return [(group_idx, values, kwargs) for kwargs in keywords]

    return calls


# the functions that count, order or hand out values take strings; the mode is the smallest of the strings that
# share the highest count
_FUNCTIONS_THAT_TAKE_STRINGS = _calls(GROUP_IDX, VALUES)(
    *[{"func": func} for func in ("len", "first", "last", "min", "max", "argmin", "argmax", "nunique", "mode")],
    *[{"func": func} for func in ("sort", "array")],
    {"func": "topk", "k": 2},
    {"func": "topk", "k": 2, "largest": False},
)

# a string is no missing value: a nan form answers what the plain one does
_NAN_FORMS_OF_STRINGS = _calls(GROUP_IDX, VALUES)(
    *[{"func": func} for func in ("nanlen", "nanfirst", "nanlast", "nanmin", "nanmax", "nanargmin", "nanargmax")],
)

# the fill of strings is a string, and the width of the strings is a fact of the data and no bound of the fill: a
# fill longer than every value widens the result
_STRING_FILLS = [
    *_calls(GROUP_IDX, VALUES)({"func": "min", "fill_value": "n/a"}, {"func": "min", "fill_value": "no value at all"}),
    *_calls(GAPPED_GROUP_IDX, GAPPED_VALUES)(
        {"func": "first", "fill_value": "n/a"},
        {"func": "mode", "fill_value": "n/a"},
        {"func": "topk", "k": 1, "fill_value": "n/a"},
    ),
]

# a count and a position are numbers, and filled with one, as a callable of the caller is
_NUMBER_FILLS_OF_COUNTS_AND_POSITIONS = [
    *_calls(GROUP_IDX, VALUES)({"func": "len", "fill_value": 7}, {"func": "argmax", "fill_value": 7}),
    *_calls(GAPPED_GROUP_IDX, GAPPED_VALUES)({"func": len}),
]

# a dtype of wider strings widens the result, a count keeps the dtype of numbers it is asked for
_DTYPE_OF_THE_CALLER = _calls(GROUP_IDX, VALUES)(
    *[{"func": func, "dtype": "U10"} for func in ("min", "max", "first", "last", "mode")],
    {"func": "len", "dtype": np.int32},
)

# the order is the one of the code points, as python and numpy order strings, and a nul inside a string is part
# of it
_ORDER_OF_THE_CODE_POINTS = [
    *_calls(np.zeros(6, dtype=int), np.array(["Zebra", "apple", "Äpfel", "", "zoo", "apple pie"]))(
        {"func": "sort"}, {"func": "min"}, {"func": "max"}
    ),
    *_calls(np.zeros(2, dtype=int), np.array(["a\0b", "a"]))({"func": "max"}),
]

# labels of two dimensions name the groups of strings as they name those of numbers
_LABELS_OF_TWO_DIMENSIONS = _calls(np.array([[0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1]]), VALUES)({"func": "min"})

# the calls of strings the reference answers: labels, values and keywords
_CALLS = [
    *_FUNCTIONS_THAT_TAKE_STRINGS,
    *_NAN_FORMS_OF_STRINGS,
    *_STRING_FILLS,
    *_NUMBER_FILLS_OF_COUNTS_AND_POSITIONS,
    *_DTYPE_OF_THE_CALLER,
    *_ORDER_OF_THE_CODE_POINTS,
    *_LABELS_OF_TWO_DIMENSIONS,
]


def _call_id(call):
    """The id of a call: the shape of the labels and the keywords, a function by its name."""
    group_idx, _, kwargs = call
    return f"{list(group_idx.shape)}-" + ",".join(
        f"{key}={getattr(value, '__name__', value)}" for key, value in kwargs.items()
    )


@deselect_when(
    lambda impl, call: is_purepy(impl) and (call[0].ndim > 1 or is_numpy_dtype_for_purepy(impl, call[2].get("dtype"))),
    reason="the pure python backend takes flat labels and python number types alone",
)
@all_string_forms
@pytest.mark.parametrize("call", _CALLS, ids=_call_id)
def test_matches_the_reference(impl, call, form):
    """Every backend answers what the group loop answers, in the dtype of the loop."""
    group_idx, values, kwargs = call
    actual = aggregate_strings(impl, group_idx, values.astype(form), **kwargs)
    desired = aggregate_ref(group_idx, values, **kwargs)
    assert_same_result(actual, desired, kwargs["func"])
    assert_result_dtype(impl, actual, desired.dtype)


# no string is a number, and none is cut short without a word: a dtype of floats, of objects or of strings
# narrower than the values is refused
_DTYPES_THAT_HOLD_NO_STRINGS = [
    (GROUP_IDX, VALUES, {"func": func, "dtype": dtype}) for dtype in (float, object, "U2") for func in ("min", "first")
]

# the caller named the width: the fill has to fit it
_FILL_WIDER_THAN_THE_DTYPE = [(GROUP_IDX, VALUES, {"func": "min", "dtype": "U6", "fill_value": "much too long"})]

# a result of strings holds no number and no sequence, and a count no string
_FILLS_OF_THE_WRONG_KIND = [
    *[(GROUP_IDX, VALUES, {"func": "min", "fill_value": fill_value}) for fill_value in (["x"], 5, np.nan)],
    (GROUP_IDX, VALUES, {"func": "len", "fill_value": "none"}),
]

# byte strings are no strings
_BYTE_STRINGS = [
    (np.array([0, 0]), np.array([b"pear", b"apple"]), {"func": func}) for func in ("first", "min", "len", "sort")
]

# nothing is computed with a string: the sum, the mean and the others say so by name, and name the functions that
# take one
_FUNCTIONS_THAT_COMPUTE = [(GROUP_IDX, VALUES, {"func": func}) for func in OTHER_FUNCS]

# the calls of strings the reference refuses: labels, values and keywords, nothing about the refusal
_REFUSED_CALLS = [
    *_DTYPES_THAT_HOLD_NO_STRINGS,
    *_FILL_WIDER_THAN_THE_DTYPE,
    *_FILLS_OF_THE_WRONG_KIND,
    *_BYTE_STRINGS,
    *_FUNCTIONS_THAT_COMPUTE,
]


@deselect_when(
    lambda impl, call: is_numpy_dtype_for_purepy(impl, call[2].get("dtype")),
    reason="the pure python backend takes python number types alone",
)
@pytest.mark.parametrize("call", _REFUSED_CALLS, ids=_call_id)
def test_refuses_what_the_reference_refuses(impl, call):
    """Every backend refuses what the group loop refuses, in the same words."""
    group_idx, values, kwargs = call
    assert_refuses_alike(
        lambda: aggregate_strings(impl, group_idx, values, **kwargs),
        lambda: aggregate_ref(group_idx, values, **kwargs),
    )


@all_string_forms
@pytest.mark.parametrize("func", sorted(DESIRED))
def test_function_returns_strings(impl, func, form):
    actual = aggregate_strings(impl, GROUP_IDX, VALUES.astype(form), func=func)
    np.testing.assert_array_equal(actual, DESIRED[func])


@pytest.mark.parametrize("func", ["nanlen", "nanfirst", "nanlast", "nanmin", "nanmax", "nanargmin", "nanargmax"])
def test_nan_function_matches_plain_one_on_strings(impl, func):
    """A string is no missing value: the nan form answers what the plain one does."""
    actual = aggregate_strings(impl, GROUP_IDX, VALUES, func=func)
    np.testing.assert_array_equal(actual, DESIRED[func.removeprefix("nan")])


@pytest.mark.parametrize(
    ("largest", "desired"),
    [
        (True, [["pear", "apple"], ["kiwi", "fig"], ["", ""], ["date", ""]]),
        (False, [["apple", "pear"], ["fig", "fig"], ["", ""], ["date", ""]]),
    ],
    ids=["largest", "smallest"],
)
@all_string_forms
def test_topk_returns_strings(impl, largest, desired, form):
    actual = aggregate_strings(impl, GROUP_IDX, VALUES.astype(form), func="topk", k=2, largest=largest)
    np.testing.assert_array_equal(actual, desired)


@all_string_forms
def test_array_hands_out_strings_of_every_group(impl, form):
    actual = aggregate_strings(impl, GROUP_IDX, VALUES.astype(form), func="array")
    for group, desired in enumerate((["pear", "apple"], ["fig", "kiwi", "fig"], [], ["date"])):
        assert list(actual[group]) == desired


def test_strings_are_ordered_by_their_characters(impl):
    """The order is the one of the code points, as python and numpy order strings."""
    values = np.array(["Zebra", "apple", "Äpfel", "", "zoo", "apple pie"])
    actual = aggregate_strings(impl, np.zeros(6, dtype=int), values, func="sort")
    assert actual.tolist() == sorted(values.tolist())
    assert aggregate_strings(impl, np.zeros(6, dtype=int), values, func="min")[0] == ""
    assert aggregate_strings(impl, np.zeros(6, dtype=int), values, func="max")[0] == "Äpfel"


@not_purepy("the pure python backend answers a list")
@all_string_forms
def test_result_of_strings_keeps_dtype_of_values(impl, form):
    for func in ("min", "first", "sort", "mode", "topk"):
        assert impl.aggregate(GROUP_IDX, VALUES.astype(form), func=func).dtype == VALUES.dtype


def test_fill_value_of_strings_is_a_string(impl):
    actual = aggregate_strings(impl, GROUP_IDX, VALUES, func="min", fill_value="n/a")
    np.testing.assert_array_equal(actual, ["apple", "fig", "n/a", "date"])


@all_string_forms
def test_fill_value_longer_than_strings_widens_result(impl, form):
    """The width of the strings is a fact of the data and no bound of the fill."""
    actual = aggregate_strings(impl, GROUP_IDX, VALUES.astype(form), func="min", fill_value="no value at all")
    np.testing.assert_array_equal(actual, ["apple", "fig", "no value at all", "date"])
    assert is_purepy(impl) or actual.dtype == np.dtype("U15")
    for func in ("first", "mode"):
        actual = aggregate_strings(impl, np.array([0, 2]), np.array(["a", "b"]), func=func, fill_value="n/a")
        np.testing.assert_array_equal(actual, ["a", "n/a", "b"])
    actual = aggregate_strings(impl, np.array([0, 2]), np.array(["a", "b"]), func="topk", k=1, fill_value="n/a")
    np.testing.assert_array_equal(actual, [["a"], ["n/a"], ["b"]])


@not_purepy("the pure python backend answers a list")
def test_dtype_of_wider_strings_widens_result(impl):
    for func in ("min", "max", "first", "last", "mode"):
        actual = impl.aggregate(GROUP_IDX, VALUES, func=func, dtype="U10")
        assert actual.dtype == np.dtype("U10")
        np.testing.assert_array_equal(actual, DESIRED[func])
    # a count keeps the dtype of numbers it is asked for
    assert impl.aggregate(GROUP_IDX, VALUES, func="len", dtype=np.int32).dtype == np.int32


def test_callable_over_strings_keeps_fill_of_every_other_column(impl):
    """What a callable of the caller answers for strings is its own business:
    a group without a value is filled as for any other column."""
    actual = aggregate_strings(impl, np.array([0, 2]), np.array(["a", "b"]), func=len)
    assert actual[0] == actual[2] == 1
    assert actual[1] != ""


def test_string_with_nul_inside_is_ordered_as_whole(impl):
    actual = aggregate_strings(impl, np.zeros(2, dtype=int), np.array(["a\0b", "a"]), func="max")
    assert actual[0] == "a\0b"


@not_purepy("the pure python backend takes flat labels")
def test_strings_with_two_dimensional_labels(impl):
    group_idx = np.array([[0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1]])
    actual = impl.aggregate(group_idx, VALUES, func="min")
    np.testing.assert_array_equal(actual, [["pear", "apple"], ["date", "fig"]])
    assert actual.dtype == VALUES.dtype


@pytest.mark.parametrize(
    ("n_values", "letters", "prefix", "byteorder"),
    [
        (500, "abcdefghij", "", "="),
        (250_000, "abcdefghij", "", "="),
        # words longer than the numpy backend packs into one integer, tied over the first ones, with a
        # nul inside, and code points of one, two and four bytes
        (500, "ab\0", "sixteen letters ", "="),
        (500, "a\0Ä€", "€€€€", "="),
        (500, "a\0😀", "😀😀", "="),
        # the two-byte words in a big-endian column, which answers as the native one
        (500, "a\0Ä€", "€€€€", ">"),
    ],
    ids=["few", "many", "long", "two-byte", "four-byte", "big-endian"],
)
@pytest.mark.parametrize(
    "func",
    ["min", "max", "first", "last", "argmin", "argmax", "len", "nunique", "mode", "nanmin", "nanmax", "topk", "sort"],
)
def test_function_matches_group_loop_on_strings(impl, rng, func, n_values, letters, prefix, byteorder):
    group_idx = rng.integers(0, 40, n_values)
    values = compose_words(rng, n_values, 60, letters, prefix)
    values = values.astype(values.dtype.newbyteorder(byteorder), copy=False)
    kwargs = OWN_ARGUMENTS.get(func, {})
    actual = aggregate_strings(impl, group_idx, values, func=func, size=40, **kwargs)
    np.testing.assert_array_equal(actual, aggregate_ref(group_idx, values, func=func, size=40, **kwargs))


@pytest.mark.parametrize(
    ("n_values", "byteorder"),
    # few values, and more than the numba backend spreads over its threads from; a big-endian column,
    # which numpy's lexsort misorders (numpy/numpy#33747)
    [(500, "="), (250_000, "="), (500, ">")],
    ids=["few", "many", "big-endian"],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_sort_orders_strings_within_every_group(impl, rng, reverse, n_values, byteorder):
    group_idx = rng.integers(0, 10, n_values)
    values = compose_words(rng, n_values, 30)
    values = values.astype(values.dtype.newbyteorder(byteorder), copy=False)
    actual = aggregate_strings(impl, group_idx, values, func="sort", reverse=reverse)
    # (in the native byte order whatever the one of the values)
    assert actual.dtype.isnative
    for group in range(10):
        positions = np.flatnonzero(group_idx == group)
        assert actual[positions].tolist() == sorted(values[positions].tolist(), reverse=reverse)


@not_purepy("the pure python backend gathers nothing")
def test_array_and_gather_take_many_strings(impl, rng):
    group_idx = rng.integers(0, 40, 250_000)
    values = compose_words(rng, 250_000, 60)
    blocks = impl.aggregate(group_idx, values, func="array", size=40)
    for group in range(40):
        assert blocks[group].tolist() == values[group_idx == group].tolist()
    largest = impl.aggregate(group_idx, values, func="max", size=40)
    np.testing.assert_array_equal(impl.unpack(group_idx, largest), largest[group_idx])


def test_fill_value_longer_than_list_of_strings_widens_result(impl):
    actual = impl.aggregate([0, 2], ["a", "b"], func="first", fill_value="none")
    assert list(actual) == ["a", "none", "b"]


@not_purepy("a list of python has no width")
def test_fill_value_widens_no_result_of_numbers_or_arrays(impl):
    """Only a group that is answered with one of its strings is filled with one."""
    blocks = impl.aggregate(GAPPED_GROUP_IDX, GAPPED_VALUES, func="array", fill_value="none")
    assert blocks[0].dtype == np.dtype("U1")


@not_purepy("the pure python backend knows no axis")
@pytest.mark.parametrize(
    ("func", "desired"),
    [
        ("max", [["pear", "fig"], ["kiwi", "fig"]]),
        ("argmax", [[0, 2], [0, 2]]),
        ("sort", [["apple", "pear", "fig"], ["date", "kiwi", "fig"]]),
    ],
    ids=["max", "argmax", "sort"],
)
def test_strings_along_axis(impl, func, desired):
    values = VALUES.reshape(2, 3)
    group_idx = np.array([0, 0, 1])
    actual = impl.aggregate(group_idx, values, func=func, axis=1)
    np.testing.assert_array_equal(actual, desired)


@numba_only("only the numba backend has kernels")
def test_kernel_takes_strings_from_jitted_code(impl):
    """The kernels of the numba backend take strings from compiled code as
    they take numbers."""

    @nb.njit
    def call(group_idx, values):
        return (
            npg_numba.min(group_idx, values),
            npg_numba.first(group_idx, values, -1, "none"),
            npg_numba.len(group_idx, values),
            npg_numba.argmax(group_idx, values),
        )

    smallest, first, counts, positions = call(GROUP_IDX, VALUES)
    np.testing.assert_array_equal(smallest, DESIRED["min"])
    np.testing.assert_array_equal(first, ["pear", "fig", "none", "date"])
    np.testing.assert_array_equal(counts, DESIRED["len"])
    np.testing.assert_array_equal(positions, DESIRED["argmax"])

    @nb.njit
    def call_sum(group_idx, values):
        return npg_numba.sum(group_idx, values)

    with pytest.raises(nb.TypingError, match=re.escape(STRINGS_NOT_TAKEN.partition("{known}")[0].format(func="sum"))):
        call_sum(GROUP_IDX, VALUES)


@numba_only("only the numba backend has kernels")
def test_jitted_kernel_refuses_element_of_string_array_as_fill(impl):
    """Compiled code takes a fill of strings as a string, and not as the
    element of an array of them.  (A string longer than the values is refused
    there, where the python call widens them: ``tests/kernels/test_refusals.py``.)"""
    group_idx, values = np.array([0, 2]), np.array(["ab", "cd"])

    @nb.njit
    def call_with_element(group_idx, values):
        return npg_numba.first(group_idx, values, -1, values[0])

    with pytest.raises(TypeError, match=re.escape(FILL_IS_STRING_OF_ARRAY)):
        call_with_element(group_idx, values)


@numba_only("only the numba backend has kernels")
@pytest.mark.parametrize(
    ("reverse", "desired"),
    [(False, DESIRED["sort"]), (True, ["pear", "apple", "kiwi", "fig", "date", "fig"])],
    ids=["False", "True"],
)
def test_kernel_sorts_strings_from_jitted_code(impl, reverse, desired):
    @nb.njit
    def call(group_idx, values, reverse):
        return npg_numba.sort(group_idx, values, reverse)

    np.testing.assert_array_equal(call(GROUP_IDX, VALUES, reverse), desired)


@numba_only("only the numba backend has kernels")
@pytest.mark.parametrize("jitted", [False, True], ids=["python", "jitted"])
@pytest.mark.parametrize(
    "kernel",
    ["nunique", "nannunique", "mode", "min", "max", "nanmin", "nanmax", "argmin", "argmax", "nanargmin", "nanargmax"],
)
# the dtype of the longest word, and a wide one whose nuls pad every word; the
# fill does not depend on the width, so each width takes one of the fills
@pytest.mark.parametrize(
    ("dtype", "own_fill"), [("U9", True), ("U100", False)], ids=["U9, own fill", "U100, default fill"]
)
def test_kernel_matches_group_loop_on_strings(impl, rng, kernel, jitted, dtype, own_fill):
    """The kernels that count in a hash table or compare strings take them
    from python and from compiled code; a tie of the mode goes to the
    smallest string, a skipped row counts nothing, a group without a value
    holds the fill - a string where the kernel answers strings, a number
    for a count or a position."""
    group_idx = rng.integers(-1, 40, 500)
    values = ORDERED_WORDS.astype(dtype)[rng.integers(0, len(ORDERED_WORDS), 500)]
    function = getattr(npg_numba, kernel)
    fill_value = None
    if own_fill:
        fill_value = 7 if kernel.removeprefix("nan") in ("nunique", "argmin", "argmax") else "zz"

    @nb.njit
    def call(group_idx, values, size, fill_value, skip_negative_idx):
        return function(group_idx, values, size, fill_value, skip_negative_idx)

    actual = (call if jitted else function)(group_idx, values, 41, fill_value, True)
    filled = {} if fill_value is None else {"fill_value": fill_value}
    desired = aggregate_ref(group_idx, values, func=kernel, size=41, skip_negative_idx=True, **filled)
    np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize(
    ("dtype", "desired"),
    [
        (np.dtype("U5"), True),
        ("U5", True),
        ("<U5", True),
        ("str", True),
        (str, True),
        (np.str_, True),
        (np.dtype("S5"), False),
        ("uint8", False),
        (np.dtype(object), False),
        (float, False),
        (None, False),
    ],
)
def test_is_string_dtype_knows_dtypes_names_and_types(dtype, desired):
    assert is_string_dtype(dtype) is desired
