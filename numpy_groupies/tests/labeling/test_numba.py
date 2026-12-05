"""The tests of the labelling of the numba backend: the labels by equality, without sorting."""

from __future__ import annotations

import numba as nb
import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.npg_numba import labeling, mt
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.labeling import factorize, to_labels
from numpy_groupies.npg_numpy.labeling import to_labels as numpy_to_labels


@njit_stable
def _label_in_jitted_code(values, sort=False):
    """The labelling from inside a jitted kernel."""
    result = to_labels(values, sort=sort)
    return result.labels, result.uniques


# every dtype the numpy backend labels, with the values that are awkward in it:
# the two zeros, the nans with and without a payload, the NaT, the values
# beyond the int64 and the columns that are empty
_RNG = np.random.default_rng(0)
_COLUMNS = {
    "int64": _RNG.integers(-50, 50, 5000),
    "uint8": _RNG.integers(0, 200, 5000).astype(np.uint8),
    "bool": _RNG.random(500) > 0.5,
    "uint64 beyond int64": _RNG.integers(2**63, 2**63 + 9000, 20_000, dtype=np.uint64),
    "float64": np.where(_RNG.random(5000) < 0.1, np.nan, np.round(_RNG.standard_normal(5000), 1)),
    "float32": np.round(_RNG.standard_normal(5000), 1).astype(np.float32),
    "float16": np.round(_RNG.standard_normal(5000), 1).astype(np.float16),
    "float zeros and nans": np.array([0.0, -0.0, 1.0, -0.0, np.nan, -np.nan]),
    "longdouble": np.round(_RNG.standard_normal(500), 1).astype(np.longdouble),
    "complex128": np.array(
        [complex(np.nan, 9), 1 + 2j, 0j, -0j, complex(0, -0.0), complex(np.nan, 1), complex(2, np.nan), 1 + 2j, 3j]
    ),
    "complex64": (np.round(_RNG.standard_normal(5000)) + 1j * np.round(_RNG.standard_normal(5000))).astype(
        np.complex64
    ),
    "datetime64[D]": np.array(["2021-01-02", "NaT", "2021-01-01", "2021-01-02", "NaT", "1960-03-01"], dtype="M8[D]"),
    "datetime64[ns]": (_RNG.integers(0, 5000, 20_000) * 10**9).astype("M8[ns]"),
    "timedelta64": np.array([2, 1, "NaT", 2, -5], dtype="m8[s]"),
    "unicode": np.array([f"k{i}" for i in _RNG.integers(0, 9000, 20_000)]),
    "bytes": np.array([f"k{i}".encode() for i in _RNG.integers(0, 300, 5000)]),
    "objects": np.array([f"k{i}" for i in _RNG.integers(0, 300, 5000)], dtype=object),
    "strided": _RNG.integers(0, 50, 5000)[::3],
    "empty float": np.array([]),
    "empty unicode": np.array([], dtype="U4"),
    "empty objects": np.array([], dtype=object),
    "empty complex": np.array([], dtype=complex),
}
# the columns numba has no type for: the python entry takes them, jitted code cannot hold them
_NO_NUMBA_TYPE = {"float16", "longdouble", "objects", "empty objects"}


def _assert_same_answer(got, want):
    """The two labellings are the same one: the labels, and the values of the labels with their dtype."""
    assert got.labels.dtype == want.labels.dtype
    assert got.labels.tolist() == want.labels.tolist()
    assert got.uniques.dtype == want.uniques.dtype
    if want.uniques.dtype.kind == "O":
        assert list(got.uniques) == list(want.uniques)
    else:
        np.testing.assert_array_equal(got.uniques, want.uniques)


# ---------------------------------------------------------------------------
# to_labels


@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("column", _COLUMNS)
def test_to_labels_answers_as_the_numpy_backend(column, sort):
    """Whatever the numpy backend labels, the numba backend labels the same way.

    The public ``to_labels`` is the one of the numba backend where numba is
    there, so a dtype it refused would be a dtype the package refuses with
    numba and takes without it.
    """
    values = _COLUMNS[column]
    want = numpy_to_labels(values, sort=sort)
    _assert_same_answer(to_labels(values, sort=sort), want)
    _assert_same_answer(npg.to_labels(values, sort=sort), want)


@pytest.mark.parametrize("sort", [False, True], ids=["first appearance", "sorted"])
@pytest.mark.parametrize("column", [name for name in _COLUMNS if name not in _NO_NUMBA_TYPE])
def test_the_jitted_code_answers_as_the_numpy_backend(column, sort):
    values = _COLUMNS[column]
    labels, uniques = _label_in_jitted_code(values, sort)
    got = numpy_to_labels(values, sort=sort)._replace(labels=labels, uniques=uniques)
    _assert_same_answer(got, numpy_to_labels(values, sort=sort))


def test_to_labels_takes_the_strings_of_a_pandas_column():
    pd = pytest.importorskip("pandas")
    column = pd.Series(["b", "a", None, "b", None])
    codes, uniques = pd.factorize(column, use_na_sentinel=False)
    result = npg.to_labels(column)
    assert result.labels.tolist() == codes.tolist()
    assert result.uniques[:2].tolist() == list(uniques[:2])


def test_to_labels_tells_the_complex_nans_as_numpy_does():
    # a nan in either part is the one nan of the column, and the two zeros are one value
    values = np.array([complex(np.nan, 1), complex(2, np.nan), complex(np.nan, np.nan), 0j, complex(-0.0, -0.0)])
    assert to_labels(values).labels.tolist() == [0, 0, 0, 1, 1]


def test_to_labels_gives_the_nat_one_label_and_sorts_it_last():
    values = np.array(["2021-01-02", "NaT", "2021-01-01", "NaT"], dtype="M8[D]")
    assert to_labels(values).labels.tolist() == [0, 1, 2, 1]
    assert to_labels(values, sort=True).labels.tolist() == [1, 2, 0, 2]
    labels, _uniques = _label_in_jitted_code(values, True)
    assert labels.tolist() == [1, 2, 0, 2]


def test_factorize_is_the_same_function_in_jitted_code_as_well():
    @njit_stable
    def _factorize(values):
        return factorize(values).labels

    values = np.array([3, 1, 3, 2])
    assert factorize(values).labels.tolist() == to_labels(values).labels.tolist()
    assert _factorize(values).tolist() == to_labels(values).labels.tolist()


def test_the_jitted_code_refuses_what_it_cannot_label():
    with pytest.raises(nb.errors.TypingError, match="1d array"):
        _label_in_jitted_code(np.zeros((2, 2)))


def test_to_labels_labels_the_integers_by_their_value():
    result = to_labels([3, 1, 3, 2])
    assert result.labels.tolist() == [0, 1, 0, 2]
    assert result.labels.dtype == np.int64


def test_to_labels_makes_the_labels_dense():
    result = to_labels([10, 20, 10, 30])
    assert sorted(set(result.labels.tolist())) == [0, 1, 2]


def test_to_labels_answers_as_np_unique_for_a_sorted_input():
    values = np.array([1, 1, 2, 3, 3, 3])
    assert to_labels(values).labels.tolist() == np.unique(values, return_inverse=True)[1].tolist()


def test_to_labels_gives_the_equal_values_one_label():
    values = np.array([5, 3, 5, 3, 7])
    labels = to_labels(values).labels
    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1] != labels[4]


def test_to_labels_labels_the_floats_by_their_bits():
    labels = to_labels([0.5, 0.7, 0.5]).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_gives_the_nans_one_label():
    labels = to_labels([1.0, np.nan, np.nan]).labels
    assert labels[1] == labels[2]
    assert labels[1] != labels[0]


def test_to_labels_gives_the_zeros_one_label():
    labels = to_labels([0.0, -0.0, 1.0]).labels
    assert labels[0] == labels[1]


def test_to_labels_labels_the_strings_by_their_pattern():
    labels = to_labels(np.array([b"ab", b"cd", b"ab"])).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_labels_the_unicode_by_its_pattern():
    labels = to_labels(np.array(["ab", "cd", "ab"])).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_keeps_the_large_unsigned_values_apart():
    values = np.array([2**63, 2**63 + 1, 2**63], dtype=np.uint64)
    labels = to_labels(values).labels
    assert labels[0] == labels[2]
    assert labels[0] != labels[1]


def test_to_labels_gives_the_values_of_the_labels_back():
    values = np.array(["b", "a", "b", "c"])
    result = to_labels(values)
    assert result.uniques[result.labels].tolist() == values.tolist()


def test_to_labels_asks_for_the_sorted_order():
    result = to_labels([3, 1, 3, 2], sort=True)
    assert result.labels.tolist() == [2, 0, 2, 1]
    assert result.uniques.tolist() == [1, 2, 3]


def test_to_labels_answers_the_labels_of_the_numpy_backend():
    rng = np.random.default_rng(0)
    for values in (
        rng.integers(0, 1000, size=1000),
        rng.random(1000),
        np.array([f"id{i % 50}" for i in range(1000)]),
    ):
        assert to_labels(values).labels.tolist() == numpy_to_labels(values).labels.tolist()


def test_the_labels_are_group_labels():
    labels = to_labels(np.array(["a", "b", "a", "c"])).labels
    values = np.array([1.0, 2.0, 3.0, 4.0])
    sums = npg.aggregate(labels, values, func="sum")
    assert sorted(sums.tolist()) == [2.0, 4.0, 4.0]


def test_to_labels_of_an_empty_array_labels_nothing():
    result = to_labels(np.array([], dtype=np.int64))
    assert result.labels.size == 0
    assert result.uniques.size == 0


def test_the_table_grows_with_the_values():
    # more distinct values than the table holds at first: the table grows,
    # and the labels and the values of the labels stay right
    values = np.arange(100_000, dtype=np.int64)
    result = to_labels(values)
    assert result.labels.tolist() == list(range(100_000))
    assert result.uniques.tolist() == list(range(100_000))


def test_the_table_grows_with_the_strings():
    values = np.array([f"id{i:06d}".encode() for i in range(50_000)], dtype="S8")
    result = to_labels(values)
    assert result.labels.tolist() == list(range(50_000))
    assert result.uniques.tolist() == list(values)


# ---------------------------------------------------------------------------
# the labelling from inside a jitted kernel


def test_the_jitted_code_labels_the_integers():
    labels, uniques = _label_in_jitted_code(np.array([3, 1, 3, 2], dtype=np.int64))
    assert labels.tolist() == [0, 1, 0, 2]
    assert uniques.tolist() == [3, 1, 2]


def test_the_jitted_code_labels_the_floats():
    labels, uniques = _label_in_jitted_code(np.array([1.0, np.nan, np.nan, 2.0]))
    assert labels.tolist() == [0, 1, 1, 2]
    assert uniques[0] == 1.0
    assert uniques[2] == 2.0


def test_the_jitted_code_labels_the_strings():
    labels, uniques = _label_in_jitted_code(np.array(["ab", "cd", "ab"]))
    assert labels.tolist() == [0, 1, 0]
    assert uniques.tolist() == ["ab", "cd"]


def test_the_jitted_code_labels_the_bytes():
    labels, uniques = _label_in_jitted_code(np.array([b"ab", b"cd", b"ab"]))
    assert labels.tolist() == [0, 1, 0]
    assert uniques.tolist() == [b"ab", b"cd"]


def test_the_jitted_code_asks_for_the_sorted_order():
    labels, uniques = _label_in_jitted_code(np.array([3, 1, 3, 2], dtype=np.int64), True)
    assert labels.tolist() == [2, 0, 2, 1]
    assert uniques.tolist() == [1, 2, 3]


def test_the_jitted_code_answers_the_labels_of_the_python_entry():
    values = np.array([5, 3, 5, 7])
    labels, _uniques = _label_in_jitted_code(values)
    assert labels.tolist() == to_labels(values).labels.tolist()


def test_the_table_grows_in_the_jitted_code():
    values = np.arange(100_000, dtype=np.int64)
    labels, uniques = _label_in_jitted_code(values)
    assert labels.tolist() == list(range(100_000))
    assert uniques.tolist() == list(range(100_000))


# ---------------------------------------------------------------------------
# the table as it grows


def test_the_table_grows_fourfold_while_it_is_small_and_doubles_from_16_mb_on():
    sizes = [labeling._MIN_TABLE_SLOTS]
    while sizes[-1] < 1 << 22:
        sizes.append(labeling._grown.py_func(sizes[-1]))
    assert sizes == [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 22]
    # a slot is a key and a label, sixteen bytes
    assert labeling._FAST_GROWTH_BELOW * 16 == 16 * 2**20


def test_the_table_grows_past_the_size_it_doubles_from():
    # more distinct values than three fifths of 2**20 slots hold
    values = np.random.default_rng(0).permutation(700_000)
    result = to_labels(values)
    assert result.labels.tolist() == list(range(700_000))
    np.testing.assert_array_equal(result.uniques, values)


# ---------------------------------------------------------------------------
# the labelling across the threads


@pytest.fixture
def threads(request):
    """The pool of numba with the number of threads the test asks for, and as it was afterwards."""
    before = nb.get_num_threads()
    nb.set_num_threads(min(request.param, nb.config.NUMBA_NUM_THREADS))
    yield nb.get_num_threads()
    nb.set_num_threads(before)


def _key_columns(rows, groups):
    """The columns that are labelled by a key: one of every dtype, the awkward values among them."""
    rng = np.random.default_rng(rows + groups)
    ids = rng.integers(0, groups, rows)
    floats = ids * 0.25 - 3.0
    floats[::97] = np.nan
    floats[::101] = -0.0
    floats[::103] = 0.0
    dates = (ids * 86_400).astype("M8[s]")
    dates[::89] = np.datetime64("NaT", "s")
    return {
        "int64": ids * 7 - 1000,
        "uint64 beyond int64": ids.astype(np.uint64) + np.uint64(2**63 - 5),
        "bool": ids % 2 == 0,
        "float64": floats,
        "float32": floats.astype(np.float32),
        "datetime64": dates,
        "strided": (ids * 3)[::2],
    }


@pytest.mark.parametrize("threads", [1, 2, 3, 6], indirect=True)
@pytest.mark.parametrize(
    "rows, groups",
    [(mt.LABEL_MT_MIN_VALUES - 1, 50), (mt.LABEL_MT_MIN_VALUES, 7), (250_003, 4000), (250_000, 60_000)],
    ids=["below the floor", "at the floor", "many rows a group", "too many groups"],
)
def test_the_threads_answer_as_the_numpy_backend(threads, rows, groups):
    """The labels do not depend on the threads: they are the ones of the sequential pass, bit for bit.

    The cases are the ones the parallel path decides about - the floor of the
    rows, a column it runs through and a column its chunks give up on.
    """
    for values in _key_columns(rows, groups).values():
        for sort in (False, True):
            _assert_same_answer(to_labels(values, sort=sort), numpy_to_labels(values, sort=sort))


@pytest.mark.parametrize("threads", [2, 3, 6], indirect=True)
def test_the_chunks_give_up_where_the_new_values_are_too_many(threads):
    """One row in eight of a chunk may be a new value; beyond that the merge would cost what the pass costs."""
    rows = 240_000
    cap = rows // threads // mt.LABEL_MT_NEW_VALUE_SHARE
    few = np.random.default_rng(0).integers(0, cap // 2, rows)
    many = np.random.default_rng(0).integers(0, 4 * cap, rows)
    labels = np.empty(rows, dtype=np.int64)
    merged = labeling._label_keys_mt(few, labels, threads)
    assert merged is not None
    first_row, count = merged
    want = numpy_to_labels(few)
    assert count == want.uniques.size
    assert labels.tolist() == want.labels.tolist()
    np.testing.assert_array_equal(few[first_row[:count]], want.uniques)
    assert labeling._label_keys_mt(many, labels, threads) is None


def test_the_labelling_takes_the_floor_of_the_reductions():
    assert mt.LABEL_MT_MIN_VALUES == mt.MT_MIN_VALUES
