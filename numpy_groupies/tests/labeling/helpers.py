"""The columns the labeling is asked about, and the questions every answer of it is asked.

The module holds no test: the tests of the labeling are generic over the
backends (the ``impl`` fixture), and what is special to one backend - the
jitted callers and the threads of the numba one - asks the same columns the
same questions.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numpy.dtypes import StringDType

from numpy_groupies.npg_numba import mt

_ROWS = 400

# a small column of every dtype, with the values that are awkward in it: the
# two zeros, the nans with and without a payload, the NaT, the values beyond
# the int64, the objects that do not compare and the columns that are empty.
# Small, because the reference compares every value with every label.  The
# names are what the tests are parametrized over; the columns are drawn from
# the generator of the suite (``small_columns`` in the conftest of this
# package), so ``--seed`` draws other ones.
SMALL_COLUMN_NAMES = (
    "int64",
    "uint8",
    "bool",
    "uint64 beyond int64",
    "float64",
    "float32",
    "float16",
    "float zeros and nans",
    "longdouble",
    "complex128",
    "complex64",
    "datetime64[D]",
    "datetime64[ns]",
    "timedelta64",
    "unicode",
    "unicode with empty",
    "bytes",
    "objects",
    "objects with missing",
    "variable strings with nan",
    "variable strings with None",
    "strided",
    "big-endian float64",
    "big-endian unicode",
    "empty float",
    "empty unicode",
    "empty objects",
    "empty complex",
)


def compose_small_columns(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The small columns, drawn from the generator."""
    return {
        "int64": rng.integers(-20, 20, _ROWS),
        "uint8": rng.integers(0, 200, _ROWS).astype(np.uint8),
        "bool": rng.random(_ROWS) > 0.5,
        "uint64 beyond int64": rng.integers(2**63, 2**63 + 50, _ROWS, dtype=np.uint64),
        "float64": np.where(rng.random(_ROWS) < 0.1, np.nan, np.round(rng.standard_normal(_ROWS), 1)),
        "float32": np.round(rng.standard_normal(_ROWS), 1).astype(np.float32),
        "float16": np.round(rng.standard_normal(_ROWS), 1).astype(np.float16),
        "float zeros and nans": np.array([0.0, -0.0, 1.0, -0.0, np.nan, -np.nan]),
        "longdouble": np.round(rng.standard_normal(_ROWS), 1).astype(np.longdouble),
        # the nans of a complex column sort by their parts: the first of them is not the smallest
        "complex128": np.array(
            [complex(np.nan, 9), 1 + 2j, 0j, -0j, complex(0, -0.0), complex(np.nan, 1), complex(2, np.nan), 1 + 2j, 3j]
        ),
        "complex64": (np.round(rng.standard_normal(_ROWS)) + 1j * np.round(rng.standard_normal(_ROWS))).astype(np.complex64),
        "datetime64[D]": np.array(["2021-01-02", "NaT", "2021-01-01", "2021-01-02", "NaT", "1960-03-01"], dtype="M8[D]"),
        "datetime64[ns]": (rng.integers(0, 50, _ROWS) * 10**9).astype("M8[ns]"),
        "timedelta64": np.array([2, 1, "NaT", 2, -5], dtype="m8[s]"),
        "unicode": np.array([f"k{i}" for i in rng.integers(0, 60, _ROWS)]),
        "unicode with empty": np.array(["a", "", "b", "", "a", "k1"]),
        "bytes": np.array([f"k{i}".encode() for i in rng.integers(0, 60, _ROWS)]),
        "objects": np.array([f"k{i}" for i in rng.integers(0, 60, _ROWS)], dtype=object),
        # None, the nan and the NaT among strings; the nan once as the object np.nan, twice as another one
        "objects with missing": np.array(
            ["b", None, "a", np.nan, "b", None, float("nan"), np.datetime64("NaT", "s"), "a", np.nan], dtype=object
        ),
        # numpy's strings of a variable width, their missing value a nan or None
        "variable strings with nan": np.array(["b", np.nan, "a", np.nan, "b"], dtype=StringDType(na_object=np.nan)),
        "variable strings with None": np.array(["b", None, "a", None, "b"], dtype=StringDType(na_object=None)),
        "strided": rng.integers(0, 50, 2 * _ROWS)[::2],
        # labeled as the native column, the uniques native with it
        "big-endian float64": np.round(rng.standard_normal(_ROWS), 1).astype(">f8"),
        "big-endian unicode": np.array([f"k{i}" for i in rng.integers(0, 60, _ROWS)], dtype=">U3"),
        "empty float": np.array([]),
        "empty unicode": np.array([], dtype="U4"),
        "empty objects": np.array([], dtype=object),
        "empty complex": np.array([], dtype=complex),
    }


# the columns numba has no type for: jitted code cannot hold them
NO_NUMBA_TYPE = frozenset(
    {
        "float16",
        "longdouble",
        "objects",
        "objects with missing",
        "variable strings with nan",
        "variable strings with None",
        "empty objects",
        "big-endian float64",
        "big-endian unicode",
    }
)

# the columns with a value of ``MISSING_VALUES`` among them: its label -1 does not fit into an unsigned dtype
WITH_MISSING = frozenset(
    {
        "float64",
        "float zeros and nans",
        "complex128",
        "datetime64[D]",
        "timedelta64",
        "objects with missing",
        "variable strings with nan",
        "variable strings with None",
    }
)

# the columns whose missing values do not compare with the other values: no sort unless the default takes them out
UNSORTABLE_MISSING = frozenset({"objects with missing", "variable strings with nan", "variable strings with None"})

# the values in no group a labeling is asked with, by name: the ``missing=`` of ``to_labels``, which the
# reference takes as a sequence; the default of each where it is "default"
MISSING_ARGUMENTS = {
    "default": None,
    # nothing is missing, every value is labeled
    "nothing": (),
    # a scalar or a sequence replaces the default, None as well
    "None": None,
    "-1": -1,
    "-1 and 0": [0, -1],
    # any iterable but a string is a sequence
    "-1 and 0 of a range": range(-1, 1),
    "nan alone": np.nan,
    "nan and NaT": (np.nan, np.datetime64("NaT", "s")),
    # a string among numbers cannot occur there, and is none of them
    "empty string": "",
    "strings and nan": ("k1", "", np.nan),
    # a date of one unit among the dates of another
    "a date": np.datetime64("2021-01-02T00:00", "m"),
}


def key_columns(rng: np.random.Generator, rows: int, groups: int | None) -> dict[str, np.ndarray]:
    """Big columns of the dtypes that are labeled by a key, the awkward values among them.

    ``groups`` is the number of the distinct ids the values are made of, and
    None makes every id its own.
    """
    ids = rng.integers(0, groups, rows) if groups else rng.permutation(rows)
    floats = ids * 0.25 - 3.0
    floats[::97] = np.nan
    floats[::101] = -0.0
    floats[::103] = 0.0
    dates = (ids * 86_400).astype("M8[s]")
    dates[::89] = np.datetime64("NaT", "s")
    return {
        "int64": ids * 7 - 1000,
        "uint64 beyond int64": ids.astype(np.uint64) + np.uint64(2**63 - 5),
        "float64": floats,
        "float32": floats.astype(np.float32),
        "datetime64": dates,
        "strided": (ids * 3)[::2],
    }


# the shapes of the big key columns, (rows, groups) in two scales: below and at
# or above ``mt.LABEL_MT_MIN_VALUES``; no number of groups makes every value its own
COLUMN_SCALES = ("small", "large")
# the shape of no number of groups, which the test of the threads leaves out
EVERY_VALUE_ONCE = "every value once"
COLUMN_SHAPES: dict[str, dict[str, tuple[int, int | None]]] = {
    # the two sides of the floor itself
    "few groups": {"small": (mt.LABEL_MT_MIN_VALUES - 1, 7), "large": (mt.LABEL_MT_MIN_VALUES, 7)},
    # rows that the chunks of the threads do not divide evenly
    "many rows a group": {"small": (25_003, 400), "large": (250_003, 4000)},
    # so many new values that the chunks of the parallel path give up
    "few rows a group": {"small": (25_000, 6_000), "large": (250_000, 60_000)},
    # the growth of the table the values are kept in
    EVERY_VALUE_ONCE: {"small": (70_000, None), "large": (700_000, None)},
}


def shaped_key_columns(rng: np.random.Generator, shape: str, scale: str) -> dict[str, np.ndarray]:
    """The key columns of a shape, at the scale that is asked for."""
    rows, groups = COLUMN_SHAPES[shape][scale]
    return key_columns(rng, rows, groups)


def assert_same_labeling(
    actual: tuple[np.ndarray, np.ndarray], desired: tuple[np.ndarray, np.ndarray], dtype: npt.DTypeLike = np.intp
) -> None:
    """The two labelings are the same one: the labels in the dtype asked for,
    and the values of the labels with their dtype."""
    labels, uniques = actual
    desired_labels, desired_uniques = desired
    assert labels.dtype == np.dtype(dtype)
    assert labels.tolist() == desired_labels.tolist()
    assert uniques.dtype == desired_uniques.dtype
    if desired_uniques.dtype.kind == "O":
        assert [(type(value), value) for value in uniques] == [(type(value), value) for value in desired_uniques]
    else:
        np.testing.assert_array_equal(uniques, desired_uniques)


def assert_valid_labeling(values: np.ndarray, actual: tuple[np.ndarray, np.ndarray], sort: bool) -> None:
    """The answer is the labeling of the values - asked of the answer itself, so of a column of any size.

    Five things make a labeling, and there is one answer that has them all:
    a missing value has the label -1 and no label has a missing value (the
    missing values of the default ``missing=`` that are not equal to
    themselves: a column with ``None`` is not asked here), every
    other value is the value of its label, no two labels have the same value,
    every label is used, and the labels count in the order their values appear
    first - or in the order of the sorted values.
    """
    labels, uniques = actual
    assert labels.dtype == np.intp
    assert labels.shape == values.shape
    assert uniques.dtype == values.dtype
    # the nan and the NaT are the values not equal to themselves
    is_missing = values != values
    np.testing.assert_array_equal(labels == -1, is_missing)
    assert not (uniques != uniques).any()
    labels, values = labels[~is_missing], values[~is_missing]
    rows = values.shape[0]
    count = uniques.shape[0]
    # every value is the value of its label - the two zeros are equal here
    np.testing.assert_array_equal(uniques[labels], values)
    # no two labels have the same value: numpy takes the nans for one value as well
    assert np.unique(uniques).shape[0] == count
    # every label is used, and the row it is used in first
    first_row = np.full(count, rows, dtype=np.intp)
    np.minimum.at(first_row, labels, np.arange(rows, dtype=np.intp))
    assert (first_row < rows).all()
    if sort:
        np.testing.assert_array_equal(uniques, np.sort(uniques))
    else:
        assert (np.diff(first_row) > 0).all()
