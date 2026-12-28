"""``to_labels`` as a quadratic loop: the reference the labeling of the implementations is tested against.

Every value is compared with the first value of every label so far; no hash and no sort shared with the
implementations, for small columns only.  A value the caller names as missing is in no group (the label -1).
"""

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import check_not_masked


def _is_missing(value: Any) -> bool:
    """Whether the value is the nan (either part of a complex value) or the NaT of its dtype."""
    if isinstance(value, (np.floating, np.complexfloating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _is_number(value: Any) -> bool:
    """Whether the value is a number or a flag, a duration of numpy (an integer to python) not."""
    return isinstance(value, (numbers.Number, np.bool_)) and not isinstance(value, (np.datetime64, np.timedelta64))


def _is_named(value: Any, name: Any) -> bool:
    """Whether the value of a row is the value of ``missing`` named ``name``: ``None`` names ``None`` and the NA of
    pandas (an object whose comparison with itself answers no flag), a nan every nan, a NaT every NaT of dates and
    durations (and an object that is no number and not equal to itself); any other value what equals it, of a
    kind the value can be (a number among numbers, a string among strings, a date among dates)."""
    if name is None:
        unequal = _compare_unequal(value, value)
        return value is None or (unequal is not _RAISES and not isinstance(unequal, bool))
    if _is_number(name) and name != name:
        return _is_number(value) and bool(value != value)
    if isinstance(name, (np.datetime64, np.timedelta64)) and np.isnat(name):
        if isinstance(value, (np.datetime64, np.timedelta64)):
            return bool(np.isnat(value))
        return value is not None and not _is_number(value) and _compare_unequal(value, value) is True
    if _is_number(name) != _is_number(value):
        return False
    for kind in (str, bytes, np.datetime64, np.timedelta64):
        if isinstance(name, kind) != isinstance(value, kind):
            return False
    return _compare_unequal(value, name) is False


# what a comparison that raises answers
_RAISES = object()


def _compare_unequal(one: Any, other: Any) -> Any:
    """``one != other`` as a flag where it answers one, else what it answers (the NA of pandas), ``_RAISES`` where
    it raises."""
    try:
        unequal = one != other
    except (TypeError, ValueError):
        return _RAISES
    return bool(unequal) if isinstance(unequal, (bool, np.bool_)) else unequal


def _same_value(one: Any, other: Any) -> bool:
    """Whether the labeling takes the two values for one.

    All missing values of a dtype are one value. An object equals what python calls equal to it; an answer
    that is neither yes nor no (``pandas.NA``) is not equal.
    """
    if one is other:
        return True
    if _is_missing(one) or _is_missing(other):
        return _is_missing(one) and _is_missing(other)
    try:
        return bool(one == other)
    except (TypeError, ValueError):
        return False


def _sort_key(value: Any) -> tuple[Any, ...]:
    """The place of a value among the sorted ones, as numpy sorts: the missing last, the complex by their parts."""
    if _is_missing(value):
        return (1,)
    if isinstance(value, np.complexfloating):
        return (0, value.real, value.imag)
    return (0, value)


def to_labels_ref(
    values: npt.ArrayLike,
    sort: bool = False,
    missing: Sequence[Any] = (None, np.nan, np.datetime64("NaT", "s")),
    return_uniques: bool = False,
) -> npt.NDArray[np.intp] | tuple[npt.NDArray[np.intp], np.ndarray]:
    """``to_labels`` as a quadratic loop: every value is compared with the first value of every label so far.

    Shares no hash or sort with the implementations; for small columns only. ``sort`` numbers the labels in the
    order of their sorted values.  A value ``missing`` names (a sequence of the values in no group) gets the label
    -1 and is not among the uniques; the others are values, the nans of a dtype one value, and so the NaT, a missing
    object the one it is.  Values of a non-native byte order are taken in the native one, their uniques with them.
    The labels alone, or with ``return_uniques`` the pair of the labels and the value of every label.
    """
    check_not_masked(values)
    arr = np.asarray(values)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    first_rows: list[int] = []
    labels = np.empty(arr.shape[0], dtype=np.intp)
    for row in range(arr.shape[0]):
        if any(_is_named(arr[row], name) for name in missing):
            labels[row] = -1
            continue
        for label, first_row in enumerate(first_rows):
            if _same_value(arr[row], arr[first_row]):
                labels[row] = label
                break
        else:
            labels[row] = len(first_rows)
            first_rows.append(row)
    uniques = arr[np.array(first_rows, dtype=np.intp)]
    if sort:
        order = sorted(range(len(first_rows)), key=lambda label: _sort_key(uniques[label]))
        # the rank of every label, and the -1 of the missing values behind them
        rank = np.full(len(order) + 1, -1, dtype=np.intp)
        rank[np.array(order, dtype=np.intp)] = np.arange(len(order), dtype=np.intp)
        labels, uniques = rank[labels], uniques[np.array(order, dtype=np.intp)]
    if return_uniques:
        return labels, uniques
    return labels
