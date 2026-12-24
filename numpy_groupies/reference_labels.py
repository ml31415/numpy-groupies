"""``to_labels`` as a quadratic loop: the reference the labelling of the implementations is tested against.

Every value is compared with the first value of every label so far; no hash and no sort shared with the
implementations, for small columns only.
"""

from typing import Any

import numpy as np
import numpy.typing as npt


def _is_missing(value: Any) -> bool:
    """Whether the value is the nan (either part of a complex value) or the NaT of its dtype."""
    if isinstance(value, (np.floating, np.complexfloating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _same_value(one: Any, other: Any) -> bool:
    """Whether the labelling takes the two values for one.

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


def to_labels_ref(values: npt.ArrayLike, sort: bool = False) -> tuple[npt.NDArray[np.intp], np.ndarray]:
    """``to_labels`` as a quadratic loop: every value is compared with the first value of every label so far.

    Shares no hash or sort with the implementations; for small columns only. ``sort`` numbers the labels in the
    order of their sorted values.  Values of a non-native byte order are taken in the native one, their uniques
    with them.
    """
    arr = np.asarray(values)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    first_rows: list[int] = []
    labels = np.empty(arr.shape[0], dtype=np.intp)
    for row in range(arr.shape[0]):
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
        rank = np.empty(len(order), dtype=np.intp)
        rank[np.array(order, dtype=np.intp)] = np.arange(len(order), dtype=np.intp)
        return rank[labels], uniques[np.array(order, dtype=np.intp)]
    return labels, uniques
