"""The labeling of values by equality, without sorting: a hash table.

The keys of the table (``npg_numba.hashing``):

- integers and booleans are their own keys, dates and durations their ticks
  (a NaT is one label);
- floats their bits, the two zeros and all the nans folded onto one pattern;
- complex values the folded bits of both parts; a nan in either part is the
  one nan of the column;
- ``S`` and ``U`` columns their byte patterns; a collision of the hashes
  merges nothing.

What numba cannot read (objects, long double, void) goes to the numpy
implementation.  From python the keys of a big column are labeled in chunks across
the threads (``mt.LABEL_MT_MIN_VALUES``), bit for bit as the sequential pass;
byte patterns and jitted calls are sequential.  The table wins where values
repeat or arrive unsorted; on a sorted column of distinct values the sort of
the numpy implementation is quicker.

The labels are dense and the same in every process; a value ``missing=``
names gets the label -1 and leaves the distinct values after the table, so a
column without one pays for a look at its distinct values only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, overload

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.labeling import MISSING_VALUES
from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.hashing import hash_key, hash_pattern, rows_equal
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.ordering import is_missing
from numpy_groupies.npg_numpy.labeling import (
    Labeling,
    check_label_room,
    label_dtype,
    order_labels,
)
from numpy_groupies.npg_numpy.labeling import to_labels as to_labels_np
from numpy_groupies.validation import (
    LABEL_OF_MISSING_NOT_UNSIGNED,
    LABELS_DO_NOT_FIT_PREFIX,
    TO_LABELS_DTYPE_NOT_INTEGER,
    TO_LABELS_MISSING_NOT_COMPILED,
    TO_LABELS_NOT_COMPILED,
    TO_LABELS_REFUSED,
    TO_LABELS_RETURN_UNIQUES_NOT_CONSTANT,
    TO_LABELS_VALUES_NOT_1D,
    VALUES_NOT_1D,
    OutOfRangeError,
)

__all__ = ["factorize", "to_labels"]

# the table starts small and grows: a table of the size of the data thrashes the
# cache where few distinct values repeat a lot
_MIN_TABLE_SLOTS = 1 << 12

# the table is at most three fifths full: 0.8 costs 10-25% more time, 0.5 is
# 7% quicker and a fifth bigger
_MAX_LOAD_NUM = 3
_MAX_LOAD_DEN = 5

# the table grows fourfold below this size (16 MB) and doubles above it: fewer
# moves into a bigger table (500 000 distinct values in 13 ms instead of 35 ms),
# and above it the memory of a table up to four times too big is not paid
_FAST_GROWTH_BELOW = 1 << 20

# the bits of the canonical nan, the one every nan is folded onto
_NAN_BITS_64 = 0x7FF8000000000000
_NAN_BITS_32 = 0x7FC00000

# what a pass of the labeling answers instead of the number of the labels:
# the table is full enough to grow, or a chunk of the parallel labeling gave up
_TABLE_FULL = -1
_GAVE_UP = -2


@overload
def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = ...,
    missing: Any = ...,
    dtype: npt.DTypeLike = ...,
    return_uniques: Literal[False] = ...,
) -> npt.NDArray[np.integer[Any]]: ...


@overload
def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = ...,
    missing: Any = ...,
    dtype: npt.DTypeLike = ...,
    return_uniques: Literal[True],
) -> Labeling: ...


def to_labels(
    values: npt.ArrayLike,
    *,
    sort: bool = False,
    missing: Any = MISSING_VALUES,
    dtype: npt.DTypeLike = np.intp,
    return_uniques: bool = False,
) -> npt.NDArray[np.integer[Any]] | Labeling:
    """The dense labels of the values by equality, without sorting; with
    ``return_uniques`` the ``Labeling`` of the labels and the distinct values.

    Labels count in the order of first appearance, as
    :func:`numpy_groupies.npg_numpy.labeling.to_labels` counts them;
    ``sort=True`` counts them in the sorted order of the distinct values.  The
    values ``missing`` names get the label -1 and are not among the distinct
    values, as the numpy implementation takes it; jitted code takes its default
    (the nan and the NaT), ``missing=()`` or ``missing=None`` alone (``None``
    cannot occur in a column jitted code takes: every value is labeled), and
    ``return_uniques`` as a constant ``True`` or ``False`` (the type of the result
    depends on it).  The labels are of ``dtype``
    (``intp`` by default; from jitted code a numpy integer type or its dtype).
    Every dtype of the numpy implementation is taken, from jitted code those
    numba has a type for.

        >>> to_labels([3, 1, 3, 2])
        array([0, 1, 0, 2])
        >>> to_labels([3.0, np.nan, 3.0])
        array([ 0, -1,  0])
    """
    # the dtype asked for before the values, as in aggregate(); the values in native byte order, which numba
    # compiles
    labels_dtype = label_dtype(dtype)
    arr = cast_into_native_order(np.asanyarray(values))
    if arr.ndim != 1:
        raise ValueError(VALUES_NOT_1D)
    check_label_room(arr.shape[0], labels_dtype)
    kind = arr.dtype.kind
    width = arr.dtype.itemsize
    if kind in "iub":
        labels, first_row, count = _label_key_column(arr.astype(np.int64, copy=False), labels_dtype)
    elif kind in "mM":
        labels, first_row, count = _label_key_column(arr.view(np.int64), labels_dtype)
    elif kind == "f" and width == 8:
        bits = arr.view(np.int64).copy()
        _fold_floats(arr, bits, _NAN_BITS_64)
        labels, first_row, count = _label_key_column(bits, labels_dtype)
    elif kind == "f" and width <= 4:
        # a float16 is widened: numba has no type for it, and every one of its
        # values is a float32 with the same equalities
        floats = arr.astype(np.float32, copy=False)
        bits = floats.view(np.int32).astype(np.int64)
        _fold_floats(floats, bits, _NAN_BITS_32)
        labels, first_row, count = _label_key_column(bits, labels_dtype)
    elif kind == "c" and width == 16:
        patterns = _complex_patterns(arr, np.float64, np.int64, _NAN_BITS_64)
        labels, first_row, count = _label_pattern_column(patterns, labels_dtype)
    elif kind == "c" and width == 8:
        patterns = _complex_patterns(arr, np.float32, np.int32, _NAN_BITS_32)
        labels, first_row, count = _label_pattern_column(patterns, labels_dtype)
    elif kind in "SU":
        labels, first_row, count = _label_pattern_column(_byte_patterns(arr, width), labels_dtype)
    elif return_uniques:
        # the objects, which numba cannot read and the numpy implementation hashes,
        # and the dtypes without a numba type
        return to_labels_np(arr, sort=sort, missing=missing, dtype=labels_dtype, return_uniques=True)
    else:
        return to_labels_np(arr, sort=sort, missing=missing, dtype=labels_dtype)
    # the value of every label is the value it appeared with first; the values in no group are looked for among
    # the distinct values, not the rows
    new_label, uniques = order_labels(
        arr, first_row[:count], labels_dtype, sort=sort, missing=missing, return_uniques=return_uniques
    )
    if new_label is not None:
        _renumber(labels, new_label)
    if uniques is None:
        return labels
    return Labeling(labels=labels, uniques=uniques)


def _label_key_column(
    keys: npt.NDArray[np.int64], dtype: np.dtype[np.integer[Any]]
) -> tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.int64], int]:
    """The labels of the keys of a column, in the chunks of the threads where
    that pays.  The arrays are numpy's: a big one in huge pages is touched
    the first time nine times quicker than numba's.
    """
    rows = keys.shape[0]
    labels = np.empty(rows, dtype=dtype)
    n_threads = mt.mt_thread_count()
    if n_threads > 1 and rows >= mt.LABEL_MT_MIN_VALUES:
        merged = mt.run_in_team(n_threads, _label_keys_mt, keys, labels, n_threads)
        if merged is not None:
            return labels, merged[0], merged[1]
    first_row = np.empty(rows, dtype=np.int64)
    count = _label_keys_into(keys, labels, first_row, rows + 1, np.zeros(1, dtype=np.int64))
    return labels, first_row, count


def _label_keys_mt(
    keys: npt.NDArray[np.int64], labels: npt.NDArray[np.integer[Any]], n_chunks: int
) -> tuple[npt.NDArray[np.int64], int] | None:
    """The first row of every label and their number, labeled across the
    threads; None where too many keys are distinct
    (``mt.LABEL_MT_NEW_VALUE_SHARE``).

    Every thread labels a chunk with a table of its own; the distinct values
    are merged in chunk order (the order of first appearance) and the chunks
    renumbered: the labels of the sequential pass, bit for bit.
    """
    rows = keys.shape[0]
    cap = rows // n_chunks // mt.LABEL_MT_NEW_VALUE_SHARE
    if cap == 0:
        return None
    first_rows = np.empty((n_chunks, cap), dtype=np.int64)
    counts = np.zeros(n_chunks, dtype=np.int64)
    gave_up = np.zeros(1, dtype=np.int64)
    _label_chunks(keys, labels, first_rows, counts, gave_up)
    if gave_up[0]:
        return None
    merged_labels = np.empty((n_chunks, cap), dtype=np.int64)
    first_row = np.empty(int(counts.sum()), dtype=np.int64)
    count = _merge_chunks(keys, first_rows, counts, merged_labels, first_row)
    _renumber_chunks(labels, merged_labels)
    return first_row, count


def _label_pattern_column(
    patterns: npt.NDArray[np.uint8], dtype: np.dtype[np.integer[Any]]
) -> tuple[npt.NDArray[np.integer[Any]], npt.NDArray[np.int64], int]:
    """The labels of the patterns of a column, in arrays of numpy - see :func:`_label_key_column`."""
    rows = patterns.shape[0]
    labels = np.empty(rows, dtype=dtype)
    first_row = np.empty(rows, dtype=np.int64)
    return labels, first_row, _label_patterns_into(patterns, labels, first_row)


def _complex_patterns(
    values: npt.NDArray[np.complexfloating], float_dtype: Any, int_dtype: Any, nan_bits: int
) -> npt.NDArray[np.uint8]:
    """The complex values as the rows of a byte matrix: the folded bits of their two parts."""
    parts = np.ascontiguousarray(values).view(float_dtype)
    bits = parts.view(int_dtype).copy()
    _fold_complex(parts, bits, nan_bits)
    patterns: npt.NDArray[np.uint8] = bits.view(np.uint8).reshape(values.shape[0], values.dtype.itemsize)
    return patterns


def factorize(
    values: npt.ArrayLike, *, sort: bool = False, missing: Any = MISSING_VALUES, dtype: npt.DTypeLike = np.intp
) -> Labeling:
    """``to_labels(..., return_uniques=True)`` under the name of pandas: always the ``Labeling``, which unpacks
    into ``labels, uniques`` as ``pandas.factorize`` returns them - from jitted code as well."""
    return to_labels(values, sort=sort, missing=missing, dtype=dtype, return_uniques=True)


@register_overload(factorize)
def _factorize_overload(
    values: Any, sort: bool = False, missing: Any = MISSING_VALUES, dtype: Any = None
) -> Callable[..., Labeling]:
    """The jitted body of :func:`factorize`: the one of :func:`to_labels` with ``return_uniques=True``."""
    # the two missing= a jitted call takes, each passed on as a constant: the default, or nothing
    if _resolve_compiled_missing(missing):

        def body(values: Any, sort: bool = False, missing: Any = MISSING_VALUES, dtype: Any = None) -> Labeling:
            return to_labels(values, sort=sort, dtype=dtype, return_uniques=True)

        return body

    def body_every_value(values: Any, sort: bool = False, missing: Any = MISSING_VALUES, dtype: Any = None) -> Labeling:
        return to_labels(values, sort=sort, missing=(), dtype=dtype, return_uniques=True)

    return body_every_value


@register_overload(to_labels)
def _to_labels_overload(
    values: Any, sort: bool = False, missing: Any = MISSING_VALUES, dtype: Any = None, return_uniques: Any = False
) -> Callable[..., Any]:
    """The jitted body of :func:`to_labels`, per dtype of the values and of
    the labels and per ``return_uniques``; the result of the python call."""
    if not isinstance(values, nb.types.Array) or values.ndim != 1:
        raise nb.errors.TypingError(TO_LABELS_VALUES_NOT_1D)
    # the default takes the nan and the NaT out, ``()`` nothing and ``None`` nothing that can occur: known at the
    # compile
    is_dropping = _resolve_compiled_missing(missing)
    # the labels alone or the labeling: the type of the result, known at the compile
    compose = _compose_labeling if _resolve_compiled_return_uniques(return_uniques) else _compose_labels
    # the dtype of the labels is known at the compile: a numpy integer type or
    # a dtype of one, intp where none is given
    try:
        labels_dtype = label_dtype(_numpy_dtype_of(dtype))
    except TypeError as error:
        raise nb.errors.TypingError(TO_LABELS_REFUSED.format(error=error)) from None
    labels_type = labels_dtype.type
    labels_max = int(np.iinfo(labels_dtype).max)
    dtype_name = str(labels_dtype)
    # the refusal of a missing value where its label -1 does not fit, none where it does
    missing_refusal = LABEL_OF_MISSING_NOT_UNSIGNED.format(dtype=labels_dtype) if labels_dtype.kind == "u" else ""
    values_dtype = nb.np.numpy_support.as_dtype(values.dtype)
    kind = values_dtype.kind
    width = values_dtype.itemsize
    body: Callable[..., Any]
    if kind in "iub":

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(values.astype(np.int64), labels)
            return compose(labels, values[first_row[:count]], sort)

    elif kind in "mM":

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(values.view(np.int64), labels)
            uniques = values[first_row[:count]]
            if is_dropping:
                uniques = _drop_missing(labels, uniques, missing_refusal)
            if sort:
                # numba does not order dates: the ticks do, with the NaT - the
                # smallest tick - wrapped to the largest, so that it comes last
                # as numpy sorts it
                order = np.argsort(uniques.view(np.int64) - 1)
                return compose(_ranked(labels, order), uniques[order], False)
            return compose(labels, uniques, False)

    elif kind == "f" and width == 8:

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(_float_bits64(values), labels)
            uniques = values[first_row[:count]]
            if is_dropping:
                uniques = _drop_missing(labels, uniques, missing_refusal)
            return compose(labels, uniques, sort)

    elif kind == "f" and width == 4:

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_keys(_float_bits32(values), labels)
            uniques = values[first_row[:count]]
            if is_dropping:
                uniques = _drop_missing(labels, uniques, missing_refusal)
            return compose(labels, uniques, sort)

    elif kind == "c" and width == 16:

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_complex_patterns128(values), labels)
            uniques = values[first_row[:count]]
            if is_dropping:
                uniques = _drop_missing(labels, uniques, missing_refusal)
            return compose(labels, uniques, sort)

    elif kind == "c" and width == 8:

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_complex_patterns64(values), labels)
            uniques = values[first_row[:count]]
            if is_dropping:
                uniques = _drop_missing(labels, uniques, missing_refusal)
            return compose(labels, uniques, sort)

    elif kind in "SU":

        def body(
            values: Any,
            sort: bool = False,
            missing: Any = MISSING_VALUES,
            dtype: Any = None,
            return_uniques: Any = False,
        ) -> Any:
            labels = _new_labels(values.shape[0], labels_type, labels_max, dtype_name)
            first_row, count = _label_patterns(_byte_patterns(values, width), labels)
            return compose(labels, values[first_row[:count]], sort)

    else:
        raise nb.errors.TypingError(TO_LABELS_NOT_COMPILED.format(dtype=values_dtype))
    return body


def _resolve_compiled_missing(missing: Any) -> bool:
    """Whether a jitted call takes the nan and the NaT out (``missing`` omitted) or nothing (``()``, and ``None``,
    which cannot occur in a column of a numba type); any other ``missing`` is refused with a ``TypingError``: numba
    types a tuple by the types of its values, so an explicit ``MISSING_VALUES`` is no default to it."""
    # (an omitted argument arrives as the default of the overload itself)
    if missing is MISSING_VALUES or isinstance(missing, nb.types.Omitted):
        return True
    if isinstance(missing, nb.types.NoneType) or (isinstance(missing, nb.types.BaseTuple) and len(missing) == 0):
        return False
    raise nb.errors.TypingError(TO_LABELS_MISSING_NOT_COMPILED.format(missing=missing))


def _resolve_compiled_return_uniques(return_uniques: Any) -> bool:
    """Whether a jitted call asks for the labeling (``return_uniques=True``) or the labels alone (``False``,
    omitted); a ``return_uniques`` that is no constant is refused with a ``TypingError``: the type of the result
    depends on it."""
    # (an omitted argument arrives as the default of the overload itself; numba types the arguments without their
    # constants first, and asks again with them where that is refused)
    if return_uniques is False or isinstance(return_uniques, nb.types.Omitted):
        return False
    if isinstance(return_uniques, nb.types.BooleanLiteral):
        return bool(return_uniques.literal_value)
    raise nb.errors.TypingError(TO_LABELS_RETURN_UNIQUES_NOT_CONSTANT.format(return_uniques=return_uniques))


def _numpy_dtype_of(dtype: Any) -> Any:
    """The numpy dtype a numba type of the ``dtype`` argument stands for:
    ``np.int32`` (a number class), ``np.dtype("int32")`` or none."""
    if dtype is None or isinstance(dtype, (nb.types.NoneType, nb.types.Omitted)):
        return np.intp
    if isinstance(dtype, nb.types.NumberClass):
        return nb.np.numpy_support.as_dtype(dtype.instance_type)
    if isinstance(dtype, nb.types.DType):
        return nb.np.numpy_support.as_dtype(dtype.dtype)
    raise nb.errors.TypingError(TO_LABELS_DTYPE_NOT_INTEGER.format(dtype=dtype))


@njit_stable
def _new_labels(rows: int, labels_type: Any, labels_max: int, dtype_name: str) -> npt.NDArray[np.integer[Any]]:
    """An empty labels array of ``rows`` entries, refused where the dtype is too
    narrow for them - see :func:`numpy_groupies.npg_numpy.labeling.check_label_room`."""
    if rows - 1 > labels_max:
        raise OutOfRangeError(LABELS_DO_NOT_FIT_PREFIX + dtype_name + ".")
    return np.empty(rows, dtype=labels_type)


@njit_stable
def _compose_labeling(labels: npt.NDArray[np.integer[Any]], uniques: npt.NDArray[np.generic], sort: bool) -> Labeling:
    """The labeling a jitted caller asks for with ``return_uniques=True``; ``sort`` counts the
    labels in the sorted order of their values (the nan last)."""
    if sort:
        order = np.argsort(uniques)
        return Labeling(_ranked(labels, order), uniques[order])
    return Labeling(labels, uniques)


@njit_stable
def _compose_labels(
    labels: npt.NDArray[np.integer[Any]], uniques: npt.NDArray[np.generic], sort: bool
) -> npt.NDArray[np.integer[Any]]:
    """The labels alone, the default of a jitted caller - see :func:`_compose_labeling`."""
    if sort:
        ranked: npt.NDArray[np.integer[Any]] = _ranked(labels, np.argsort(uniques))
        return ranked
    return labels


@njit_stable
def _ranked(labels: npt.NDArray[np.integer[Any]], order: npt.NDArray[np.int64]) -> Any:
    """The labels counted in the order given, in the dtype of the labels; the label -1 stays."""
    rank = _rank_of(order)
    ranked = np.empty_like(labels)
    for i in range(labels.shape[0]):
        label = labels[i]
        ranked[i] = label if label < 0 else rank[label]
    return ranked


@njit_stable
def _drop_missing(
    labels: npt.NDArray[np.integer[Any]], uniques: npt.NDArray[np.generic], refusal: str
) -> npt.NDArray[np.generic]:
    """The distinct values without the missing ones, the labels renumbered in place: -1 for a missing value, the
    others counted on without them - :func:`numpy_groupies.npg_numpy.labeling.order_labels` in
    compiled code.  ``refusal`` is the message where the label -1 does not fit, empty where it does."""
    renumbered = np.empty(uniques.shape[0], dtype=np.int64)
    n_kept = 0
    for k in range(uniques.shape[0]):
        if is_missing(uniques[k]):
            renumbered[k] = -1
        else:
            renumbered[k] = n_kept
            n_kept += 1
    if n_kept == uniques.shape[0]:
        return uniques
    if len(refusal) > 0:
        raise OutOfRangeError(refusal)
    _renumber(labels, renumbered)
    return uniques[renumbered >= 0]


@njit_stable
def _renumber(labels: npt.NDArray[np.integer[Any]], renumbered: npt.NDArray[np.integer[Any]]) -> None:
    """Replace every label by its new one, in place."""
    for i in range(labels.shape[0]):
        labels[i] = renumbered[labels[i]]


@njit_stable
def _rank_of(order: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """The place of every position in the order: the inverse of the permutation ``order``."""
    rank = np.empty(order.shape[0], dtype=np.int64)
    for i in range(order.shape[0]):
        rank[order[i]] = i
    return rank


@njit_stable
def _label_keys(keys: npt.NDArray[np.int64], labels: npt.NDArray[np.integer[Any]]) -> tuple[npt.NDArray[np.int64], int]:
    """Write the labels of the keys; the first row of every label and the number of the labels.

    The entry of the jitted callers, which have no arrays of numpy to bring:
    sequential, with the arrays of numba.
    """
    rows = keys.shape[0]
    # the first row of every label: there are no more labels than rows
    first_row = np.empty(rows, dtype=np.int64)
    count = _label_keys_into(keys, labels, first_row, rows + 1, np.zeros(1, dtype=np.int64))
    return first_row, count


@njit_stable
def _label_patterns(
    patterns: npt.NDArray[np.uint8], labels: npt.NDArray[np.integer[Any]]
) -> tuple[npt.NDArray[np.int64], int]:
    """Write the labels of the rows of the byte matrix; the first row of every label and their number."""
    first_row = np.empty(patterns.shape[0], dtype=np.int64)
    count = _label_patterns_into(patterns, labels, first_row)
    return first_row, count


@njit_stable
def _grown(size: int) -> int:
    """The size of the table after the one given: fourfold while it is small, twice from there on."""
    if size < _FAST_GROWTH_BELOW:
        return size * 4
    return size * 2


@njit_stable
def _label_keys_into(
    keys: npt.NDArray[np.int64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    cap: int,
    gave_up: npt.NDArray[np.int64],
) -> int:
    """Label the keys by their value, in a table that grows with the distinct ones.

    The labels and the first row of every label are written into the arrays of
    the caller, the number of the labels is the answer - or -2 where there are
    more of them than the cap, which is the way a chunk of the parallel
    labeling gives up.
    """
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    # the row the pass stopped at, so that it continues where it left off
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_values(keys, table, labels, first_row, state, cap, gave_up)
        if count != _TABLE_FULL:
            return count
        # the table is full enough: a bigger one keeps the probes short.  Only
        # the distinct keys move into it, so the work is the number of them and
        # not the number of the rows
        size = _grown(size)
        table = _rehash_keys(table, size)


@njit_stable
def _label_patterns_into(
    patterns: npt.NDArray[np.uint8], labels: npt.NDArray[np.integer[Any]], first_row: npt.NDArray[np.int64]
) -> int:
    """Label the rows of the byte matrix by their pattern, in a table that grows.

    The labels and the first row of every label are written into the arrays of
    the caller, the number of the labels is the answer.
    """
    size = _MIN_TABLE_SLOTS
    table = np.zeros((size, 2), dtype=np.uint64)
    state = np.zeros(2, dtype=np.int64)
    while True:
        count = _label_rows(patterns, table, labels, first_row, state)
        if count != _TABLE_FULL:
            return count
        size = _grown(size)
        table = _rehash_patterns(table, size)


@njit_stable
def _label_values(
    keys: npt.NDArray[np.int64],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
    cap: int,
    gave_up: npt.NDArray[np.int64],
) -> int:
    """Label rows by equal values in one pass over a paired (key, label+1) table.

    Keeping key and label in one cache line halves the random misses per probe;
    the label of an empty slot is 0, so no key value needs a reserved marker.
    Two fifths of the slots stay empty, which ends every probe.

    The pass returns -1 where the table is three fifths full - the caller
    then hands a bigger table over and the pass continues where it stopped -
    and -2 where a new value is one more than the cap allows, or where
    another chunk of the parallel labeling has given up already: the flag is
    shared, and looked at only where a new value turns up."""
    mask = table.shape[0] - 1
    next_label = state[1]
    for j in range(state[0], keys.shape[0]):
        key = keys[j]
        slot = np.int64(hash_key(key) & mask)
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if next_label == cap or gave_up[0] != 0:
                    gave_up[0] = 1
                    return _GAVE_UP
                if _MAX_LOAD_DEN * (next_label + 1) > _MAX_LOAD_NUM * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return _TABLE_FULL
                next_label += 1
                table[slot, 0] = np.uint64(key)
                table[slot, 1] = np.uint64(next_label)
                first_row[next_label - 1] = j
                lab = np.uint64(next_label)
                break
            if table[slot, 0] == np.uint64(key):
                break
            slot = (slot + 1) & mask
        labels[j] = np.int64(lab - 1)
    state[1] = next_label
    return int(next_label)


@njit_stable(parallel=True)
def _label_chunks(
    keys: npt.NDArray[np.int64],
    labels: npt.NDArray[np.integer[Any]],
    first_rows: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    gave_up: npt.NDArray[np.int64],
) -> None:
    """Label every chunk of the rows by itself, a thread and a table each.

    The labels of a chunk count from zero and the first rows from the start of
    the chunk; ``first_rows`` has a row per chunk, as long as the labels a
    chunk may hand out.  One chunk per thread and not several: every chunk
    pays for a table of its own and for its share of the merge.
    """
    n_chunks = first_rows.shape[0]
    cap = first_rows.shape[1]
    rows = keys.shape[0]
    for c in nb.prange(n_chunks):
        start = c * rows // n_chunks
        stop = (c + 1) * rows // n_chunks
        counts[c] = _label_keys_into(keys[start:stop], labels[start:stop], first_rows[c], cap, gave_up)


@njit_stable
def _merge_chunks(
    keys: npt.NDArray[np.int64],
    first_rows: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    merged_labels: npt.NDArray[np.int64],
    first_row: npt.NDArray[np.int64],
) -> int:
    """Label the distinct values of the chunks, in the order of the chunks.

    A value appears first in the first chunk that holds it, and within a chunk
    the labels count in the order of the first appearance already - so the
    chunks in their order, each in the order of its labels, is the order of the
    first appearance in the whole column.  ``merged_labels`` answers the label
    of the column for every label of every chunk, ``first_row`` the row every
    label of the column appeared in first.
    """
    n_chunks = first_rows.shape[0]
    rows = keys.shape[0]
    size = _MIN_TABLE_SLOTS
    while _MAX_LOAD_DEN * counts.sum() > _MAX_LOAD_NUM * size:
        size *= 2
    mask = size - 1
    table = np.zeros((size, 2), dtype=np.uint64)
    next_label = 0
    for c in range(n_chunks):
        start = c * rows // n_chunks
        for local in range(counts[c]):
            row = start + first_rows[c, local]
            key = keys[row]
            slot = np.int64(hash_key(key) & mask)
            while True:
                lab = table[slot, 1]
                if lab == 0:
                    next_label += 1
                    table[slot, 0] = np.uint64(key)
                    table[slot, 1] = np.uint64(next_label)
                    first_row[next_label - 1] = row
                    lab = np.uint64(next_label)
                    break
                if table[slot, 0] == np.uint64(key):
                    break
                slot = (slot + 1) & mask
            merged_labels[c, local] = np.int64(lab - 1)
    return next_label


@njit_stable(parallel=True)
def _renumber_chunks(labels: npt.NDArray[np.integer[Any]], merged_labels: npt.NDArray[np.int64]) -> None:
    """Replace the labels of the chunks by the labels of the column, every thread in its chunk."""
    n_chunks = merged_labels.shape[0]
    rows = labels.shape[0]
    for c in nb.prange(n_chunks):
        of_chunk = merged_labels[c]
        for i in range(c * rows // n_chunks, (c + 1) * rows // n_chunks):
            labels[i] = of_chunk[labels[i]]


@njit_stable
def _label_rows(
    patterns: npt.NDArray[np.uint8],
    table: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.integer[Any]],
    first_row: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
) -> int:
    """Label the rows of the byte matrix by their pattern, in one pass over the table.

    Every slot of the table holds the hash of the pattern and the label plus
    one; a slot with a zero label is empty.  Two patterns with the same hash are
    compared byte by byte, so a collision of the hashes costs a comparison and
    merges nothing.

    The pass returns -1 where the table is three fifths full - the
    caller then hands a bigger table over and the pass continues where it
    stopped."""
    mask = table.shape[0] - 1
    width = patterns.shape[1]
    next_label = state[1]
    for j in range(state[0], patterns.shape[0]):
        key = np.uint64(hash_pattern(patterns[j], width))
        slot = np.int64(key & np.uint64(mask))
        while True:
            lab = table[slot, 1]
            if lab == 0:
                if _MAX_LOAD_DEN * (next_label + 1) > _MAX_LOAD_NUM * (mask + 1):
                    state[0] = j
                    state[1] = next_label
                    return _TABLE_FULL
                next_label += 1
                table[slot, 0] = key
                table[slot, 1] = np.uint64(next_label)
                first_row[next_label - 1] = j
                lab = np.uint64(next_label)
                break
            if table[slot, 0] == key and rows_equal(patterns, first_row[lab - 1], j, width):
                break
            slot = (slot + 1) & mask
        labels[j] = np.int64(lab - 1)
    state[1] = next_label
    return int(next_label)


@njit_stable
def _rehash_keys(table: npt.NDArray[np.uint64], size: int) -> npt.NDArray[np.uint64]:
    """The table of the keys in a bigger one of the given size, with the same labels.

    Only the keys that are in the table move into the new one, so the work is
    the number of the distinct values and not the number of the rows.
    """
    new_table = np.zeros((size, 2), dtype=np.uint64)
    mask = size - 1
    for slot in range(table.shape[0]):
        lab = table[slot, 1]
        if lab == 0:
            continue
        key = table[slot, 0]
        target = np.int64(hash_key(int(np.int64(key))) & mask)
        while new_table[target, 1] != 0:
            target = (target + 1) & mask
        new_table[target, 0] = key
        new_table[target, 1] = lab
    return new_table


@njit_stable
def _rehash_patterns(table: npt.NDArray[np.uint64], size: int) -> npt.NDArray[np.uint64]:
    """The table of the patterns in a bigger one of the given size, with the same labels.

    The hash of a pattern does not depend on the size of the table, so the
    slots are only moved - and the patterns are not hashed again.
    """
    new_table = np.zeros((size, 2), dtype=np.uint64)
    mask = size - 1
    for slot in range(table.shape[0]):
        lab = table[slot, 1]
        if lab == 0:
            continue
        key = table[slot, 0]
        target = np.int64(key & np.uint64(mask))
        while new_table[target, 1] != 0:
            target = (target + 1) & mask
        new_table[target, 0] = key
        new_table[target, 1] = lab
    return new_table


@njit_stable
def _float_bits64(values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """The bits of the float64 values, as the keys of the hash labeling - see :func:`_fold_floats`."""
    bits = np.ascontiguousarray(values).view(np.int64).copy()
    _fold_floats(values, bits, _NAN_BITS_64)
    return bits


@njit_stable
def _float_bits32(values: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
    """The bits of the float32 values, as the keys of the hash labeling - see :func:`_fold_floats`."""
    bits = np.ascontiguousarray(values).view(np.int32).astype(np.int64)
    _fold_floats(values, bits, _NAN_BITS_32)
    return bits


@njit_stable
def _fold_floats(values: npt.NDArray[np.floating], bits: npt.NDArray[np.int64], nan_bits: int) -> None:
    """Fold the two zeros and the nans of every payload onto one bit pattern
    each, in their bits."""
    for i in range(values.shape[0]):
        value = values[i]
        if value == 0.0:
            bits[i] = 0
        elif value != value:  # a nan
            bits[i] = nan_bits


@njit_stable
def _complex_patterns128(values: npt.NDArray[np.complex128]) -> npt.NDArray[np.uint8]:
    """The complex128 values as the rows of a byte matrix: the folded bits of
    their two parts (:func:`_fold_complex`)."""
    parts = np.ascontiguousarray(values).view(np.float64)
    bits = parts.view(np.int64).copy()
    _fold_complex(parts, bits, _NAN_BITS_64)
    return bits.view(np.uint8).reshape(values.shape[0], 16)


@njit_stable
def _complex_patterns64(values: npt.NDArray[np.complex64]) -> npt.NDArray[np.uint8]:
    """The complex64 values as the rows of a byte matrix: the folded bits of their two parts."""
    parts = np.ascontiguousarray(values).view(np.float32)
    bits = parts.view(np.int32).copy()
    _fold_complex(parts, bits, _NAN_BITS_32)
    return bits.view(np.uint8).reshape(values.shape[0], 8)


@njit_stable
def _fold_complex(parts: npt.NDArray[np.floating], bits: npt.NDArray[np.signedinteger], nan_bits: int) -> None:
    """Fold the zeros of the parts onto one pattern and a value with a nan in
    either part onto the nan, in the bits; real and imaginary part alternate.
    """
    for i in range(parts.shape[0] // 2):
        real = parts[2 * i]
        imag = parts[2 * i + 1]
        if real != real or imag != imag:
            bits[2 * i] = nan_bits
            bits[2 * i + 1] = nan_bits
        else:
            if real == 0.0:
                bits[2 * i] = 0
            if imag == 0.0:
                bits[2 * i + 1] = 0


@njit_stable
def _byte_patterns(values: npt.NDArray[np.generic], width: int) -> npt.NDArray[np.uint8]:
    """The values as the rows of a byte matrix, one row per value."""
    contiguous = np.ascontiguousarray(values)
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], width)
