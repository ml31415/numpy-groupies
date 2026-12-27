"""The reductions of the numpy implementation: one number per group, computed in
one pass over the values, without sorting them."""

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    has_wide_longdouble,
    is_complex_input,
    maxval,
    minval,
    scalar_dtype,
)
from numpy_groupies.typing import AFillScalar, AResult, AScalar
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    is_scalar_input,
    is_string_dtype,
    resolve_result_fill_number,
)


def fold_at(
    ufunc: np.ufunc, ret: npt.NDArray[np.generic], group_idx: npt.NDArray[np.integer], a: npt.NDArray[Any] | AScalar
) -> None:
    """``ufunc.at(ret, group_idx, a)``, with ``a`` cast once to the dtype of ``ret`` where that holds every
    value (``ufunc.at`` is much faster for values already in that dtype). A scalar is folded as it is.
    """
    values_dtype = getattr(a, "dtype", None)
    if values_dtype is not None and np.can_cast(values_dtype, ret.dtype):
        a = cast("npt.NDArray[Any]", a).astype(ret.dtype, copy=False)
    ufunc.at(ret, group_idx, a)


def sum_real_groups(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], size: int, dtype: npt.DTypeLike | None = None
) -> npt.NDArray[np.floating]:
    """The sum of the real values of every group, by ``np.bincount``; its weights are float64, so
    longdouble values or a longdouble result asked for in ``dtype`` are summed in longdouble."""
    if has_wide_longdouble(a.dtype, dtype):
        ret = np.zeros(size, dtype=np.longdouble)
        np.add.at(ret, group_idx, a.astype(np.longdouble, copy=False))
        return ret
    return cast(
        "npt.NDArray[np.floating]", np.bincount(group_idx, weights=cast("npt.NDArray[np.floating]", a), minlength=size)
    )


def sum_complex_groups(
    group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], size: int, dtype: npt.DTypeLike | None
) -> npt.NDArray[np.inexact]:
    """The sum of the complex values of every group, in ``dtype``: ``np.bincount``
    takes no complex weights, so the real and imaginary parts are summed apart."""
    ret = np.empty(size, dtype=dtype)
    ret.real = sum_real_groups(group_idx, a.real, size, dtype)
    ret.imag = sum_real_groups(group_idx, a.imag, size, dtype)
    return ret


def sum_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    # the dtype holds the fill (``dtypes.widen_for_fill``)
    dtype = scalar_dtype(a) if dtype is None else np.dtype(dtype)

    if is_scalar_input(a):
        ret = np.bincount(group_idx, minlength=size).astype(dtype, copy=False)
        if a != 1:
            ret *= a
    else:
        exact_integer = False
        if a.dtype.kind in "iu" and np.dtype(dtype).kind in "iu":
            # the kind test above established an integer dtype
            limits = np.iinfo(cast("np.dtype[np.integer]", a.dtype))
            bound = max(abs(int(limits.min)), int(limits.max))
            if a.size * bound > EXACT_FLOAT64_INTEGER_LIMIT:
                bound = max(abs(int(a.min(initial=0))), abs(int(a.max(initial=0))))
                exact_integer = a.size * bound > EXACT_FLOAT64_INTEGER_LIMIT
        if is_complex_input(a):
            ret = sum_complex_groups(group_idx, a, size, dtype)
        elif exact_integer:
            # bincount sums in float64: integer sums beyond 2**53 accumulate in the integer dtype
            ret = np.zeros(size, dtype=dtype)
            np.add.at(ret, group_idx, a.astype(dtype, copy=False))
        else:
            ret = sum_real_groups(group_idx, a, size, dtype).astype(dtype, copy=False)

    if fill_value != 0:
        fill_untouched(group_idx, ret, fill_value)
    return ret


def prod_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.number]:
    dtype = scalar_dtype(a) if dtype is None else np.dtype(dtype)
    # the product of float16 values is rounded once from float32, as numpy's own (its ``ufunc.at`` rounds at every step)
    ret = np.ones(size, dtype=np.float32 if dtype == np.float16 else dtype)
    fold_at(np.multiply, ret, group_idx, a)
    ret = ret.astype(dtype, copy=False)
    if fill_value != 1:
        fill_untouched(group_idx, ret, fill_value)
    return ret


def len_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.int64]:
    # the count is as wide as a pointer
    ret = np.bincount(group_idx, minlength=size).astype(dtype or np.intp, copy=False)
    if fill_value != 0:
        fill_untouched(group_idx, ret, fill_value)
    return ret


def last_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    ret = np.full(size, fill_value, dtype=dtype)
    # repeated indexing leaves the last value
    ret[group_idx] = a
    return ret


def first_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    ret = np.full(size, fill_value, dtype=dtype)
    ret[group_idx[::-1]] = a[::-1]  # same trick as last_op, but in reverse
    return ret


def all_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.bool_],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.bool_]:
    resolve_result_fill_number(fill_value, bool, requested=True)
    ret = np.full(size, fill_value, dtype=bool)
    if not fill_value:
        ret[group_idx] = True
    ret[group_idx.compress(np.logical_not(a))] = False
    return ret


def any_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.bool_],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.bool_]:
    resolve_result_fill_number(fill_value, bool, requested=True)
    ret = np.full(size, fill_value, dtype=bool)
    if fill_value:
        ret[group_idx] = False
    mask = np.asarray(a, dtype=bool)
    # compress is faster for sparse masks, fancy indexing for dense ones (up to ~3x)
    if np.count_nonzero(mask) < mask.size / 2:
        ret[group_idx.compress(mask)] = True
    else:
        ret[group_idx[mask]] = True
    return ret


def pack_string_words(a: npt.NDArray[np.str_]) -> npt.NDArray[np.unsignedinteger]:
    """The strings of ``a`` as rows of 64-bit words that order as the strings do: the code points in the
    narrowest big-endian width that holds the largest of them, several to a word, padded with nuls as numpy
    pads a shorter string.  The strings are in native byte order, as the input casts them
    (``inputs.resolve_value_column``).
    """
    n_chars = a.dtype.itemsize // 4
    codes = np.ascontiguousarray(a).view(np.uint32).reshape(a.size, n_chars)
    largest = int(codes.max(initial=0))
    width = 1 if largest < 1 << 8 else 2 if largest < 1 << 16 else 4
    chars_per_word = 8 // width
    n_words = -(-n_chars // chars_per_word)
    padded = np.zeros((a.size, n_words * chars_per_word), dtype=f">u{width}")
    padded[:, :n_chars] = codes
    return padded.view(">u8")


def string_extreme(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.str_],
    size: int,
    fill_value: AFillScalar,
    is_min: bool,
) -> npt.NDArray[np.str_]:
    """The smallest (or largest) string of every group: numpy has no minimum of strings, so the extreme
    word of every group is folded word by word, over the rows still tied with it (``pack_string_words``).
    """
    ret = np.full(size, fill_value, dtype=a.dtype)
    words = pack_string_words(a)
    ufunc, seed = (np.minimum, np.iinfo(np.uint64).max) if is_min else (np.maximum, 0)
    extreme = np.empty(size, dtype=np.uint64)
    # (None: every row is still tied, and the first word is read as a column, without a gather)
    rows: npt.NDArray[np.intp] | None = None
    groups = group_idx
    for column in range(words.shape[1]):
        word = (words[:, column] if rows is None else words[rows, column]).astype(np.uint64)
        extreme[groups] = seed
        ufunc.at(extreme, groups, word)
        is_tied = word == extreme[groups]
        rows = np.flatnonzero(is_tied) if rows is None else rows[is_tied]
        groups = groups[is_tied]
    # the rows still tied for a group hold the same string
    ret[groups] = a if rows is None else a[rows]
    return ret


def _extreme_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None,
    is_min: bool,
) -> AResult:
    """The smallest (or largest) value of every group."""
    if is_string_dtype(a.dtype):
        return string_extreme(group_idx, cast("Any", a), size, fill_value, is_min=is_min)
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    # the minimum starts from the largest value, the maximum from the smallest
    seed = maxval(dtype) if is_min else minval(dtype)
    with np.errstate(invalid="ignore"):
        ret = np.full(size, fill_value, dtype=dtype)
    if fill_value != seed:
        ret[group_idx] = seed
    with np.errstate(invalid="ignore"):
        fold_at(np.minimum if is_min else np.maximum, ret, group_idx, a)
    return ret


def min_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    return _extreme_op(group_idx, a, size, fill_value, dtype, is_min=True)


def max_op(
    group_idx: npt.NDArray[np.integer],
    a: AResult,
    size: int,
    fill_value: AFillScalar,
    dtype: npt.DTypeLike | None = None,
) -> AResult:
    return _extreme_op(group_idx, a, size, fill_value, dtype, is_min=False)


def allnan_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = bool,
) -> npt.NDArray[np.bool_]:
    return all_op(group_idx, np.isnan(a), size, fill_value=fill_value, dtype=dtype)


def anynan_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = bool,
) -> npt.NDArray[np.bool_]:
    return any_op(group_idx, np.isnan(a), size, fill_value=fill_value, dtype=dtype)


# the complex values ``_square_widened_magnitudes`` widens at a time: a megabyte of complex128, which stays in the cache.
# For up to 100,000 complex64 values the blocks and the plain statement take the same time (0.4 ms); for a million
# the sum of squares takes 3.3 ms in blocks and 4.0 ms without, for four million 15 and 24 ms.
_WIDENED_VALUES = 65536


def _square_widened_magnitudes(a: npt.NDArray[np.number], dtype: np.dtype) -> npt.NDArray[np.floating]:
    """The squared magnitudes ``|a|^2`` of complex values in the float ``dtype``, wider than their parts, computed
    block by block: the widened parts of all values at once leave the cache."""
    # what is computed, for the values of a block at a time:
    #     squares = np.square(a.real, dtype=dtype)
    #     squares += np.square(a.imag, dtype=dtype)
    squares = np.empty(a.size, dtype)
    for start in range(0, a.size, _WIDENED_VALUES):
        block = slice(start, start + _WIDENED_VALUES)
        parts = a[block].astype(np.result_type(a.dtype, dtype)).view(dtype)
        np.square(parts, out=parts)
        np.add(parts[::2], parts[1::2], out=squares[block])
    return squares


def sumofsquares_op(
    group_idx: npt.NDArray[np.integer],
    a: npt.NDArray[np.number],
    size: int,
    fill_value: AScalar,
    dtype: npt.DTypeLike | None = np.dtype(np.float64),
) -> npt.NDArray[np.floating]:
    if np.issubdtype(a.dtype, np.integer):
        a = a.astype(dtype, copy=False)
    ret: npt.NDArray[np.number]
    if np.dtype(dtype).kind in "iu":
        # integer squares accumulate in the integer dtype: float64 weights would round
        ret = np.zeros(size, dtype=np.dtype(dtype))
        np.add.at(ret, group_idx, a.astype(np.dtype(dtype)) ** 2)
    else:
        # squared in the dtype they are added up in: the square of a narrower float rounds, overflows or underflows
        # in its own dtype; the squared magnitude |a|^2 of a complex value is real, like np.var
        square_dtype = np.dtype(np.longdouble if has_wide_longdouble(a.dtype, dtype) else np.float64)
        if a.size > _WIDENED_VALUES and is_complex_input(a) and a.real.dtype != square_dtype:
            squares = _square_widened_magnitudes(a, square_dtype)
        else:
            squares = np.square(a.real, dtype=square_dtype)
            if is_complex_input(a):
                squares += np.square(a.imag, dtype=square_dtype)
        ret = sum_real_groups(group_idx, squares, size)
    result = ret.astype(dtype, copy=False)
    if fill_value != 0:
        counts = np.bincount(group_idx, minlength=size)
        result[counts == 0] = fill_value
    return result


def fill_untouched(idx: npt.NDArray[np.integer], ret: npt.NDArray[np.generic], fill_value: AScalar) -> None:
    """Set the elements of ``ret`` no index of ``idx`` names to ``fill_value``."""
    untouched = np.ones_like(ret, dtype=bool)
    untouched[idx] = False
    ret[untouched] = fill_value


OPS = {
    "sum": sum_op,
    "prod": prod_op,
    "len": len_op,
    "last": last_op,
    "first": first_op,
    "all": all_op,
    "any": any_op,
    "min": min_op,
    "max": max_op,
    "allnan": allnan_op,
    "anynan": anynan_op,
    "sumofsquares": sumofsquares_op,
}
