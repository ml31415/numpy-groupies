"""The arithmetic of integers held in two words, for the kernels: the exact
sums of the mean and of the moments, the exact deviations of the moments and
the exact distances between ticks.

A sum is ``high * 2**64 + low`` in two int64: ``low`` is the sum wrapped into
int64, ``high`` counts the wraps (+1 up, -1 down).  The low word adds as uint64
bits, where a wrap is defined.  Exact for groups of fewer than 2**63 values.
A magnitude or a product is two uint64 words, ``high * 2**64 + low``.

Two sections: first the integer operations, words in and words out (the
representation, then add, multiply, shift, divide); then the operations that
round into a float64.
"""

import math
from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.validation import EXACT_FLOAT64_INTEGER_LIMIT

# the largest uint64, the bits of the int64 -1
_ALL_BITS = np.uint64(0xFFFFFFFFFFFFFFFF)
# the largest int64 as a uint64: the bits above it are the ones of a negative int64
_INT64_MAX_BITS = np.uint64(2**63 - 1)
# 2**63 as a uint64: the sign bit of an int64, and the offset of ``bias_int64``
_SIGN_BIT = np.uint64(9223372036854775808)
_SIGN_SHIFT = np.uint64(63)
_ONE = np.uint64(1)
_ZERO = np.uint64(0)
# the bits of a half word, and the largest number it holds
_HALF_SHIFT = np.uint64(32)
_HALF_MASK = np.uint64(0xFFFFFFFF)
# the bits the long division of the rounding draws at the least: the 53 of a
# float64, the bit that rounds them and one below it
_ROUNDING_FLOOR = np.uint64(2**54)


# ---------------------------------------------------------------------------
# integer operations: words in, words out


@njit_stable
def _bits_of_int64(value: int) -> np.uint64:
    """The two's-complement bits of an int64 as a uint64 (``value + 2**64`` if
    negative), in two halves rather than a cast of a negative number."""
    if value >= 0:
        return np.uint64(value)
    return _ALL_BITS - np.uint64(-(value + 1))


@njit_stable
def _int64_of_bits(bits: np.uint64) -> int:
    """The int64 whose two's-complement bits a uint64 holds; the inverse of ``_bits_of_int64``."""
    if bits <= _INT64_MAX_BITS:
        return int(np.int64(bits))
    return -int(np.int64(_ALL_BITS - bits)) - 1


@njit_stable
def bias_int64(value: int) -> np.uint64:
    """``value + 2**63`` as a uint64 (order-preserving; the distance of two is
    exact): the bits of the int64 with the sign bit flipped."""
    return _bits_of_int64(value) ^ _SIGN_BIT


@njit_stable
def unbias_int64(biased: np.uint64) -> int:
    """The inverse of ``bias_int64``."""
    return _int64_of_bits(biased ^ _SIGN_BIT)


# no body of its own: numba compiles the implementation of its overload for the
# argument types
def split_into_words(val: float) -> tuple[int, int]:
    """An integer as the words it adds to a sum: the 2**64 it holds beyond
    int64, and the int64 of the rest."""
    raise NotImplementedError


@register_overload(split_into_words)
def _split_into_words_overload(val: float) -> Callable[..., tuple[int, int]]:
    # the type of the value in the typing of the overload - the checker knows
    # no attribute of a numba type
    val_type: Any = val
    if isinstance(val, nb.types.Integer) and not val_type.signed and val_type.bitwidth == 64:

        def _impl_uint64(val: float) -> tuple[int, int]:
            # a uint64 beyond the largest int64 is 2**64 plus the int64 of its
            # very bits
            return 1 if val > _INT64_MAX_BITS else 0, _int64_of_bits(np.uint64(val))

        return _impl_uint64

    def _impl_int64(val: float) -> tuple[int, int]:
        # every other integer and the booleans are an int64 as they are
        return 0, int(np.int64(val))

    return _impl_int64


@njit_stable
def _split_halves(value: int | np.integer) -> tuple[np.int64, np.int64]:
    """The high and the low 32 bits of a 64-bit integer, as int64 - the value
    is ``high * 2**32 + low`` for a signed and an unsigned one alike."""
    return np.int64(value >> 32), np.int64(value & 0xFFFFFFFF)


@njit_stable
def _magnitude_of_words(high: int, low: int) -> tuple[bool, np.uint64, np.uint64]:
    """The sign and the high and low word of the magnitude of ``high * 2**64 +
    low``; assumes a magnitude below 2**127."""
    low_bits = _bits_of_int64(low)
    top = high - 1 if low < 0 else high
    if top >= 0:
        return False, np.uint64(top), low_bits
    if low_bits == _ZERO:
        return True, np.uint64(-top), _ZERO
    return True, np.uint64(-(top + 1)), _ALL_BITS - low_bits + _ONE


@njit_stable
def compose_int64(negative: bool, magnitude: np.uint64) -> int:
    """The int64 of a sign and a magnitude; a negative sign with magnitude zero is zero."""
    if negative and magnitude != _ZERO:
        return _int64_of_bits(_ALL_BITS - magnitude + _ONE)
    return _int64_of_bits(magnitude)


@njit_stable
def add_with_carry(low: int, value: int) -> tuple[int, int]:
    """The int64-wrapped sum of two int64 and its carry into the high word: 1
    past the largest int64, -1 past the smallest, else 0."""
    low_bits = _bits_of_int64(low)
    value_bits = _bits_of_int64(value)
    room = _ALL_BITS - low_bits
    total = value_bits - room - _ONE if value_bits > room else low_bits + value_bits
    if ((low_bits ^ total) & (value_bits ^ total)) >> _SIGN_SHIFT:
        return _int64_of_bits(total), 1 if value >= 0 else -1
    return _int64_of_bits(total), 0


@njit_stable
def multiply_words(a: np.uint64, b: np.uint64) -> tuple[np.uint64, np.uint64]:
    """The 128-bit product of two uint64 as (high, low), from the products of
    their 32-bit words; the shifts drop high bits on purpose."""
    word = np.uint64(32)
    mask = np.uint64(0xFFFFFFFF)
    a_high, a_low = a >> word, a & mask
    b_high, b_low = b >> word, b & mask
    low_low = a_low * b_low
    high_low = a_high * b_low
    low_high = a_low * b_high
    middle = (low_low >> word) + (high_low & mask) + (low_high & mask)
    low = (low_low & mask) | (middle << word)
    high = a_high * b_high + (high_low >> word) + (low_high >> word) + (middle >> word)
    return high, low


@njit_stable
def shift_words_right(high: np.uint64, low: np.uint64, shift: int) -> tuple[np.uint64, bool]:
    """``(high * 2**64 + low) >> shift`` and whether a bit set was shifted
    out; assumes ``0 < shift`` and a result that fits one word."""
    if shift >= 128:
        whole = _ZERO
        has_remainder = (high | low) != _ZERO
    elif shift >= 64:
        cut = np.uint64(shift - 64)
        whole = high >> cut
        has_remainder = low != _ZERO or (high & ((_ONE << cut) - _ONE)) != _ZERO
    else:
        cut = np.uint64(shift)
        whole = (low >> cut) | (high << (np.uint64(64) - cut))
        has_remainder = (low & ((_ONE << cut) - _ONE)) != _ZERO
    return whole, has_remainder


@njit_stable
def _divide_words(high: np.uint64, low: np.uint64, divisor: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Quotient and remainder of ``high * 2**64 + low`` by ``divisor``; assumes
    ``high < divisor < 2**63``.  One word: machine division; two: long
    division bit by bit."""
    if high == _ZERO:
        return low // divisor, low % divisor
    remainder = high
    quotient = _ZERO
    for shift in range(63, -1, -1):
        remainder = (remainder << _ONE) | ((low >> np.uint64(shift)) & _ONE)
        quotient = quotient << _ONE
        if remainder >= divisor:
            remainder -= divisor
            quotient |= _ONE
    return quotient, remainder


@njit_stable
def divide_words(high: np.uint64, low: np.uint64, divisor: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Quotient and remainder of ``high * 2**64 + low`` by ``divisor``; assumes
    ``high < divisor < 2**63``.  A divisor below 2**32 divides the 32-bit
    halves of the low word in two machine divisions (each dividend stays below
    ``divisor * 2**32``), a larger one goes bit by bit (``_divide_words``)."""
    if high == _ZERO:
        return low // divisor, low % divisor
    if divisor > _HALF_MASK:
        return _divide_words(high, low, divisor)
    upper = (high << _HALF_SHIFT) | (low >> _HALF_SHIFT)
    upper_quotient = upper // divisor
    lower = ((upper - upper_quotient * divisor) << _HALF_SHIFT) | (low & _HALF_MASK)
    lower_quotient = lower // divisor
    return (upper_quotient << _HALF_SHIFT) | lower_quotient, lower - lower_quotient * divisor


@njit_stable
def cut_mean_of_words(high: int, low: int, count: int) -> tuple[bool, np.uint64]:
    """Sign and floor of the magnitude of the exact mean (the tick of the mean
    of dates); assumes ``0 < count < 2**63``."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words(high, low)
    quotient, _remainder = _divide_words(magnitude_high, magnitude_low, np.uint64(count))
    return negative, quotient


# ---------------------------------------------------------------------------
# operations that round into a float64


@njit_stable
def _round_quotient(quotient: np.uint64, remainder: np.uint64, divisor: np.uint64) -> float:
    """``quotient + remainder / divisor`` rounded once to float64 (ties to
    even); assumes ``remainder < divisor < 2**63``.

    The fraction is drawn into the quotient bit by bit until it holds 55 bits
    (53, the rounding bit, one below); a remainder left sets the lowest bit.
    The scale is taken back with ``ldexp``.
    """
    if remainder == _ZERO:
        return np.float64(quotient)
    scale = 0
    while quotient < _ROUNDING_FLOOR:
        remainder = remainder << _ONE
        quotient = quotient << _ONE
        if remainder >= divisor:
            remainder -= divisor
            quotient |= _ONE
        scale += 1
    if remainder != _ZERO:
        quotient |= _ONE
    return math.ldexp(np.float64(quotient), -scale)


@njit_stable
def _exact_mean_of_words(high: int, low: int, count: int) -> float:
    """The exact mean of the words rounded once to float64; assumes ``0 < count < 2**63``."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words(high, low)
    divisor = np.uint64(count)
    quotient, remainder = _divide_words(magnitude_high, magnitude_low, divisor)
    mean = _round_quotient(quotient, remainder, divisor)
    return -mean if negative else mean


@njit_stable
def round_mean_of_words(high: int, low: int, count: int) -> float:
    """The exact mean of the words rounded once to float64: the float division
    where sum and count are exact floats, else ``_exact_mean_of_words``."""
    if (
        high == 0
        and -EXACT_FLOAT64_INTEGER_LIMIT <= low <= EXACT_FLOAT64_INTEGER_LIMIT
        and count <= EXACT_FLOAT64_INTEGER_LIMIT
    ):
        exact: float = np.float64(low) / np.float64(count)
        return exact
    return _exact_mean_of_words(high, low, count)


@njit_stable
def round_scaled_distance(negative: bool, distance: np.uint64, count: int, remainder: int) -> float:
    """``count * d - remainder`` rounded once to float64, of ``d`` given by its
    sign and its magnitude ``distance``; assumes ``0 <= remainder < count`` and,
    for a positive ``d``, ``distance >= 1``.  The product is formed in two
    words, and the bits shifted out below the 64 kept are one sticky bit."""
    product_high, product_low = multiply_words(distance, np.uint64(count))
    remainder_bits = np.uint64(remainder)
    if negative:
        # -(count * |d| + remainder)
        total_low = product_low + remainder_bits
        if total_low < product_low:
            product_high += _ONE
        product_low = total_low
    else:
        if product_low < remainder_bits:
            product_high -= _ONE
        product_low = product_low - remainder_bits
    magnitude: float
    if product_high == _ZERO:
        magnitude = np.float64(product_low)
    else:
        shift = 0
        top = product_high
        while top != _ZERO:
            top = top >> _ONE
            shift += 1
        whole, has_remainder = shift_words_right(product_high, product_low, shift)
        if has_remainder:
            # far below the 53 bits kept: the rounding sees that a rest was left
            whole |= _ONE
        magnitude = math.ldexp(np.float64(whole), shift)
    return -magnitude if negative else magnitude


@njit_stable
def round_difference(lower: int | np.integer, upper: int | np.integer) -> float:
    """``upper - lower`` of two 64-bit integers rounded once to float64 (a
    float of each end rounds twice, and the difference may leave int64); both
    half differences are exact floats."""
    lower_high, lower_low = _split_halves(lower)
    upper_high, upper_low = _split_halves(upper)
    return np.float64(upper_high - lower_high) * 4294967296.0 + np.float64(upper_low - lower_low)


@njit_stable
def round_middle(lower: int | np.integer, upper: int | np.integer) -> float:
    """``(lower + upper) / 2`` of two 64-bit integers rounded once (the sum may leave int64)."""
    lower_high, lower_low = _split_halves(lower)
    upper_high, upper_low = _split_halves(upper)
    return np.float64(lower_high + upper_high) * 2147483648.0 + np.float64(lower_low + upper_low) * 0.5
