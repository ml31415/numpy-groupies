"""Two-pass averaging: mean, std and var, plus the Welford moments of the
skewness and the kurtosis.

The mean of integers and of ticks sums every group exactly in two words and
answers the exact quotient - rounded once to a float, or cut towards zero for
an integer answer.  For the moments, integer input is centered on its group's
first value, the global min/max is tracked in the same accumulation pass, and
the exactness gates run between the passes and raise ``OverflowError`` for
the same inputs in every backend.
The answers are floats - and the integers of a mean asked for in an integer
dtype; where numpy's stubs know no element type -
``typing.cast`` is not compiled in nopython mode - a local states the type.
"""

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.rules import rule_float, rule_int64, rule_real_float
from numpy_groupies.npg_numba.kernel.temporal import TickKernel, cut_towards_zero_c
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    INT64_DEVIATION_LIMIT,
    INT64_MIN,
    MOMENTS_NOT_FOR_COMPLEX,
    mean_overflow_message,
    variance_span_overflow_message,
)


# the building blocks and overload shims of this file are jitted: numba
# compiles them from the argument types and ignores these annotations, the
# type checker needs them.  One exception it does not see: numba compares the
# *signature* of an ``@overload`` function with that of the implementation it
# returns, annotations included, so the shim, its overload and every
# alternative implementation must be spelled alike - a lone ``int`` where the
# overload says ``float`` refuses the compile ("Typing and implementation
# arguments differ in argument names")
def _track_extrema(val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]) -> None:
    """The global min/max tracking for the integer limit checks, folded into
    the accumulation pass - replaced per dtype by the overload below, inexact
    input never tracks anything."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_track_extrema)
def _track_extrema_overload(
    val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]
) -> Callable[..., None]:
    if isinstance(val, nb.types.Integer):

        def _impl_integer(val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]) -> None:
            low[0] = min(low[0], val)
            high[0] = max(high[0], val)

        return _impl_integer

    def _impl_inexact(val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]) -> None:
        pass

    return _impl_inexact


# compiled twins of ``validation``'s message builders - numba cannot call a
# python function, but it can compile one
_mean_overflow_message: Callable[[int, int], str] = njit_stable(mean_overflow_message, name="mean_overflow_message")
_span_message: Callable[[str, int], str] = njit_stable(
    variance_span_overflow_message, name="variance_span_overflow_message"
)


@njit_stable
def _span_overflow_message(low: int, high: int) -> str:
    """The numba twin of ``check_integer_variance_span_overflow``."""
    # numba's str() negates int64-min internally, wraps, and then fails to
    # size the string buffer - spell that one value out
    low_text = "-9223372036854775808" if low == INT64_MIN else str(low)
    return _span_message(low_text, high)


def _mean_limit_check(low: float, high: float, count: int) -> None:
    """Refuse integer means float64 cannot compute exactly - replaced per
    dtype by the overload below, a no-op for inexact input."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_mean_limit_check)
def _mean_limit_check_overload(low: float, high: float, count: int) -> Callable[..., None]:
    if not isinstance(low, nb.types.Integer):

        def _impl_inexact(low: float, high: float, count: int) -> None:
            pass

        return _impl_inexact

    if not low.signed:

        def _impl_unsigned(low: float, high: float, count: int) -> None:
            # uint64 is non-negative: the largest magnitude is the maximum;
            # compare by division, count * high would wrap
            if count > 0 and high > EXACT_FLOAT64_INTEGER_LIMIT // count:
                raise OverflowError(_mean_overflow_message(count, high))

        return _impl_unsigned

    def _impl_signed(low: float, high: float, count: int) -> None:
        # -low wraps at int64-min and count * bound wraps - the former is the
        # out-of-range case, the latter compared by division
        if count > 0:
            if low == INT64_MIN:
                # |int64-min| is no int64 - the uint64 constant keeps the
                # reported magnitude from wrapping
                raise OverflowError(_mean_overflow_message(count, np.uint64(2**63)))
            if max(high, -low) > EXACT_FLOAT64_INTEGER_LIMIT // count:
                raise OverflowError(_mean_overflow_message(count, max(high, -low)))

    return _impl_signed


def _span_limit_check(low: float, high: float, count: int) -> None:
    """Refuse integer variances whose exact centering would overflow int64 -
    replaced per dtype by the overload below, a no-op for inexact input."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_span_limit_check)
def _span_limit_check_overload(low: float, high: float, count: int) -> Callable[..., None]:
    if not isinstance(low, nb.types.Integer):

        def _impl_inexact(low: float, high: float, count: int) -> None:
            pass

        return _impl_inexact

    if not low.signed:

        def _impl_unsigned(low: float, high: float, count: int) -> None:
            # uint64 values are non-negative, so high - low cannot wrap
            if count > 0 and high - low > INT64_DEVIATION_LIMIT:
                raise OverflowError(_span_overflow_message(low, high))

        return _impl_unsigned

    def _impl_signed(low: float, high: float, count: int) -> None:
        # signed: only the mixed-sign case can exceed the deviation limit,
        # and high - low itself would wrap there - compare without it
        if count > 0 and low < 0 and high >= 0 and high > INT64_DEVIATION_LIMIT + low:
            raise OverflowError(_span_overflow_message(low, high))

    return _impl_signed


# ---------------------------------------------------------------------------
# the exact sum of the integers of a group, in two words
#
# The sum of a group is ``high * 2**64 + low``, two int64: ``low`` is the sum
# of the values wrapped into int64, and ``high`` counts its wraps - one up
# where the sum passed the largest int64, one down where it passed the
# smallest.  Small values never wrap, so the high word is written only where
# the values are large.  The low word adds as the bits of a uint64, where a
# wrap is defined - an int64 addition of numba promises the compiler none,
# and a check of its wrap would be undefined.  Exact for groups of fewer than
# 2**63 values of any int64, uint64 or narrower integer: the sum stays below
# 2**127 in magnitude, the high word inside int64.

# the largest uint64, the bits of the int64 -1
_ALL_BITS = np.uint64(0xFFFFFFFFFFFFFFFF)
# the largest int64 as a uint64: the bits above it are the ones of a negative int64
_INT64_MAX_BITS = np.uint64(2**63 - 1)
_SIGN_SHIFT = np.uint64(63)
_ONE = np.uint64(1)
_ZERO = np.uint64(0)
# the bits the long division of the rounding draws at the least: the 53 of a
# float64, the bit that rounds them and one below it
_ROUNDING_FLOOR = np.uint64(2**54)

# the columns of the tallies of the mean: per group the count of its values
# and the low word of their sum, side by side - the loop over the values
# finds the two in one line of the cache, while the high word, written where
# it changes alone, lies in an array of its own (measured: a fifth faster than
# the three numbers of a group side by side, at 100,000 groups)
_COUNT, _LOW = 0, 1


@njit_stable(name="bits_of_int64")
def _bits_of_int64_c(value: int) -> np.uint64:
    """The two's-complement bits of an int64, as a uint64: the value itself
    where it is not negative, ``value + 2**64`` where it is - spelled out in
    two halves inside the range of their arithmetic, not as a cast of a
    negative number into an unsigned one.  Compiled, both halves are the same
    bits, and the branch is gone."""
    if value >= 0:
        return np.uint64(value)
    return _ALL_BITS - np.uint64(-(value + 1))


@njit_stable(name="int64_of_bits")
def _int64_of_bits_c(bits: np.uint64) -> int:
    """The int64 whose two's-complement bits a uint64 holds - the inverse of
    ``_bits_of_int64_c``, spelled out the same way."""
    if bits <= _INT64_MAX_BITS:
        return int(np.int64(bits))
    return -int(np.int64(_ALL_BITS - bits)) - 1


@njit_stable(name="add_with_carry")
def _add_with_carry_c(low: int, value: int) -> tuple[int, int]:
    """The sum of two int64, wrapped into int64, and its carry into the high
    word: 1 where it passed the largest int64, -1 where it passed the
    smallest, 0 otherwise.  A wrap needs two operands of one sign and leaves
    a sum of the other, and the sign of either operand tells its direction.
    The sum is taken of the bits, spelled out in two halves inside the range
    of uint64 - compiled, the one addition that wraps."""
    low_bits = _bits_of_int64_c(low)
    value_bits = _bits_of_int64_c(value)
    room = _ALL_BITS - low_bits
    total = value_bits - room - _ONE if value_bits > room else low_bits + value_bits
    if ((low_bits ^ total) & (value_bits ^ total)) >> _SIGN_SHIFT:
        return _int64_of_bits_c(total), 1 if value >= 0 else -1
    return _int64_of_bits_c(total), 0


@njit_stable(name="fold_tallies")
def _fold_tallies_c(
    tallies: npt.NDArray[np.int64],
    high: npt.NDArray[np.int64],
    other_tallies: npt.NDArray[np.int64],
    other_high: npt.NDArray[np.int64],
) -> None:
    """The tallies and the high words of the groups in another chunk of the
    data, added to the ones of this chunk: the counts, and the sums in their
    words - exact, so the order of the chunks changes no bit of the answer."""
    for g in range(tallies.shape[0]):
        low, carry = _add_with_carry_c(tallies[g, _LOW], other_tallies[g, _LOW])
        tallies[g, _COUNT] += other_tallies[g, _COUNT]
        tallies[g, _LOW] = low
        high[g] += other_high[g] + carry


@njit_stable(name="magnitude_of_words")
def _magnitude_of_words_c(high: int, low: int) -> tuple[bool, np.uint64, np.uint64]:
    """The sum ``high * 2**64 + low`` of the words as its sign and the high and
    the low word of its magnitude, both unsigned.  Assumes a magnitude below
    2**127, the one of every sum of fewer than 2**63 values.

    The bits of a negative low word are the int64 plus 2**64, so the high
    word takes one less there; a negative sum is the two's complement of its
    magnitude in the two words.
    """
    low_bits = _bits_of_int64_c(low)
    top = high - 1 if low < 0 else high
    if top >= 0:
        return False, np.uint64(top), low_bits
    if low_bits == _ZERO:
        return True, np.uint64(-top), _ZERO
    return True, np.uint64(-(top + 1)), _ALL_BITS - low_bits + _ONE


@njit_stable(name="divide_words")
def _divide_words_c(high: np.uint64, low: np.uint64, divisor: np.uint64) -> tuple[np.uint64, np.uint64]:
    """The quotient and the remainder of ``high * 2**64 + low`` by the divisor.

    Assumes ``high < divisor < 2**63``: the quotient is a word, and the
    remainder doubled stays one.  A dividend of one word takes the division
    of the machine, one of two the long division, a bit of the low word at a
    time - the mean of a group is a word, so this is the division of the
    groups whose sum leaves a word.
    """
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


@njit_stable(name="round_quotient")
def _round_quotient_c(quotient: np.uint64, remainder: np.uint64, divisor: np.uint64) -> float:
    """``quotient + remainder / divisor``, rounded to the nearest float64 (ties
    to even) once - the float of the exact quotient.  Assumes ``remainder <
    divisor < 2**63``.

    The float of a uint64 rounds correctly by itself; the fraction is drawn
    into the quotient as further bits, by the long division, until it holds
    55 bits at the least - the 53 of the float, the bit that rounds them and
    one below - and a remainder left sets the lowest bit, which stands for
    everything below it: the float of those bits rounds as the exact quotient
    does.  The power of two of the drawn bits is taken back exactly.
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


@njit_stable(name="exact_mean_of_words")
def _exact_mean_of_words_c(high: int, low: int, count: int) -> float:
    """The exact mean of a group from the words of its sum, rounded to the
    nearest float64 once, for every sum.  Assumes ``0 < count < 2**63``."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words_c(high, low)
    divisor = np.uint64(count)
    quotient, remainder = _divide_words_c(magnitude_high, magnitude_low, divisor)
    mean = _round_quotient_c(quotient, remainder, divisor)
    return -mean if negative else mean


@njit_stable(name="mean_of_words")
def _mean_of_words_c(high: int, low: int, count: int) -> float:
    """The exact mean of a group from the words of its sum, rounded to the
    nearest float64 once.  Where the sum and the count are floats exactly,
    the float division rounds the exact quotient itself - the common case,
    the one division of the floats the mean always was, small enough to be
    inlined into the loop over the groups; the others take the long way
    (``_exact_mean_of_words_c``)."""
    if (
        high == 0
        and -EXACT_FLOAT64_INTEGER_LIMIT <= low <= EXACT_FLOAT64_INTEGER_LIMIT
        and count <= EXACT_FLOAT64_INTEGER_LIMIT
    ):
        exact: float = np.float64(low) / np.float64(count)
        return exact
    return _exact_mean_of_words_c(high, low, count)


@njit_stable(name="cut_mean_of_words")
def _cut_mean_of_words_c(high: int, low: int, count: int) -> tuple[bool, np.uint64]:
    """The exact mean of a group from the words of its sum, its fraction cut
    towards zero - the integer answer of numpy's mean (#284) and of the mean
    of ticks (#282): the sign, and the floor of the magnitude, which is the
    cut.  Assumes ``0 < count < 2**63``; the mean lies between the extremes
    of the group, so its magnitude is a word."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words_c(high, low)
    quotient, _remainder = _divide_words_c(magnitude_high, magnitude_low, np.uint64(count))
    return negative, quotient


@njit_stable(name="uint64_of_magnitude")
def _uint64_of_magnitude_c(negative: bool, magnitude: np.uint64) -> np.uint64:
    """The uint64 of a sign and a magnitude - exact for a positive one, a
    negative one wraps like numpy's cast of a negative integer into an
    unsigned dtype."""
    if negative and magnitude != _ZERO:
        return _ALL_BITS - magnitude + _ONE
    return magnitude


@njit_stable(name="int64_of_magnitude")
def _int64_of_magnitude_c(negative: bool, magnitude: np.uint64) -> int:
    """The int64 of a sign and a magnitude - exact up to 2**63 for a negative
    one and 2**63 - 1 for a positive one, the mean of every group of int64;
    the mean of uint64 values beyond 2**63 - 1 wraps into it like numpy's
    cast of it.  A negative sign with the magnitude zero - a negative mean
    above -1, cut - is the zero.  The two's complement of the uint64 answer,
    read as the int64 of its bits."""
    return _int64_of_bits_c(_uint64_of_magnitude_c(negative, magnitude))


# the mean of a group as the answer takes it: the float of an inexact answer,
# the int64 of a signed one (``int`` to the checker), the uint64 of an
# unsigned one - the type follows the one of the fill, a value of the answer
_MeanAnswer = float | np.uint64


def _answer_of_words(fill: float, high: int, low: int, count: int) -> _MeanAnswer:
    """The mean of a group from the words of its sum, in the kind of the
    answer, which its fill is a value of - replaced per dtype of the answer by
    the overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_answer_of_words)
def _answer_of_words_overload(fill: float, high: int, low: int, count: int) -> Callable[..., _MeanAnswer]:
    # the type of the fill in the typing of the overload - the checker knows
    # no attribute of a numba type
    fill_type: Any = fill
    if isinstance(fill, nb.types.Integer) and not fill_type.signed:

        def _impl_unsigned(fill: float, high: int, low: int, count: int) -> _MeanAnswer:
            negative, magnitude = _cut_mean_of_words_c(high, low, count)
            return _uint64_of_magnitude_c(negative, magnitude)

        return _impl_unsigned

    if isinstance(fill, (nb.types.Integer, nb.types.Boolean)):

        def _impl_signed(fill: float, high: int, low: int, count: int) -> _MeanAnswer:
            if high == 0:
                # a sum inside int64, the common case: its floor quotient, cut
                return cut_towards_zero_c(low // count, low % count != 0)
            negative, magnitude = _cut_mean_of_words_c(high, low, count)
            return _int64_of_magnitude_c(negative, magnitude)

        return _impl_signed

    def _impl_float(fill: float, high: int, low: int, count: int) -> _MeanAnswer:
        return _mean_of_words_c(high, low, count)

    return _impl_float


@njit_stable(name="answer_means_of_tallies")
def _answer_means_of_tallies_c(
    out: npt.NDArray[np.number], tallies: npt.NDArray[np.int64], high: npt.NDArray[np.int64], fill: float
) -> None:
    """The mean of every group from the words of its sum, written into the
    answer - the float of the exact quotient for an inexact answer (rounded
    once more where it is a float32), the quotient cut towards zero for an
    integer one - and the fill for a group without a value."""
    for g in range(tallies.shape[0]):
        count = tallies[g, _COUNT]
        if count > 0:
            out[g] = _answer_of_words(fill, high[g], tallies[g, _LOW], count)
        else:
            out[g] = fill


class MeanState(NamedTuple):
    """The state of the mean of inexact values: ``out`` doubles as the running
    sum until the finish divides it by the count of the group, ``tallies``;
    the high words stay empty and the fill of the state is not read - the
    finish takes the one of the call.  The two states of the mean have the
    same fields, so their blocks are typed once for both."""

    out: npt.NDArray[np.inexact]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    fill: npt.NDArray[np.number]


class IntegerMeanState(NamedTuple):
    """The state of the mean of integers and booleans: the answer, the
    tallies of the groups (the count and the low word of the exact sum,
    ``_COUNT`` and ``_LOW``), the high words of the sums (see
    ``_add_with_carry_c``) and the fill of the answer."""

    out: npt.NDArray[np.number]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    fill: npt.NDArray[np.number]


def _mean_state(
    n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
) -> MeanState | IntegerMeanState:
    """The state of the mean for the dtype of the values - replaced per dtype
    by the overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_mean_state)
def _mean_state_overload(
    n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
) -> Callable[..., MeanState | IntegerMeanState]:
    # the dtype of the values reaches the typing as the numba type of a dtype
    in_type: Any = in_dtype
    if isinstance(in_type.dtype, (nb.types.Integer, nb.types.Boolean)):

        def _impl_integer(
            n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
        ) -> MeanState | IntegerMeanState:
            # (the answer is written whole by the gate - no zeros to write first)
            return IntegerMeanState(
                np.empty(n_groups, out_dtype),
                np.zeros((n_groups, 2), np.int64),
                np.zeros(n_groups, np.int64),
                np.full(1, fill_value, out_dtype),
            )

        return _impl_integer

    def _impl_inexact(
        n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
    ) -> MeanState | IntegerMeanState:
        return MeanState(
            np.zeros(n_groups, out_dtype),
            np.zeros(n_groups, np.int64),
            np.zeros(0, np.int64),
            np.full(1, fill_value, out_dtype),
        )

    return _impl_inexact


def _mean_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> MeanState | IntegerMeanState:
    return _mean_state(n_groups, out_dtype, in_dtype, fill_value)


def _mean_state_bytes(layout: StateLayout) -> int:
    """The bytes the state of the mean holds per group: the answer in the
    output dtype and the count in an int64 - the running sum of inexact
    values is the answer, the one of integers two words beside the count."""
    if layout.in_dtype.kind in "iub":
        return layout.out_dtype.itemsize + 3 * 8
    return layout.out_dtype.itemsize + 8


def _word_of_value(val: float) -> tuple[int, int]:
    """An integer value as the words it adds to a sum: the 2**64 it holds
    beyond an int64, and the int64 of the rest - replaced per dtype by the
    overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_word_of_value)
def _word_of_value_overload(val: float) -> Callable[..., tuple[int, int]]:
    # the type of the value in the typing of the overload - the checker knows
    # no attribute of a numba type
    val_type: Any = val
    if isinstance(val, nb.types.Integer) and not val_type.signed and val_type.bitwidth == 64:

        def _impl_uint64(val: float) -> tuple[int, int]:
            # a uint64 beyond the largest int64 is 2**64 plus the int64 of its
            # very bits
            return 1 if val > _INT64_MAX_BITS else 0, _int64_of_bits_c(np.uint64(val))

        return _impl_uint64

    def _impl_int64(val: float) -> tuple[int, int]:
        # every other integer and the booleans are an int64 as they are
        return 0, int(np.int64(val))

    return _impl_int64


def _add_to_mean(st: MeanState | IntegerMeanState, ri: int, val: float) -> None:
    """Add one value to the running sum of its group - replaced per dtype by
    the overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_add_to_mean)
def _add_to_mean_overload(st: MeanState | IntegerMeanState, ri: int, val: float) -> Callable[..., None]:
    if isinstance(val, (nb.types.Integer, nb.types.Boolean)):

        def _impl_integer(st: MeanState | IntegerMeanState, ri: int, val: float) -> None:
            # the high word is written where it changes alone.  The tallies
            # stay in this body: a helper handed the array counts its
            # references for every value, ten times the work of the loop
            # (measured) - the update of the tick mean spells the same rule
            # (``_tick_mean_update_factory``), keep the two alike
            wrap, value = _word_of_value(val)
            low, carry = _add_with_carry_c(st.tallies[ri, _LOW], value)
            st.tallies[ri, _COUNT] += 1
            st.tallies[ri, _LOW] = low
            if carry + wrap != 0:
                st.high[ri] += carry + wrap

        return _impl_integer

    def _impl_inexact(st: MeanState | IntegerMeanState, ri: int, val: float) -> None:
        st.tallies[ri] += 1
        st.out[ri] += val

    return _impl_inexact


def _mean_update(
    st: MeanState | IntegerMeanState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot
) -> None:
    _add_to_mean(st, ri, val)


def _answer_mean_groups(st: MeanState | IntegerMeanState) -> None:
    """The answer of every group of integers, written into ``out`` from the
    words of its sum - replaced per state by the overload below, which
    leaves the sums of the inexact values to the finish."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_answer_mean_groups)
def _answer_mean_groups_overload(st: MeanState | IntegerMeanState) -> Callable[..., None]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: MeanState | IntegerMeanState) -> None:
            _answer_means_of_tallies_c(st.out, st.tallies, st.high, st.fill[0])

        return _impl_integer

    def _impl_inexact(st: MeanState | IntegerMeanState) -> None:
        pass

    return _impl_inexact


def _mean_gate(st: MeanState | IntegerMeanState, n_values: int) -> None:
    # the gate runs once between the accumulation and the finish: every group
    # of integers is answered here, in one loop, and the finish hands the
    # answers on.  A finish per group is handed the whole state, and where it
    # calls out of line - the exact division does - the references of the
    # arrays of the state are counted for every group: the mean of 100,000
    # small groups took two and a half times as long (measured).  The finish
    # divides the sums of inexact values, as it always did
    _answer_mean_groups(st)


def _mean_of_group(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanAnswer:
    """The answer of a group - replaced per state by the overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_mean_of_group)
def _mean_of_group_overload(
    st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot
) -> Callable[..., _MeanAnswer]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanAnswer:
            # answered by the gate, the fill included - one return: two of
            # them count the references of the state for every group
            answer: _MeanAnswer = st.out[g]
            return answer

        return _impl_integer

    def _impl_inexact(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanAnswer:
        # the mean takes nothing of its own, so the driver reaches this with
        # the zero of an operation without an argument
        if st.tallies[g] > extra:
            mean: float = st.out[g] / st.tallies[g]
            return mean
        return fill_value

    return _impl_inexact


def _mean_finish(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanAnswer:
    answer: _MeanAnswer = _mean_of_group(st, g, fill_value, extra)
    return answer


def _combine_mean_states(acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState) -> None:
    """The fold of the two states - replaced per state by the overload below."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_combine_mean_states)
def _combine_mean_states_overload(
    acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState
) -> Callable[..., None]:
    acc_type: Any = acc
    if acc_type.instance_class is IntegerMeanState:

        def _impl_integer(acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState) -> None:
            _fold_tallies_c(acc.tallies, acc.high, other.tallies, other.high)

        return _impl_integer

    def _impl_inexact(acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState) -> None:
        out: np.ndarray = acc.out
        out += other.out
        tallies: np.ndarray = acc.tallies
        tallies += other.tallies

    return _impl_inexact


def _mean_combine(
    acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState, fill_value: float, extra: ExtraSlot
) -> None:
    """The states of two chunks of the data, folded into one: the counts and
    the sums add up - the sums of integers exactly, in their words."""
    _combine_mean_states(acc, other)


class TickMeanState(NamedTuple):
    """The state of the mean of the ticks of a temporal input: the answer, the
    tallies and the high words of the groups as the mean of integers keeps
    them (``IntegerMeanState``), the poison flag of a group and the fill
    tick."""

    out: npt.NDArray[np.int64]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    poisoned: npt.NDArray[np.bool_]
    fill: npt.NDArray[np.int64]


def _tick_mean_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: int,
    forced_fill: int,
) -> TickMeanState:
    return TickMeanState(
        # (the answer is written whole by the gate - no zeros to write first)
        np.empty(n_groups, np.int64),
        np.zeros((n_groups, 2), np.int64),
        np.zeros(n_groups, np.int64),
        np.zeros(n_groups, np.bool_),
        np.full(1, fill_value, np.int64),
    )


def _tick_mean_state_bytes(layout: StateLayout) -> int:
    """The bytes the state of the mean of the ticks holds per group: the
    answer, the count and the two words of the sum in eight bytes each, and
    the flag of the poisoned groups as a byte."""
    return 4 * 8 + 1


def _tick_mean_update_factory(nans: bool) -> Callable[..., None]:
    """The update of the tick mean, in its plain and its nan form.

    The NaT is the tick -2**63, and the kernel sees ticks alone: the nan
    variant leaves it out, the plain one takes its group over (a value of
    exactly that tick counts as one).  The skip is a branch, measured: on
    NaT-free data it never runs, while a branchless skip of four selects
    costs a fifth of the kernel even on clean data.
    """

    def _tick_mean_update(st: TickMeanState, ri: int, i: int, val: int, fill_value: int, extra: ExtraSlot) -> None:
        # (one body under the condition, and no early return: a return ahead
        # of the arrays of the state counts their references for every
        # value, five times the work of the loop - measured)
        if not (nans and val == INT64_MIN):
            if val == INT64_MIN:
                st.poisoned[ri] = True
            # the tallies of the mean of integers, the rule of ``_add_to_mean``
            # spelled out for the same reason - keep the two alike
            low, carry = _add_with_carry_c(st.tallies[ri, _LOW], val)
            st.tallies[ri, _COUNT] += 1
            st.tallies[ri, _LOW] = low
            if carry != 0:
                st.high[ri] += carry

    return _tick_mean_update


_tick_mean_update = _tick_mean_update_factory(False)
_tick_mean_update_nan = _tick_mean_update_factory(True)


def _tick_mean_gate(st: TickMeanState, n_values: int) -> None:
    """The mean of the ticks of every group, cut towards zero like numpy's
    mean of durations - the exact quotient of the exact sum, a tick between
    the extrema of the group for every span of them - or the NaT of a group
    a NaT poisons, and the fill tick of a group without a value.  Answered in
    one loop, like the mean of numbers (``_mean_gate``)."""
    out: np.ndarray = st.out
    _answer_means_of_tallies_c(out, st.tallies, st.high, st.fill[0])
    poisoned: np.ndarray = st.poisoned
    for g in range(out.size):
        if poisoned[g]:
            out[g] = NAT_TICK


def _tick_mean_combine(acc: TickMeanState, other: TickMeanState, fill_value: int, extra: ExtraSlot) -> None:
    """The states of two chunks of the data, folded into one: the counts and
    the sums add up, a poisoned group stays poisoned."""
    _fold_tallies_c(acc.tallies, acc.high, other.tallies, other.high)
    poisoned: np.ndarray = acc.poisoned
    poisoned |= other.poisoned


tick_mean_k = build_kernel(
    "tick_mean",
    init=_tick_mean_init,
    update=_tick_mean_update,
    update_nan=_tick_mean_update_nan,
    # the gate answers every group, the finish hands the answers on
    gate=_tick_mean_gate,
    combine=_tick_mean_combine,
    rule=rule_int64,
    fill_default=0,
    forced_fill=0,
    doc="Mean of the ticks of every group, cut towards zero - the tick of a NaT poisons its group, and the nan form leaves it out",
    state_bytes=_tick_mean_state_bytes,
)


mean_k = build_kernel(
    "mean",
    init=_mean_init,
    update=_mean_update,
    combine=_mean_combine,
    # the gate answers the groups of integers, the finish the others
    gate=_mean_gate,
    finish=_mean_finish,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_float,
    doc="Arithmetic mean of the values of every group",
    # the mean of the temporal input is the mean of the ticks: the stub hands
    # the ticks to the tick kernel and views the answer back
    tick=TickKernel(tick_mean_k),
    # what the cost model of the parallel path weighs: the answer and the
    # count, and for integers the two words of the sum beside them
    state_bytes=_mean_state_bytes,
)


class MomentState(NamedTuple):
    """The running central moments of the skew/kurt kernel: ``out``, the
    running mean ``m1``, the deviation powers ``m2``/``m3``/``m4``, the counts
    and the gate extrema.  Kept flat - numba cannot type inherited
    NamedTuples."""

    out: npt.NDArray[np.floating]
    m1: npt.NDArray[np.floating]
    m2: npt.NDArray[np.floating]
    m3: npt.NDArray[np.floating]
    m4: npt.NDArray[np.floating]
    counts: npt.NDArray[np.int64]
    low: npt.NDArray[np.number]
    high: npt.NDArray[np.number]


def _moment_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> MomentState:
    return MomentState(
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, np.int64),
        # the global extrema of the exactness gate: zero until seeded - a
        # pass of no row in a group seeds nothing, and spans nothing
        np.zeros(1, in_dtype),
        np.zeros(1, in_dtype),
    )


def _moment_state_bytes(layout: StateLayout) -> int:
    """The bytes the state of the moments holds per group: the running mean
    and the four powers of the deviations in the output dtype, the count of
    the values always in an int64."""
    return 5 * layout.out_dtype.itemsize + 8


def _moment_seed(st: MomentState, a: npt.NDArray[np.number]) -> None:
    # seed the global extrema scratch with the first value
    if len(a) > 0:
        st.low[0] = a[0]
        st.high[0] = a[0]


def _moment_update(st: MomentState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    """Accumulate one value into the running central moments - Welford, so a
    large offset cannot erase the small deviations the higher moments are
    made of."""
    if isinstance(val, complex):
        # the moments of complex deviations would be complex, their ratio
        # meaningless
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    st.counts[ri] += 1
    n = st.counts[ri]
    delta = val - st.m1[ri]
    delta_n = delta / n
    term1 = delta * delta_n * (n - 1)
    st.m4[ri] += (
        term1 * delta_n * delta_n * (n * n - 3 * n + 3) + 6 * delta_n * delta_n * st.m2[ri] - 4 * delta_n * st.m3[ri]
    )
    st.m3[ri] += term1 * delta_n * (n - 2) - 3 * delta_n * st.m2[ri]
    st.m2[ri] += term1
    st.m1[ri] += delta_n
    _track_extrema(val, st.low, st.high)


def _moment_update_nan(st: MomentState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    """The same accumulation, with the nans left out - a copy on purpose: a
    call would make the nan loop ten times slower than the plain one."""
    if val != val:
        return
    if isinstance(val, complex):
        raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
    st.counts[ri] += 1
    n = st.counts[ri]
    delta = val - st.m1[ri]
    delta_n = delta / n
    term1 = delta * delta_n * (n - 1)
    st.m4[ri] += (
        term1 * delta_n * delta_n * (n * n - 3 * n + 3) + 6 * delta_n * delta_n * st.m2[ri] - 4 * delta_n * st.m3[ri]
    )
    st.m3[ri] += term1 * delta_n * (n - 2) - 3 * delta_n * st.m2[ri]
    st.m2[ri] += term1
    st.m1[ri] += delta_n
    _track_extrema(val, st.low, st.high)


def _moment_gate(st: MomentState, n_values: int) -> None:
    _mean_limit_check(st.low[0], st.high[0], n_values)


def _moment_combine(acc: MomentState, other: MomentState, fill_value: float, extra: ExtraSlot) -> None:
    """The states of two chunks of the data, folded into one.

    The Welford moments are about their own chunk's mean, so the merge of
    Chan et al. adds the correction of the distance between the means; groups
    that one chunk saw alone carry a zero count in every correction term.
    The merge is not the accumulation's arithmetic - the parallel result
    differs from the sequential one in the last bits, like float sums do.
    """
    n_a = acc.counts
    n_b = other.counts
    total = n_a + n_b
    # whether the accumulator has seen a value at all - an empty chunk's
    # extrema scratch is never seeded; asked before the counts merge
    acc_empty = acc.counts.sum() == 0
    # the counts as floats - the arithmetic below divides by them
    fa = n_a.astype(np.float64)
    fb = n_b.astype(np.float64)
    # the divisor of the groups that no chunk received a value for - their
    # computed values are thrown away by the counts
    safe = np.where(total > 0, total.astype(np.float64), 1.0)

    delta = other.m1 - acc.m1
    d2 = delta * delta
    m1 = acc.m1 + delta * fb / safe
    m2 = acc.m2 + other.m2 + d2 * fa * fb / safe
    m3 = (
        acc.m3
        + other.m3
        + delta * d2 * fa * fb * (fa - fb) / (safe * safe)
        + 3.0 * delta * (fa * other.m2 - fb * acc.m2) / safe
    )
    m4 = (
        acc.m4
        + other.m4
        + d2 * d2 * fa * fb * (fa * fa - fa * fb + fb * fb) / (safe * safe * safe)
        + 6.0 * d2 * (fa * fa * other.m2 + fb * fb * acc.m2) / (safe * safe)
        + 4.0 * delta * (fa * other.m3 - fb * acc.m3) / safe
    )
    acc.m1[:] = m1
    acc.m2[:] = m2
    acc.m3[:] = m3
    acc.m4[:] = m4
    acc.counts[:] = total

    # the gate extrema of both chunks; an empty chunk's scratch is never
    # seeded, so its extrema are left out - a zero count means the chunk was
    # empty (the extrema are tracked for the nan-free integer input only)
    if other.counts.sum() > 0:
        if acc_empty:
            # the accumulator has no extrema of its own: take the other
            # chunk's as they are
            acc.low[0] = other.low[0]
            acc.high[0] = other.high[0]
        else:
            # min()/max() have no meaning for complex values - compared the
            # way the kernel compares
            if is_less(other.low[0], acc.low[0]):
                acc.low[0] = other.low[0]
            if is_less(acc.high[0], other.high[0]):
                acc.high[0] = other.high[0]


def _skew_finish(st: MomentState, g: int, fill_value: float, extra: ExtraSlot) -> float:
    n = st.counts[g]
    if n == 0:
        return fill_value
    if n < 3:
        # fewer than three values have no skewness
        return np.nan
    if st.m2[g] == 0:
        # no spread, no skewness - pandas answers a zero
        return 0.0
    skew: float = n * np.sqrt(n - 1) / (n - 2) * st.m3[g] / st.m2[g] ** 1.5
    return skew


def _kurt_finish(st: MomentState, g: int, fill_value: float, extra: ExtraSlot) -> float:
    n = st.counts[g]
    if n == 0:
        return fill_value
    if n < 4:
        # fewer than four values have no kurtosis
        return np.nan
    if st.m2[g] == 0:
        return 0.0
    # the kurtosis of the group
    kurt: float = n * (n + 1) * (n - 1) * st.m4[g] / ((n - 2) * (n - 3) * st.m2[g] ** 2) - 3 * (n - 1) ** 2 / (
        (n - 2) * (n - 3)
    )
    return kurt


skew_k = build_kernel(
    "skew",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
    seed=_moment_seed,
    gate=_moment_gate,
    finish=_skew_finish,
    combine=_moment_combine,
    # eight arrays of state against the sum's two, but the fill and the fold
    # of the partial states cost more than that says - measured, the parallel
    # path is 2.35x faster at 3000 groups/a million values and slower at 8000
    # (six threads), which puts the number at five
    state_size=5,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_float,
    # the refusal stands ahead of the kernel: the compiled one would raise
    # from inside its accumulation loop, in the parallel region where an
    # exception cannot leave
    refusal=MOMENTS_NOT_FOR_COMPLEX,
    doc="Skewness of the values of every group",
    state_bytes=_moment_state_bytes,
)


kurt_k = build_kernel(
    "kurt",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
    seed=_moment_seed,
    gate=_moment_gate,
    finish=_kurt_finish,
    combine=_moment_combine,
    # eight arrays of state against the sum's two, but the fill and the fold
    # of the partial states cost more than that says - measured, the parallel
    # path is 2.35x faster at 3000 groups/a million values and slower at 8000
    # (six threads), which puts the number at five
    state_size=5,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_float,
    # the refusal stands ahead of the kernel, like the skewness's
    refusal=MOMENTS_NOT_FOR_COMPLEX,
    doc="Excess kurtosis of the values of every group",
    state_bytes=_moment_state_bytes,
)


class StdState(NamedTuple):
    """The running sums of the dispersion kernels: ``out`` the squared
    deviations in the real output dtype, ``dev`` the deviations in the
    widened aux dtype (complex stays complex), ``first`` the centering anchor,
    ``low``/``high`` the gate extrema.  Kept flat - numba cannot type
    inherited NamedTuples."""

    out: npt.NDArray[np.floating]
    counts: npt.NDArray[np.int64]
    dev: npt.NDArray[np.inexact]
    first: npt.NDArray[np.number]
    low: npt.NDArray[np.number]
    high: npt.NDArray[np.number]


def _accumulate_std(val: float, st: StdState, ri: int) -> None:
    """Accumulate one value into the running var/std sums - replaced per dtype
    by the overload below: integer input is centered on its group's first
    value so a large common offset cannot erase small deviations."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_accumulate_std)
def _accumulate_std_overload(val: float, st: StdState, ri: int) -> Callable[..., None]:
    if isinstance(val, nb.types.Integer):

        def _impl_integer(val: float, st: StdState, ri: int) -> None:
            if st.counts[ri] == 1:
                st.first[ri] = val
            # two's-complement deviation, exact in int64 (the gate verified
            # the span below 2**63); uint64 wraps into the correct signed bit
            # pattern via the np.int64 casts
            dev = np.int64(val) - np.int64(st.first[ri])
            st.dev[ri] += dev
            dev_sq = np.float64(dev)
            st.out[ri] += dev_sq * dev_sq
            _track_extrema(val, st.low, st.high)

        return _impl_integer

    def _impl_inexact(val: float, st: StdState, ri: int) -> None:
        # centered on the first value as well: the plain sums of raw values
        # cancel - the spread of a constant group is lost in the rounding of
        # mean^2 - sum^2/n
        if st.counts[ri] == 1:
            st.first[ri] = val
        dev = val - st.first[ri]
        st.dev[ri] += dev
        # the squared magnitude is real, so out stays real for complex input
        # - matching np.var
        st.out[ri] += dev.real * dev.real + dev.imag * dev.imag

    return _impl_inexact


def _std_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> StdState:
    return StdState(
        np.zeros(n_groups, out_dtype),
        np.zeros(n_groups, np.int64),
        np.zeros(n_groups, aux_dtype),
        np.empty(n_groups, in_dtype),
        # the global extrema of the exactness gate: zero until seeded - a
        # pass of no row in a group seeds nothing, and spans nothing
        np.zeros(1, in_dtype),
        np.zeros(1, in_dtype),
    )


def _std_state_bytes(layout: StateLayout) -> int:
    """The bytes the state of the dispersion holds per group: the sum of the
    squares in the output dtype, the count of the values always in an int64,
    the deviations in the auxiliary dtype and the anchor in the dtype of the
    input."""
    return layout.out_dtype.itemsize + 8 + layout.aux_dtype.itemsize + layout.in_dtype.itemsize


def _std_seed(st: StdState, a: npt.NDArray[np.number]) -> None:
    # seed the global extrema scratch with the first value
    if len(a) > 0:
        st.low[0] = a[0]
        st.high[0] = a[0]


def _std_update(st: StdState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    st.counts[ri] += 1
    if isinstance(val, bool):
        st.dev[ri] += val
        # bool has no .real in numba and keeps the plain val * val product
        st.out[ri] += val * val
    else:
        _accumulate_std(val, st, ri)


def _std_gate(st: StdState, n_values: int) -> None:
    _span_limit_check(st.low[0], st.high[0], n_values)


def _std_combine(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
    """The states of two chunks of the data, folded into one, with the anchor
    correction of the centered input.  The overload has to replace a function
    that is *called* - an overload of this function itself would never run.
    """
    _combine_std_states(acc, other, fill_value, extra)


def _combine_std_states(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
    """The fold of the two states - the integer and the inexact input differ."""
    raise NotImplementedError  # replaced by the overload below


@register_overload(_combine_std_states)
def _combine_std_states_overload(
    acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot
) -> Callable[..., None]:
    # the dtype of the anchor field (the fourth) tells the cases apart - the
    # fields are reached through their types in the typing of the overload,
    # and the argument annotations must match the implementation's (numba
    # checks the two signatures against each other, strict=True)
    # the state's type in the typing of the overload - the checker knows no
    # type of a numba type
    acc_type: Any = acc
    if isinstance(acc_type.types[3].dtype, nb.types.Integer):

        def _impl_integer(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
            # every chunk is centered on its own first value - the deviations
            # and squares are corrected for the anchor difference:
            #   sum(v - a)     = sum(v - b) + (b - a) * n
            #   sum((v - a)^2) = sum((v - b)^2) + 2 (b - a) sum(v - b) + (b - a)^2 n
            counts: np.ndarray = acc.counts
            out: np.ndarray = acc.out
            dev: np.ndarray = acc.dev
            for g in range(counts.size):
                n_other = other.counts[g]
                if n_other == 0:
                    continue
                if counts[g] == 0:
                    # the first chunk has no value of this group: take the
                    # second chunk's anchor
                    acc.first[g] = other.first[g]
                else:
                    delta = np.int64(other.first[g]) - np.int64(acc.first[g])
                    out[g] += 2 * delta * other.dev[g] + delta * delta * n_other
                    dev[g] += delta * n_other
                out[g] += other.out[g]
                dev[g] += other.dev[g]
                counts[g] += n_other
            _std_combine_extrema(acc, other)

        return _impl_integer

    if isinstance(acc_type.types[3].dtype, nb.types.Complex):

        def _impl_complex(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
            # the squared magnitudes are corrected with the conjugate of the
            # anchor difference:
            #   sum(v - a)    = sum(v - b) + (b - a) * n
            #   sum|v - a|^2 = sum|v - b|^2 + 2 Re(sum(v - b) conj(b - a)) + |b - a|^2 n
            counts: np.ndarray = acc.counts
            out: np.ndarray = acc.out
            dev: np.ndarray = acc.dev
            for g in range(counts.size):
                n_other = other.counts[g]
                if n_other == 0:
                    continue
                if counts[g] == 0:
                    acc.first[g] = other.first[g]
                else:
                    delta = other.first[g] - acc.first[g]
                    out[g] += 2 * (other.dev[g] * np.conj(delta)).real + (delta.real**2 + delta.imag**2) * n_other
                    dev[g] += delta * n_other
                out[g] += other.out[g]
                dev[g] += other.dev[g]
                counts[g] += n_other
            _std_combine_extrema(acc, other)

        return _impl_complex

    def _impl_inexact(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
        # every chunk is centered on its own first value - the deviations
        # and squares are corrected for the anchor difference:
        #   sum(v - a)     = sum(v - b) + (b - a) * n
        #   sum((v - a)^2) = sum((v - b)^2) + 2 (b - a) sum(v - b) + (b - a)^2 n
        counts: np.ndarray = acc.counts
        out: np.ndarray = acc.out
        dev: np.ndarray = acc.dev
        for g in range(counts.size):
            n_other = other.counts[g]
            if n_other == 0:
                continue
            if counts[g] == 0:
                acc.first[g] = other.first[g]
            else:
                delta = other.first[g] - acc.first[g]
                out[g] += 2 * delta * other.dev[g] + delta * delta * n_other
                dev[g] += delta * n_other
            out[g] += other.out[g]
            dev[g] += other.dev[g]
            counts[g] += n_other
        _std_combine_extrema(acc, other)

    return _impl_inexact


@njit_stable
def _std_combine_extrema(acc: StdState, other: StdState) -> None:
    """The extrema of two chunks folded into one - they feed the exactness
    gate."""
    low: np.ndarray = acc.low
    if is_less(other.low[0], low[0]):
        low[0] = other.low[0]
    high: np.ndarray = acc.high
    if is_less(high[0], other.high[0]):
        high[0] = other.high[0]


def _std_finish(st: StdState, g: int, fill_value: float, ddof: int) -> float:
    if st.counts[g] > ddof:
        m = st.dev[g]
        mean2 = m.real * m.real + m.imag * m.imag
        # the standard deviation of the group
        deviation: float = np.sqrt(_variance_of(st, g, mean2, ddof))
        return deviation
    return fill_value


std_k = build_kernel(
    "std",
    init=_std_init,
    update=_std_update,
    seed=_std_seed,
    gate=_std_gate,
    finish=_std_finish,
    combine=_std_combine,
    # the state of the dispersion holds six arrays against the two of the sum
    state_size=3,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_real_float,
    aux_widen=True,
    doc="Standard deviation of the values of every group",
    state_bytes=_std_state_bytes,
)


@njit_stable
def _variance_of(st: StdState, g: int, mean2: float, ddof: int) -> float:
    """the variance of a group from the sums the kernel accumulated.

    The one-pass formula cancels: a constant group leaves a tiny number that
    is negative half the time, so it is clamped at zero; a nan-poisoned group
    keeps its nan (``nan < 0`` is false).
    """
    variance = float((st.out[g] - mean2 / st.counts[g]) / (st.counts[g] - ddof))
    if variance < 0:
        return 0.0
    return variance


def _var_finish(st: StdState, g: int, fill_value: float, ddof: int) -> float:
    if st.counts[g] > ddof:
        m = st.dev[g]
        mean2 = m.real * m.real + m.imag * m.imag
        # the variance of the group
        variance: float = _variance_of(st, g, mean2, ddof)
        return variance
    return fill_value


var_k = build_kernel(
    "var",
    init=_std_init,
    update=_std_update,
    seed=_std_seed,
    gate=_std_gate,
    finish=_var_finish,
    combine=_std_combine,
    # the state of the dispersion holds six arrays against the two of the sum
    state_size=3,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_real_float,
    aux_widen=True,
    doc="Variance of the values of every group",
    state_bytes=_std_state_bytes,
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "mean": mean_k,
    "std": std_k,
    "var": var_k,
    "skew": skew_k,
    "kurt": kurt_k,
}
