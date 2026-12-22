"""mean, std, var, skew and kurt, and the mean of ticks.

The mean of integers is exact: every group sum is kept in two int64 words and
divided once.  Var, std, skew and kurt of integers check, between the passes,
that the exact centering fits int64 (``OverflowError``, the same inputs in
every implementation).
"""

import math
from collections.abc import Callable
from typing import Any, NamedTuple, TypeAlias

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.rules import rule_float, rule_int64, rule_moments, rule_real_float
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


# A function with an @register_overload implementation has no body of its own: numba
# compiles the implementation for the argument types.  numba compares the signature of an
# @overload with that of the implementation it returns, annotations included:
# the shim, its overload and every implementation are spelled alike.
def _track_extrema(val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]) -> None:
    """Track the global min/max of integer input for the limit checks; a no-op for inexact input."""
    raise NotImplementedError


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


# compiled copies of ``validation``'s message builders - numba cannot call a
# python function, but it can compile one
_mean_overflow_message: Callable[[int, int], str] = njit_stable(mean_overflow_message, name="mean_overflow_message")
_span_message: Callable[[str, int], str] = njit_stable(
    variance_span_overflow_message, name="variance_span_overflow_message"
)


@njit_stable
def _span_overflow_message(low: int, high: int) -> str:
    """The message of ``check_integer_variance_span_overflow``, compiled: ``variance_span_overflow_message``
    with int64-min spelled out."""
    # numba's str() negates int64-min internally, wraps, and then fails to
    # size the string buffer - spell that one value out
    low_text = "-9223372036854775808" if low == INT64_MIN else str(low)
    return _span_message(low_text, high)


def _mean_limit_check(low: float, high: float, count: int) -> None:
    """Refuse integer means float64 cannot compute exactly."""
    raise NotImplementedError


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
    """Refuse integer variances whose exact centering overflows int64."""
    raise NotImplementedError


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
# The sum of a group is ``high * 2**64 + low`` (two int64): ``low`` is the sum
# wrapped into int64, ``high`` counts the wraps (+1 up, -1 down).  The low word
# adds as uint64 bits, where a wrap is defined.  Exact for groups of fewer than
# 2**63 values.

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

# columns of the tallies: count and low word side by side, the high word apart
# (a fifth faster than all three side by side at 100,000 groups, measured)
_COUNT, _LOW = 0, 1
_TALLY_COLUMNS = 2
# the bytes of an int64 of the state: a count or a word of a sum
_INT64_BYTES = 8


@njit_stable(name="bits_of_int64")
def _bits_of_int64(value: int) -> np.uint64:
    """The two's-complement bits of an int64 as a uint64 (``value + 2**64`` if
    negative), in two halves rather than a cast of a negative number."""
    if value >= 0:
        return np.uint64(value)
    return _ALL_BITS - np.uint64(-(value + 1))


@njit_stable(name="int64_of_bits")
def _int64_of_bits(bits: np.uint64) -> int:
    """The int64 whose two's-complement bits a uint64 holds; the inverse of ``_bits_of_int64``."""
    if bits <= _INT64_MAX_BITS:
        return int(np.int64(bits))
    return -int(np.int64(_ALL_BITS - bits)) - 1


@njit_stable(name="add_with_carry")
def _add_with_carry(low: int, value: int) -> tuple[int, int]:
    """The int64-wrapped sum of two int64 and its carry into the high word: 1
    past the largest int64, -1 past the smallest, else 0."""
    low_bits = _bits_of_int64(low)
    value_bits = _bits_of_int64(value)
    room = _ALL_BITS - low_bits
    total = value_bits - room - _ONE if value_bits > room else low_bits + value_bits
    if ((low_bits ^ total) & (value_bits ^ total)) >> _SIGN_SHIFT:
        return _int64_of_bits(total), 1 if value >= 0 else -1
    return _int64_of_bits(total), 0


@njit_stable(name="fold_tallies")
def _fold_tallies(
    tallies: npt.NDArray[np.int64],
    high: npt.NDArray[np.int64],
    other_tallies: npt.NDArray[np.int64],
    other_high: npt.NDArray[np.int64],
) -> None:
    """Add the tallies and high words of another chunk; exact, so the chunk order changes no bit."""
    for g in range(tallies.shape[0]):
        low, carry = _add_with_carry(tallies[g, _LOW], other_tallies[g, _LOW])
        tallies[g, _COUNT] += other_tallies[g, _COUNT]
        tallies[g, _LOW] = low
        high[g] += other_high[g] + carry


@njit_stable(name="magnitude_of_words")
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


@njit_stable(name="divide_words")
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


@njit_stable(name="round_quotient")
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


@njit_stable(name="exact_mean_of_words")
def _exact_mean_of_words(high: int, low: int, count: int) -> float:
    """The exact mean of the words rounded once to float64; assumes ``0 < count < 2**63``."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words(high, low)
    divisor = np.uint64(count)
    quotient, remainder = _divide_words(magnitude_high, magnitude_low, divisor)
    mean = _round_quotient(quotient, remainder, divisor)
    return -mean if negative else mean


@njit_stable(name="mean_of_words")
def _mean_of_words(high: int, low: int, count: int) -> float:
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


@njit_stable(name="cut_mean_of_words")
def _cut_mean_of_words(high: int, low: int, count: int) -> tuple[bool, np.uint64]:
    """Sign and floor of the magnitude of the exact mean (the tick of the mean
    of dates); assumes ``0 < count < 2**63``."""
    negative, magnitude_high, magnitude_low = _magnitude_of_words(high, low)
    quotient, _remainder = _divide_words(magnitude_high, magnitude_low, np.uint64(count))
    return negative, quotient


@njit_stable(name="int64_of_magnitude")
def _int64_of_magnitude(negative: bool, magnitude: np.uint64) -> int:
    """The int64 of a sign and a magnitude; a negative sign with magnitude zero is zero."""
    if negative and magnitude != _ZERO:
        return _int64_of_bits(_ALL_BITS - magnitude + _ONE)
    return _int64_of_bits(magnitude)


_MeanValue = float  # int64 for the ticks of a temporal answer (the type of ``fill``)


def _mean_in_kind_of_fill(fill: float, high: int, low: int, count: int) -> _MeanValue:
    """The mean of a group from the words of its sum, of the kind of ``fill``."""
    raise NotImplementedError


@register_overload(_mean_in_kind_of_fill)
def _mean_in_kind_of_fill_overload(fill: float, high: int, low: int, count: int) -> Callable[..., _MeanValue]:
    if isinstance(fill, nb.types.Integer):

        def _impl_tick(fill: float, high: int, low: int, count: int) -> _MeanValue:
            if high == 0:
                # a sum inside int64, the common case: its floor quotient, cut
                return cut_towards_zero_c(low // count, low % count != 0)
            negative, magnitude = _cut_mean_of_words(high, low, count)
            return _int64_of_magnitude(negative, magnitude)

        return _impl_tick

    def _impl_float(fill: float, high: int, low: int, count: int) -> _MeanValue:
        return _mean_of_words(high, low, count)

    return _impl_float


@njit_stable(name="write_means_of_tallies")
def _write_means_of_tallies(
    out: npt.NDArray[np.number], tallies: npt.NDArray[np.int64], high: npt.NDArray[np.int64], fill: float
) -> None:
    """Write the mean of every group from its words into ``out`` (a float, or
    the tick cut towards zero), the fill for a group without a value."""
    for g in range(tallies.shape[0]):
        count = tallies[g, _COUNT]
        if count > 0:
            out[g] = _mean_in_kind_of_fill(fill, high[g], tallies[g, _LOW], count)
        else:
            out[g] = fill


class MeanState(NamedTuple):
    """``out`` holds the running sums until the finish divides them by ``tallies``;
    ``high`` is empty (no wide sums for inexact input); ``fill`` holds the call's fill.  Its fields are
    those of ``IntegerMeanState`` and ``RealInComplexMeanState``, so the blocks are typed once for all three."""

    out: npt.NDArray[np.inexact]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    fill: npt.NDArray[np.number]


class IntegerMeanState(NamedTuple):
    """The mean of integers and booleans: the answer, the tallies (count and
    low word), the high words and the fill."""

    out: npt.NDArray[np.number]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    fill: npt.NDArray[np.number]


class RealInComplexMeanState(NamedTuple):
    """The mean of real values in a complex dtype: the fields of ``MeanState``; the running sums of real values
    have the imaginary part 0, and the finish divides their real parts, so that the imaginary part of a nan or
    an infinity stays 0."""

    out: npt.NDArray[np.complexfloating]
    tallies: npt.NDArray[np.int64]
    high: npt.NDArray[np.int64]
    fill: npt.NDArray[np.number]


AnyMeanState: TypeAlias = MeanState | IntegerMeanState | RealInComplexMeanState


def _mean_state(n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float) -> AnyMeanState:
    """The state of the mean for the dtype of the values."""
    raise NotImplementedError


@register_overload(_mean_state)
def _mean_state_overload(
    n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
) -> Callable[..., AnyMeanState]:
    # the dtype of the values reaches the typing as the numba type of a dtype
    in_type: Any = in_dtype
    if isinstance(in_type.dtype, (nb.types.Integer, nb.types.Boolean)):

        def _impl_integer(n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float) -> AnyMeanState:
            # (the answer is written whole by the gate - no zeros to write first)
            return IntegerMeanState(
                np.empty(n_groups, out_dtype),
                np.zeros((n_groups, _TALLY_COLUMNS), np.int64),
                np.zeros(n_groups, np.int64),
                np.full(1, fill_value, out_dtype),
            )

        return _impl_integer

    out_type: Any = out_dtype
    if isinstance(in_type.dtype, nb.types.Float) and isinstance(out_type.dtype, nb.types.Complex):

        def _impl_real_in_complex(
            n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
        ) -> AnyMeanState:
            return RealInComplexMeanState(
                np.zeros(n_groups, out_dtype),
                np.zeros(n_groups, np.int64),
                np.zeros(0, np.int64),
                np.full(1, fill_value, out_dtype),
            )

        return _impl_real_in_complex

    def _impl_inexact(n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float) -> AnyMeanState:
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
) -> AnyMeanState:
    return _mean_state(n_groups, out_dtype, in_dtype, fill_value)


def _mean_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the answer and the count, and the two
    words of the sum of integers."""
    if layout.in_dtype.kind in "iub":
        return layout.out_dtype.itemsize + 3 * _INT64_BYTES
    return layout.out_dtype.itemsize + _INT64_BYTES


def _word_of_value(val: float) -> tuple[int, int]:
    """An integer as the words it adds to a sum: the 2**64 it holds beyond
    int64, and the int64 of the rest."""
    raise NotImplementedError


@register_overload(_word_of_value)
def _word_of_value_overload(val: float) -> Callable[..., tuple[int, int]]:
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


def _add_to_mean(st: AnyMeanState, ri: int, val: float) -> None:
    """Add one value to the running sum of its group."""
    raise NotImplementedError


@register_overload(_add_to_mean)
def _add_to_mean_overload(st: AnyMeanState, ri: int, val: float) -> Callable[..., None]:
    if isinstance(val, (nb.types.Integer, nb.types.Boolean)):

        def _impl_integer(st: AnyMeanState, ri: int, val: float) -> None:
            # tallies inline: a helper handed the array counts its references
            # per value (ten times the loop, measured); mirrors _tick_mean_update
            wrap, value = _word_of_value(val)
            low, carry = _add_with_carry(st.tallies[ri, _LOW], value)
            st.tallies[ri, _COUNT] += 1
            st.tallies[ri, _LOW] = low
            if carry + wrap != 0:
                st.high[ri] += carry + wrap

        return _impl_integer

    def _impl_inexact(st: AnyMeanState, ri: int, val: float) -> None:
        st.tallies[ri] += 1
        st.out[ri] += val

    return _impl_inexact


def _mean_update(st: AnyMeanState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    _add_to_mean(st, ri, val)


def _write_integer_means(st: AnyMeanState) -> None:
    """Write the answer of every group of integers into ``out``; inexact sums
    are left to the finish."""
    raise NotImplementedError


@register_overload(_write_integer_means)
def _write_integer_means_overload(st: AnyMeanState) -> Callable[..., None]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: AnyMeanState) -> None:
            _write_means_of_tallies(st.out, st.tallies, st.high, st.fill[0])

        return _impl_integer

    def _impl_inexact(st: AnyMeanState) -> None:
        pass

    return _impl_inexact


def _mean_gate(st: AnyMeanState, n_values: int) -> None:
    # answers every group of integers in one loop: a finish call per group
    # counted the references of the state every time (100,000 small groups
    # took 2.5x as long, measured)
    _write_integer_means(st)


def _mean_of_group(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
    """The answer of a group."""
    raise NotImplementedError


@register_overload(_mean_of_group)
def _mean_of_group_overload(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> Callable[..., _MeanValue]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
            # answered by the gate; one return (two count the references of
            # the state per group)
            mean: _MeanValue = st.out[g]
            return mean

        return _impl_integer

    if state_type.instance_class is RealInComplexMeanState:

        def _impl_real_in_complex(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
            # a real quotient: a complex one makes the imaginary part of a nan or an infinity a nan
            if st.tallies[g] > extra:
                mean: float = st.out[g].real / st.tallies[g]
                return mean
            return fill_value

        return _impl_real_in_complex

    def _impl_inexact(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
        # ``extra`` is 0: the mean takes no argument of its own
        if st.tallies[g] > extra:
            mean: float = st.out[g] / st.tallies[g]
            return mean
        return fill_value

    return _impl_inexact


def _mean_finish(st: AnyMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
    mean: _MeanValue = _mean_of_group(st, g, fill_value, extra)
    return mean


def _combine_mean_states(acc: AnyMeanState, other: AnyMeanState) -> None:
    """Fold two chunk states."""
    raise NotImplementedError


@register_overload(_combine_mean_states)
def _combine_mean_states_overload(acc: AnyMeanState, other: AnyMeanState) -> Callable[..., None]:
    acc_type: Any = acc
    if acc_type.instance_class is IntegerMeanState:

        def _impl_integer(acc: AnyMeanState, other: AnyMeanState) -> None:
            _fold_tallies(acc.tallies, acc.high, other.tallies, other.high)

        return _impl_integer

    def _impl_inexact(acc: AnyMeanState, other: AnyMeanState) -> None:
        out: np.ndarray = acc.out
        out += other.out
        tallies: np.ndarray = acc.tallies
        tallies += other.tallies

    return _impl_inexact


def _mean_combine(acc: AnyMeanState, other: AnyMeanState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states: counts and sums add up, those of integers exactly."""
    _combine_mean_states(acc, other)


class TickMeanState(NamedTuple):
    """The mean of ticks: the fields of ``IntegerMeanState`` and the groups a NaT poisons."""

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
        np.zeros((n_groups, _TALLY_COLUMNS), np.int64),
        np.zeros(n_groups, np.int64),
        np.zeros(n_groups, np.bool_),
        np.full(1, fill_value, np.int64),
    )


def _tick_mean_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: answer, count and two words, and the poison flag."""
    return 4 * _INT64_BYTES + 1


def _tick_mean_update_factory(nans: bool) -> Callable[..., None]:
    """The update of the tick mean: the NaT tick (-2**63) is left out by the
    nan form and poisons its group in the plain one.

    The skip is a branch: a branchless one cost a fifth of the kernel even on
    NaT-free data (measured).
    """

    def _tick_mean_update(st: TickMeanState, ri: int, i: int, val: int, fill_value: int, extra: ExtraSlot) -> None:
        # one body, no early return: a return ahead of the state arrays
        # counts their references per value (5x, measured)
        if not (nans and val == INT64_MIN):
            if val == INT64_MIN:
                st.poisoned[ri] = True
            # mirrors _add_to_mean
            low, carry = _add_with_carry(st.tallies[ri, _LOW], val)
            st.tallies[ri, _COUNT] += 1
            st.tallies[ri, _LOW] = low
            if carry != 0:
                st.high[ri] += carry

    # the variants differ in their closure alone: a name each (see ``njit_stable``)
    _tick_mean_update.__name__ = _tick_mean_update.__qualname__ = f"{'nan' if nans else ''}tick_mean_update"
    return _tick_mean_update


_tick_mean_update = _tick_mean_update_factory(False)
_tick_mean_update_nan = _tick_mean_update_factory(True)


def _tick_mean_gate(st: TickMeanState, n_values: int) -> None:
    """Write the mean tick of every group, cut towards zero; the NaT for a
    poisoned group, the fill for an empty one."""
    out: np.ndarray = st.out
    _write_means_of_tallies(out, st.tallies, st.high, st.fill[0])
    poisoned: np.ndarray = st.poisoned
    for g in range(out.size):
        if poisoned[g]:
            out[g] = NAT_TICK


def _tick_mean_combine(acc: TickMeanState, other: TickMeanState, fill_value: int, extra: ExtraSlot) -> None:
    """Fold two chunk states: counts and sums add up, a poisoned group stays poisoned."""
    _fold_tallies(acc.tallies, acc.high, other.tallies, other.high)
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
    state_bytes=_mean_state_bytes,
)


class MomentState(NamedTuple):
    """The running central moments of skew/kurt: ``m1`` the mean,
    ``m2``/``m3``/``m4`` the deviation powers, in the aux dtype, the counts
    and the gate extrema.  Kept flat: numba cannot type inherited NamedTuples."""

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
        np.zeros(n_groups, aux_dtype),
        np.zeros(n_groups, aux_dtype),
        np.zeros(n_groups, aux_dtype),
        np.zeros(n_groups, aux_dtype),
        np.zeros(n_groups, np.int64),
        # extrema for the gate; unseeded (zero) if no row came
        np.zeros(1, in_dtype),
        np.zeros(1, in_dtype),
    )


def _moment_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the output, the four moments and the count."""
    return layout.out_dtype.itemsize + 4 * layout.aux_dtype.itemsize + _INT64_BYTES


def _seed_extrema(st: "MomentState | StdState", a: npt.NDArray[np.number]) -> None:
    # seed the global extrema scratch with the first value
    if len(a) > 0:
        st.low[0] = a[0]
        st.high[0] = a[0]


def _moment_update_factory(nans: bool) -> Callable[..., None]:
    """The update of the moments, plain or with the nans left out; one body,
    no call (a call made the nan loop ten times slower)."""

    def _moment_update(st: MomentState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
        """Accumulate one value into the running central moments (Welford: a
        large offset cannot erase the small deviations)."""
        if nans and val != val:
            return
        if isinstance(val, complex):
            # unreachable through aggregate (the refusal comes first): a guard
            # for jitted callers
            raise TypeError(MOMENTS_NOT_FOR_COMPLEX)
        st.counts[ri] += 1
        n = st.counts[ri]
        delta = val - st.m1[ri]
        delta_n = delta / n
        term1 = delta * delta_n * (n - 1)
        st.m4[ri] += (
            term1 * delta_n * delta_n * (n * n - 3 * n + 3)
            + 6 * delta_n * delta_n * st.m2[ri]
            - 4 * delta_n * st.m3[ri]
        )
        st.m3[ri] += term1 * delta_n * (n - 2) - 3 * delta_n * st.m2[ri]
        st.m2[ri] += term1
        st.m1[ri] += delta_n
        _track_extrema(val, st.low, st.high)

    # the variants differ in their closure alone: a name each (see ``njit_stable``)
    _moment_update.__name__ = _moment_update.__qualname__ = f"{'nan' if nans else ''}moment_update"
    return _moment_update


_moment_update = _moment_update_factory(False)
_moment_update_nan = _moment_update_factory(True)


def _moment_gate(st: MomentState, n_values: int) -> None:
    _mean_limit_check(st.low[0], st.high[0], n_values)


def _moment_combine(acc: MomentState, other: MomentState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states (Chan et al.: each chunk's Welford moments are
    about its own mean).  Not the sequential arithmetic: the result differs in
    the last bits, like float sums."""
    n_a = acc.counts
    n_b = other.counts
    total = n_a + n_b
    acc_empty = acc.counts.sum() == 0
    fa = n_a.astype(np.float64)
    fb = n_b.astype(np.float64)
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

    # an empty chunk's extrema are never seeded
    if other.counts.sum() > 0:
        if acc_empty:
            acc.low[0] = other.low[0]
            acc.high[0] = other.high[0]
        else:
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
    seed=_seed_extrema,
    gate=_moment_gate,
    finish=_skew_finish,
    combine=_moment_combine,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_moments,
    aux_widen=True,
    # refused ahead of the kernel: an exception cannot leave the parallel region
    refusal=MOMENTS_NOT_FOR_COMPLEX,
    doc="Skewness of the values of every group",
    state_bytes=_moment_state_bytes,
)


kurt_k = build_kernel(
    "kurt",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
    seed=_seed_extrema,
    gate=_moment_gate,
    finish=_kurt_finish,
    combine=_moment_combine,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_moments,
    aux_widen=True,
    # the refusal stands ahead of the kernel, like the skewness's
    refusal=MOMENTS_NOT_FOR_COMPLEX,
    doc="Excess kurtosis of the values of every group",
    state_bytes=_moment_state_bytes,
)


class StdState(NamedTuple):
    """The running sums of var/std: ``out`` the squared deviations (real),
    ``dev`` the deviations (aux dtype), ``first`` the anchor of the centering,
    ``low``/``high`` the gate extrema."""

    out: npt.NDArray[np.floating]
    counts: npt.NDArray[np.int64]
    dev: npt.NDArray[np.inexact]
    first: npt.NDArray[np.number]
    low: npt.NDArray[np.number]
    high: npt.NDArray[np.number]


def _accumulate_std(val: float, st: StdState, ri: int) -> None:
    """Accumulate one value into the running var/std sums, centered on the
    group's first value (a large offset cannot erase small deviations)."""
    raise NotImplementedError


@register_overload(_accumulate_std)
def _accumulate_std_overload(val: float, st: StdState, ri: int) -> Callable[..., None]:
    if isinstance(val, nb.types.Integer):

        def _impl_integer(val: float, st: StdState, ri: int) -> None:
            if st.counts[ri] == 1:
                st.first[ri] = val
            # exact in int64 (the gate holds the span below 2**63); a uint64
            # wraps into the right signed value
            dev = np.int64(val) - np.int64(st.first[ri])
            st.dev[ri] += dev
            dev_sq = np.float64(dev)
            st.out[ri] += dev_sq * dev_sq
            _track_extrema(val, st.low, st.high)

        return _impl_integer

    def _impl_inexact(val: float, st: StdState, ri: int) -> None:
        # centered too: the plain sums cancel (mean^2 - sum^2/n)
        if st.counts[ri] == 1:
            st.first[ri] = val
        dev = val - st.first[ri]
        st.dev[ri] += dev
        # the squared magnitude: real for complex input, as np.var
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
        # extrema for the gate; unseeded (zero) if no row came
        np.zeros(1, in_dtype),
        np.zeros(1, in_dtype),
    )


def _std_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the squares, the count, the deviations and the anchor."""
    return layout.out_dtype.itemsize + _INT64_BYTES + layout.aux_dtype.itemsize + layout.in_dtype.itemsize


def _std_update(st: StdState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    st.counts[ri] += 1
    if isinstance(val, bool):
        st.dev[ri] += val
        # bool has no .real in numba
        st.out[ri] += val * val
    else:
        _accumulate_std(val, st, ri)


def _std_gate(st: StdState, n_values: int) -> None:
    _span_limit_check(st.low[0], st.high[0], n_values)


def _std_combine(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states, correcting for their anchors.  It calls the
    overloaded ``_combine_std_states``: the builder compiles this hook itself,
    so an overload of it would never run."""
    _combine_std_states(acc, other, fill_value, extra)


def _anchor_difference(later: float, earlier: float) -> float:
    """The distance between the anchors of two chunks, ``later - earlier``."""
    raise NotImplementedError


@register_overload(_anchor_difference)
def _anchor_difference_overload(later: float, earlier: float) -> Callable[..., float]:
    if isinstance(later, nb.types.Boolean):

        def _impl_boolean(later: float, earlier: float) -> float:
            # booleans are not centered (``_std_update``): their anchors are
            # never written, and no distance lies between them
            return 0.0

        return _impl_boolean

    if isinstance(later, nb.types.Integer):

        def _impl_integer(later: float, earlier: float) -> float:
            # the int64 difference is exact (the gate holds the span inside
            # int64, a uint64 wraps into the right signed value); its square
            # and its product with the count are not, so it goes on as a float
            return np.float64(np.int64(later) - np.int64(earlier))

        return _impl_integer

    def _impl_inexact(later: float, earlier: float) -> float:
        return later - earlier

    return _impl_inexact


def _anchor_correction(delta: float, other_dev: float, n_other: int) -> float:
    """The correction of the sum of the squared deviations of a chunk moved
    to an anchor ``delta`` away."""
    raise NotImplementedError


@register_overload(_anchor_correction)
def _anchor_correction_overload(delta: float, other_dev: float, n_other: int) -> Callable[..., float]:
    if isinstance(delta, nb.types.Complex):

        def _impl_complex(delta: float, other_dev: float, n_other: int) -> float:
            # sum|v - a|^2 = sum|v - b|^2 + 2 Re(sum(v - b) conj(b - a)) + |b - a|^2 n
            correction: float = 2 * (other_dev * np.conj(delta)).real + (delta.real**2 + delta.imag**2) * n_other
            return correction

        return _impl_complex

    def _impl_real(delta: float, other_dev: float, n_other: int) -> float:
        # sum((v - a)^2) = sum((v - b)^2) + 2 (b - a) sum(v - b) + (b - a)^2 n
        return 2 * delta * other_dev + delta * delta * n_other

    return _impl_real


def _combine_std_states(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states."""
    raise NotImplementedError


@register_overload(_combine_std_states)
def _combine_std_states_overload(
    acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot
) -> Callable[..., None]:
    def _impl(acc: StdState, other: StdState, fill_value: float, extra: ExtraSlot) -> None:
        # every chunk is centered on its own first value - the deviations
        # and squares are corrected for the anchor difference:
        #   sum(v - a) = sum(v - b) + (b - a) * n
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
                delta = _anchor_difference(other.first[g], acc.first[g])
                out[g] += _anchor_correction(delta, other.dev[g], n_other)
                dev[g] += delta * n_other
            out[g] += other.out[g]
            dev[g] += other.dev[g]
            counts[g] += n_other
        _std_combine_extrema(acc, other)

    return _impl


@njit_stable
def _std_combine_extrema(acc: StdState, other: StdState) -> None:
    """Fold the gate extrema of two chunks."""
    low: np.ndarray = acc.low
    if is_less(other.low[0], low[0]):
        low[0] = other.low[0]
    high: np.ndarray = acc.high
    if is_less(high[0], other.high[0]):
        high[0] = other.high[0]


@njit_stable
def _compute_variance(st: StdState, g: int, ddof: int) -> float:
    """The variance of a group from its sums, clamped at 0 (the one-pass
    formula cancels); a nan stays a nan.  The squares are summed into the
    real part of a complex dtype asked for."""
    m = st.dev[g]
    mean2 = m.real * m.real + m.imag * m.imag
    variance = float((st.out[g].real - mean2 / st.counts[g]) / (st.counts[g] - ddof))
    if variance < 0:
        return 0.0
    return variance


def _std_finish(st: StdState, g: int, fill_value: float, ddof: int) -> float:
    if st.counts[g] > ddof:
        deviation: float = np.sqrt(_compute_variance(st, g, ddof))
        return deviation
    return fill_value


std_k = build_kernel(
    "std",
    init=_std_init,
    update=_std_update,
    seed=_seed_extrema,
    gate=_std_gate,
    finish=_std_finish,
    combine=_std_combine,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_real_float,
    aux_widen=True,
    doc="Standard deviation of the values of every group",
    state_bytes=_std_state_bytes,
)


def _var_finish(st: StdState, g: int, fill_value: float, ddof: int) -> float:
    if st.counts[g] > ddof:
        variance: float = _compute_variance(st, g, ddof)
        return variance
    return fill_value


var_k = build_kernel(
    "var",
    init=_std_init,
    update=_std_update,
    seed=_seed_extrema,
    gate=_std_gate,
    finish=_var_finish,
    combine=_std_combine,
    forced_fill=0,
    fill_default=np.nan,
    rule=rule_real_float,
    aux_widen=True,
    doc="Variance of the values of every group",
    state_bytes=_std_state_bytes,
)


KERNELS = {
    "mean": mean_k,
    "std": std_k,
    "var": var_k,
    "skew": skew_k,
    "kurt": kurt_k,
}
