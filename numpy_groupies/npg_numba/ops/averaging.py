"""mean, std and var, and the mean of ticks.

The mean of integers is exact: every group sum is kept in two int64 words
(``npg_numba.words``) and divided once.  Var and std of integers check,
between the passes, that the exact centering fits int64 (``OverflowError``,
the same inputs in every implementation).  The extrema the checks read are
tracked here for the moments of ``ops.moments`` as well.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.arithmetic import divide
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.rules import rule_float, rule_int64, rule_real_float
from numpy_groupies.npg_numba.kernel.temporal import TickKernel, cut_towards_zero_c
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.npg_numba.words import (
    add_with_carry,
    compose_int64,
    cut_mean_of_words,
    round_mean_of_words,
    split_into_words,
)
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.validation import (
    INT64_DEVIATION_LIMIT,
    INT64_MIN,
    variance_span_overflow_message,
)

if TYPE_CHECKING:
    from numpy_groupies.npg_numba.ops.moments import MomentState


# A function with an @register_overload implementation has no body of its own: numba
# compiles the implementation for the argument types.  numba compares the signature of an
# @overload with that of the implementation it returns, annotations included:
# the shim, its overload and every implementation are spelled alike.
def track_extrema(val: float, low: npt.NDArray[np.number], high: npt.NDArray[np.number]) -> None:
    """Track the global min/max of integer input for the limit checks; a no-op for inexact input."""
    raise NotImplementedError


@register_overload(track_extrema)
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


# a compiled copy of ``validation``'s message builder - numba cannot call a
# python function, but it can compile one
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


# columns of the tallies: count and low word side by side, the high word apart
# (a fifth faster than all three side by side at 100,000 groups, measured)
_COUNT, _LOW = 0, 1
_TALLY_COLUMNS = 2
# the bytes of an int64 of the state: a count or a word of a sum
_INT64_BYTES = 8


@njit_stable(name="fold_tallies")
def _fold_tallies(
    tallies: npt.NDArray[np.int64],
    high: npt.NDArray[np.int64],
    other_tallies: npt.NDArray[np.int64],
    other_high: npt.NDArray[np.int64],
) -> None:
    """Add the tallies and high words of another chunk; exact, so the chunk order changes no bit."""
    for g in range(tallies.shape[0]):
        low, carry = add_with_carry(tallies[g, _LOW], other_tallies[g, _LOW])
        tallies[g, _COUNT] += other_tallies[g, _COUNT]
        tallies[g, _LOW] = low
        high[g] += other_high[g] + carry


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
            negative, magnitude = cut_mean_of_words(high, low, count)
            return compose_int64(negative, magnitude)

        return _impl_tick

    def _impl_float(fill: float, high: int, low: int, count: int) -> _MeanValue:
        return round_mean_of_words(high, low, count)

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
    those of ``IntegerMeanState``, so the blocks are typed once for both."""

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


def _mean_state(
    n_groups: int, out_dtype: np.dtype, in_dtype: np.dtype, fill_value: float
) -> MeanState | IntegerMeanState:
    """The state of the mean for the dtype of the values."""
    raise NotImplementedError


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
                np.zeros((n_groups, _TALLY_COLUMNS), np.int64),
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
    """The bytes of state per group: the answer and the count, and the two
    words of the sum of integers."""
    if layout.in_dtype.kind in "iub":
        return layout.out_dtype.itemsize + 3 * _INT64_BYTES
    return layout.out_dtype.itemsize + _INT64_BYTES


def _add_to_mean(st: MeanState | IntegerMeanState, ri: int, val: float) -> None:
    """Add one value to the running sum of its group."""
    raise NotImplementedError


@register_overload(_add_to_mean)
def _add_to_mean_overload(st: MeanState | IntegerMeanState, ri: int, val: float) -> Callable[..., None]:
    if isinstance(val, (nb.types.Integer, nb.types.Boolean)):

        def _impl_integer(st: MeanState | IntegerMeanState, ri: int, val: float) -> None:
            # tallies inline: a helper handed the array counts its references
            # per value (ten times the loop, measured); mirrors _tick_mean_update
            wrap, value = split_into_words(val)
            low, carry = add_with_carry(st.tallies[ri, _LOW], value)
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


def _write_integer_means(st: MeanState | IntegerMeanState) -> None:
    """Write the answer of every group of integers into ``out``; inexact sums
    are left to the finish."""
    raise NotImplementedError


@register_overload(_write_integer_means)
def _write_integer_means_overload(st: MeanState | IntegerMeanState) -> Callable[..., None]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: MeanState | IntegerMeanState) -> None:
            _write_means_of_tallies(st.out, st.tallies, st.high, st.fill[0])

        return _impl_integer

    def _impl_inexact(st: MeanState | IntegerMeanState) -> None:
        pass

    return _impl_inexact


def _mean_gate(st: MeanState | IntegerMeanState, n_values: int) -> None:
    # answers every group of integers in one loop: a finish call per group
    # counted the references of the state every time (100,000 small groups
    # took 2.5x as long, measured)
    _write_integer_means(st)


def _mean_of_group(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
    """The answer of a group."""
    raise NotImplementedError


@register_overload(_mean_of_group)
def _mean_of_group_overload(
    st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot
) -> Callable[..., _MeanValue]:
    state_type: Any = st
    if state_type.instance_class is IntegerMeanState:

        def _impl_integer(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
            # answered by the gate; one return (two count the references of
            # the state per group)
            mean: _MeanValue = st.out[g]
            return mean

        return _impl_integer

    def _impl_inexact(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
        # ``extra`` is 0: the mean takes no argument of its own
        if st.tallies[g] > extra:
            mean: float = divide(st.out[g], st.tallies[g])
            return mean
        return fill_value

    return _impl_inexact


def _mean_finish(st: MeanState | IntegerMeanState, g: int, fill_value: float, extra: ExtraSlot) -> _MeanValue:
    mean: _MeanValue = _mean_of_group(st, g, fill_value, extra)
    return mean


def _combine_mean_states(acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState) -> None:
    """Fold two chunk states."""
    raise NotImplementedError


@register_overload(_combine_mean_states)
def _combine_mean_states_overload(
    acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState
) -> Callable[..., None]:
    acc_type: Any = acc
    if acc_type.instance_class is IntegerMeanState:

        def _impl_integer(acc: MeanState | IntegerMeanState, other: MeanState | IntegerMeanState) -> None:
            _fold_tallies(acc.tallies, acc.high, other.tallies, other.high)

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
            low, carry = add_with_carry(st.tallies[ri, _LOW], val)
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
    tick_kernel=TickKernel(tick_mean_k),
    state_bytes=_mean_state_bytes,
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
            track_extrema(val, st.low, st.high)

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


def seed_extrema(st: "StdState | MomentState", a: npt.NDArray[np.number]) -> None:
    """Seed the global extrema of the limit checks with the first value."""
    if len(a) > 0:
        st.low[0] = a[0]
        st.high[0] = a[0]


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
    seed=seed_extrema,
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
    seed=seed_extrema,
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
}
