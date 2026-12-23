"""skew and kurt: the third and the fourth standardized moment of every
group, from the running central moments of its values (Welford), folded
across chunks after Chan et al.

Skew and kurt of integers check, between the passes, that the number of their
values times their largest magnitude stays within 2**53 (``OverflowError``,
the same inputs in every implementation).
"""

from collections.abc import Callable
from typing import NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.rules import rule_moments
from numpy_groupies.npg_numba.ops.averaging import seed_extrema, track_extrema
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.validation import (
    EXACT_FLOAT64_INTEGER_LIMIT,
    INT64_MIN,
    MOMENTS_NOT_FOR_COMPLEX,
    mean_overflow_message,
)

# the bytes of the count of a group
_INT64_BYTES = 8

# a compiled copy of ``validation``'s message builder - numba cannot call a
# python function, but it can compile one
_mean_overflow_message: Callable[[int, int], str] = njit_stable(mean_overflow_message, name="mean_overflow_message")


# no body of its own: numba compiles the implementation of its overload for the
# argument types
def _mean_limit_check(low: float, high: float, count: int) -> None:
    """Refuse integer moments float64 cannot compute exactly."""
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
            # compare by division, count * high would wrap, and in uint64:
            # numba compares uint64 with int64 in float64, where 2**53 + 1 is 2**53
            if count > 0 and high > np.uint64(EXACT_FLOAT64_INTEGER_LIMIT // count):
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
        track_extrema(val, st.low, st.high)

    # the variants differ in their closure alone: a name each (see ``njit_stable``)
    _moment_update.__name__ = _moment_update.__qualname__ = f"{'nan' if nans else ''}moment_update"
    return _moment_update


_moment_update = _moment_update_factory(False)
_moment_update_nan = _moment_update_factory(True)


def _moment_gate(st: MomentState, n_values: int) -> None:
    # (the values of the groups: a skipped row is no value of the call)
    _mean_limit_check(st.low[0], st.high[0], int(st.counts.sum()))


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
    spread = st.m2[g] ** 1.5
    if spread == 0:
        # a power below the floats: the nan or the infinity numpy divides to, no ZeroDivisionError
        return np.nan if st.m3[g] == 0 else np.inf * np.sign(st.m3[g])
    skew: float = n * np.sqrt(n - 1) / (n - 2) * st.m3[g] / spread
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
    spread = (n - 2) * (n - 3) * st.m2[g] ** 2
    if spread == 0:
        # a power below the floats: the nan or the infinity numpy divides to, no ZeroDivisionError
        return np.nan if st.m4[g] == 0 else np.inf
    # the kurtosis of the group
    kurt: float = n * (n + 1) * (n - 1) * st.m4[g] / spread - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return kurt


skew_k = build_kernel(
    "skew",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
    seed=seed_extrema,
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
    seed=seed_extrema,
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


KERNELS = {
    "skew": skew_k,
    "kurt": kurt_k,
}
