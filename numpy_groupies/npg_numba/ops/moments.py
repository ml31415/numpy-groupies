"""skew and kurt: the third and the fourth standardized moment of every
group.  Of floats from the running central moments of its values (Welford),
folded across chunks after Chan et al.; of integers and flags from the exact
deviations of their values from the mean (``ops.exact_moments``).
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.rules import rule_moments
from numpy_groupies.npg_numba.ops.exact_moments import build_integer_drivers
from numpy_groupies.validation import MOMENTS_NOT_FOR_COMPLEX

# the bytes of the count of a group
_INT64_BYTES = 8


class MomentState(NamedTuple):
    """The running central moments of skew/kurt of floats: ``m1`` the mean,
    ``m2``/``m3``/``m4`` the deviation powers, in the aux dtype, and the
    counts."""

    out: npt.NDArray[np.floating]
    m1: npt.NDArray[np.floating]
    m2: npt.NDArray[np.floating]
    m3: npt.NDArray[np.floating]
    m4: npt.NDArray[np.floating]
    counts: npt.NDArray[np.int64]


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

    # the variants differ in their closure alone: a name each (see ``njit_stable``)
    _moment_update.__name__ = _moment_update.__qualname__ = f"{'nan' if nans else ''}moment_update"
    return _moment_update


_moment_update = _moment_update_factory(False)
_moment_update_nan = _moment_update_factory(True)


def _moment_combine(acc: MomentState, other: MomentState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states (Chan et al.: each chunk's Welford moments are
    about its own mean).  Not the sequential arithmetic: the result differs in
    the last bits, like float sums."""
    n_a = acc.counts
    n_b = other.counts
    total = n_a + n_b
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


@njit_stable
def compute_skewness(n: int, squares: float, cubes: float, fill_value: float) -> float:
    """The skewness of a group of ``n`` values from the sums of the squares and
    of the cubes of their deviations from the mean, or of any multiple of the
    deviations: the scale cancels.  The fill for no value, a nan for fewer
    than three."""
    if n == 0:
        return fill_value
    if n < 3:
        # fewer than three values have no skewness
        return np.nan
    if squares == 0:
        # no spread, no skewness - pandas answers a zero
        return 0.0
    spread = squares**1.5
    if spread == 0:
        # a power below the floats: the nan or the infinity numpy divides to, no ZeroDivisionError
        return np.nan if cubes == 0 else np.inf * np.sign(cubes)
    skew: float = n * np.sqrt(n - 1) / (n - 2) * cubes / spread
    return skew


@njit_stable
def compute_kurtosis(n: int, squares: float, fourth_powers: float, fill_value: float) -> float:
    """The excess kurtosis of a group of ``n`` values from the sums of the
    squares and of the fourth powers of their deviations from the mean, or of
    any multiple of the deviations: the scale cancels.  The fill for no value,
    a nan for fewer than four."""
    if n == 0:
        return fill_value
    if n < 4:
        # fewer than four values have no kurtosis
        return np.nan
    if squares == 0:
        return 0.0
    spread = (n - 2) * (n - 3) * squares**2
    if spread == 0:
        # a power below the floats: the nan or the infinity numpy divides to, no ZeroDivisionError
        return np.nan if fourth_powers == 0 else np.inf
    # the kurtosis of the group
    kurt: float = n * (n + 1) * (n - 1) * fourth_powers / spread - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return kurt


def _skew_finish(st: MomentState, g: int, fill_value: float, extra: ExtraSlot) -> float:
    return compute_skewness(st.counts[g], st.m2[g], st.m3[g], fill_value)


def _kurt_finish(st: MomentState, g: int, fill_value: float, extra: ExtraSlot) -> float:
    return compute_kurtosis(st.counts[g], st.m2[g], st.m4[g], fill_value)


skew_k = build_kernel(
    "skew",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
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
    integer_drivers=build_integer_drivers("skew", 3, compute_skewness),
)


kurt_k = build_kernel(
    "kurt",
    init=_moment_init,
    update=_moment_update,
    update_nan=_moment_update_nan,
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
    integer_drivers=build_integer_drivers("kurt", 4, compute_kurtosis),
)


KERNELS = {
    "skew": skew_k,
    "kurt": kurt_k,
}
