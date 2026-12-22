"""The trapezoid integral of the samples of every group; ``dx`` is its argument of its own."""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.arithmetic import scale_by_parts
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import fill_differs
from numpy_groupies.npg_numba.kernel.rules import rule_float


def _trapezoid_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the sum, the last value and two flags."""
    return layout.out_dtype.itemsize + layout.in_dtype.itemsize + 1 + 1


class TrapezoidState(NamedTuple):
    """``out`` is the integral, the result array, ``prev`` the previous sample,
    ``pending`` the groups awaiting their first sample, ``untouched`` the
    groups without values."""

    out: npt.NDArray[np.inexact]
    prev: npt.NDArray[np.number]
    pending: npt.NDArray[np.bool_]
    untouched: npt.NDArray[np.bool_]
    track: bool


def _trapezoid_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> TrapezoidState:
    track = fill_differs(fill_value, forced_fill)
    untouched = np.ones(n_groups, np.bool_) if track else np.empty(0, np.bool_)
    return TrapezoidState(
        np.zeros(n_groups, out_dtype),
        np.empty(n_groups, in_dtype),
        np.ones(n_groups, np.bool_),
        untouched,
        track,
    )


def _trapezoid_update(st: TrapezoidState, ri: int, i: int, val: float, fill_value: float, dx: float) -> None:
    if st.track:
        st.untouched[ri] = False
    if st.pending[ri]:
        st.pending[ri] = False
    else:
        # a complex pair halved part by part: a nan or an infinity stays in its part
        st.out[ri] += scale_by_parts(st.prev[ri] + val, 0.5 * dx)
    st.prev[ri] = val


def _trapezoid_untouched(st: TrapezoidState) -> npt.NDArray[np.bool_]:
    return st.untouched


trapezoid_k = build_kernel(
    "trapezoid",
    init=_trapezoid_init,
    update=_trapezoid_update,
    untouched=_trapezoid_untouched,
    forced_fill=0,
    fill_default=0,
    rule=rule_float,
    doc="Trapezoidal integration of the samples of every group",
    state_bytes=_trapezoid_state_bytes,
)


KERNELS = {
    "trapezoid": trapezoid_k,
}
