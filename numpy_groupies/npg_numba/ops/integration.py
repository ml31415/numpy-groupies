"""The trapezoid integral of the samples of every group; ``dx`` is its argument of its own."""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.arithmetic import multiply, widen
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import fill_differs
from numpy_groupies.npg_numba.kernel.rules import rule_float
from numpy_groupies.npg_numba.kernel.sums import allocate_out_and_sums, count_out_and_sum_bytes, write_sums


def _trapezoid_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the result and the sum, the last value and two flags."""
    return count_out_and_sum_bytes(layout.out_dtype) + layout.in_dtype.itemsize + 1 + 1


class TrapezoidState(NamedTuple):
    """``out`` is the result array, ``sums`` the integral so far
    (``kernel.sums``), ``prev`` the previous sample, ``pending`` the groups
    awaiting their first sample, ``untouched`` the groups without values."""

    out: npt.NDArray[np.inexact]
    sums: npt.NDArray[np.inexact]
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
    out, sums = allocate_out_and_sums(n_groups, out_dtype)
    return TrapezoidState(
        out,
        sums,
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
        st.sums[ri] += multiply(st.prev[ri] + widen(val), 0.5 * dx)
    st.prev[ri] = val


def _trapezoid_gate(st: TrapezoidState, n_values: int) -> None:
    write_sums(st.out, st.sums)


def _trapezoid_untouched(st: TrapezoidState) -> npt.NDArray[np.bool_]:
    return st.untouched


trapezoid_k = build_kernel(
    "trapezoid",
    init=_trapezoid_init,
    update=_trapezoid_update,
    # the gate writes every sum, the finish hands them on
    gate=_trapezoid_gate,
    untouched=_trapezoid_untouched,
    forced_fill=0,
    rule=rule_float,
    doc="Trapezoidal integration of the samples of every group",
    state_bytes=_trapezoid_state_bytes,
)


KERNELS = {
    "trapezoid": trapezoid_k,
}
