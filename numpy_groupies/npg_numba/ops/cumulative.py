"""Cumulative (N-to-N) operations: ``running`` accumulates per group and
``build_kernel`` writes it to the position of the value that arrived
(range-checked into a narrower integer dtype); order-sensitive."""

from typing import NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot, default_fill_values
from numpy_groupies.npg_numba.arithmetic import multiply
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.rules import rule_same, rule_widen_int
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.typing import AScalar


class CumulativeState(NamedTuple):
    """``running``: the accumulator per group (aux dtype); ``out``: its value
    at every input position (out dtype); ``pending``: the groups without a
    value yet.

    The first value of a group is stored as is: a running extreme has no
    seed, and 1 is no identity of the complex product (``(1+0j)*(inf+infj)``
    is ``nan+nanj``).  The nan forms keep a group pending through its nans.
    """

    running: npt.NDArray[np.number]
    out: npt.NDArray[np.number]
    pending: npt.NDArray[np.bool_]


def _cumsum_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> CumulativeState:
    # starts at -0.0, the identity of the addition (keeps the sign of a
    # zero), so no pending flag is needed
    return CumulativeState(
        -np.zeros(n_groups, aux_dtype),
        np.full(n_input, fill_value, out_dtype),
        np.zeros(0, np.bool_),
    )


def _cumsum_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    st.running[ri] += val


def _cumsum_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select form: a nan counts as 0, as in nancumsum; no literal 0 for
    # integers (it would unify uint64 and int64 into float64); the 0 of the
    # type of the value, see reductions._sum_update_nan
    if isinstance(val, (float, complex, np.float32, np.complex64)):
        st.running[ri] += val if val == val else type(val)(0)
    else:
        # integer and bool input have no nan, see _sum_update_nan
        st.running[ri] += val


cumsum_k = build_kernel(
    "cumsum",
    init=_cumsum_init,
    update=_cumsum_update,
    update_nan=_cumsum_update_nan,
    rule=rule_widen_int,
    fill_default=0,
    nton=True,
    doc="Running sum within every group",
)


def _cumprod_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> CumulativeState:
    # the rows of the nan form before the first value of a group hold the 1
    return CumulativeState(
        np.ones(n_groups, aux_dtype), np.full(n_input, fill_value, out_dtype), np.ones(n_groups, np.bool_)
    )


def _cumprod_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    cur = st.running[ri]
    if isinstance(cur, (complex, np.complex64)):
        # complex: the first value is stored as is (1 is no identity: it
        # loses -0 and turns inf into nan); select form, since the pending
        # flag of many small groups mispredicts
        first = st.pending[ri]
        st.pending[ri] = False
        product = multiply(cur, val)
        st.running[ri] = val if first else product
    else:
        # real: 1 times a value is that value
        st.running[ri] *= val


def _cumprod_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # a nan is in no product: it leaves the product and the group pending
    cur = st.running[ri]
    if isinstance(cur, (complex, np.complex64)):
        valid = val == val
        first = st.pending[ri]
        st.pending[ri] = first & (val != val)
        product = multiply(cur, val)
        st.running[ri] = (val if first else product) if valid else cur
    elif isinstance(val, (float, np.float32)):
        st.running[ri] *= val if val == val else type(val)(1)
    else:
        # integer and bool input have no nan, see _sum_update_nan
        st.running[ri] *= val


cumprod_k = build_kernel(
    "cumprod",
    init=_cumprod_init,
    update=_cumprod_update,
    update_nan=_cumprod_update_nan,
    rule=rule_widen_int,
    fill_default=0,
    nton=True,
    doc="Running product within every group",
)


def _running_extreme_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> CumulativeState:
    return CumulativeState(
        np.full(n_groups, fill_value, aux_dtype),
        np.full(n_input, fill_value, out_dtype),
        np.ones(n_groups, np.bool_),
    )


def _cummax_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select form (see reductions._max_update); a NaT poisons the rest of the
    # group, so best needs ``cur == cur``; no short circuit: a branch a fifth
    # of the values take mispredicts
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.running[ri]
    best = is_less(cur, val)
    st.running[ri] = val if (first | (val != val) | (best & (cur == cur))) else cur


def _cummax_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # nans neither win nor clear pending
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.running[ri]
    best = is_less(cur, val)
    st.running[ri] = val if (valid & (first | best)) else cur


cummax_k = build_kernel(
    "cummax",
    init=_running_extreme_init,
    update=_cummax_update,
    update_nan=_cummax_update_nan,
    rule=rule_same,
    fill_default=cast("AScalar", default_fill_values["cummax"]),
    nton=True,
    doc="Running maximum within every group",
)


def _cummin_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select form, see reductions._max_update; a NaT, the smallest tick,
    # keeps its group without a guard.  Unlike cummax the short circuit stays:
    # without it this kernel is a third slower (3.0 against 2.0 ms per
    # million values)
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.running[ri]
    best = is_less(val, cur)
    st.running[ri] = val if (first or val != val or best) else cur


def _cummin_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.running[ri]
    best = is_less(val, cur)
    st.running[ri] = val if (valid & (first | best)) else cur


cummin_k = build_kernel(
    "cummin",
    init=_running_extreme_init,
    update=_cummin_update,
    update_nan=_cummin_update_nan,
    rule=rule_same,
    fill_default=cast("AScalar", default_fill_values["cummin"]),
    nton=True,
    doc="Running minimum within every group",
)


KERNELS = {
    "cumsum": cumsum_k,
    "cumprod": cumprod_k,
    "cummax": cummax_k,
    "cummin": cummin_k,
}
