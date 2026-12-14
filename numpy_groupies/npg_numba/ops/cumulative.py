"""Cumulative (N-to-N) operations: every input position gets an output.

``running`` accumulates per group, ``record`` copies it to the output position
of the value that just arrived - one pass in input order, hence order-sensitive
(unlike the reductions).
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.arithmetic import multiply_c
from numpy_groupies.npg_numba.kernel.build import build_kernel
from numpy_groupies.npg_numba.kernel.rules import rule_same, rule_widen_int
from numpy_groupies.npg_numba.ordering import is_less


class CumulativeState(NamedTuple):
    """``running`` accumulates per group, ``out`` records it at every input
    position, ``pending`` holds the groups that have not seen a value yet.

    The first value of a pending group is stored as it is: a running extreme
    has no seed to start from, and 1 is no identity of the complex product -
    ``(1+0j) * (inf+infj)`` is ``nan+nanj``.  The sum needs no pending flag,
    it starts at its identity.  The nan forms keep a group pending through
    its nans, the rows before its first value hold the 1 or the fill value.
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
    # the sum starts at -0.0, the identity of the addition: -0.0 plus a value
    # is that value, the sign of a zero included, where 0.0 + -0.0 is 0.0 -
    # so the first value of a group needs no pending flag; every position of
    # out is written in the same pass that fills running
    return CumulativeState(
        -np.zeros(n_groups, out_dtype),
        np.full(n_input, fill_value, out_dtype),
        np.zeros(0, np.bool_),
    )


def _cumsum_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    st.running[ri] += val


def _cumsum_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select-form twin of _cumsum_update - a nan counts as 0, as in numpy's
    # nancumsum, the position still records the sum; integer input has no nan
    # and keeps the plain path (a literal 0 would unify uint64 and int64 into
    # float64)
    if isinstance(val, (float, complex, np.float32, np.complex64)):
        st.running[ri] += val if val == val else 0.0
    else:
        # integer and bool input have no nan, see _sum_update_nan
        st.running[ri] += val


def _cumsum_record(st: CumulativeState, ri: int, i: int) -> None:
    st.out[i] = st.running[ri]


cumsum_k = build_kernel(
    "cumsum",
    init=_cumsum_init,
    update=_cumsum_update,
    update_nan=_cumsum_update_nan,
    record=_cumsum_record,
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
        np.ones(n_groups, out_dtype), np.full(n_input, fill_value, out_dtype), np.ones(n_groups, np.bool_)
    )


def _cumprod_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    cur = st.running[ri]
    if isinstance(cur, (complex, np.complex64)):
        # 1 is no identity of the complex product: (1+0j) * (inf+infj) is
        # nan+nanj, and (1+0j) * (-0-2j) loses the sign of the zero - the
        # first value of a group is stored as it is; select-form on purpose,
        # the pending flag of many small groups would mispredict a branch.
        # The product is numpy's, resolved into a local before the select;
        # the accumulator decides, a real value of a call that asks for a
        # complex dtype included
        first = st.pending[ri]
        st.pending[ri] = False
        product = multiply_c(cur, val)
        st.running[ri] = val if first else product
    else:
        # 1 times a real value is that value, the sign of a zero, an infinity
        # and a nan included
        st.running[ri] *= val


def _cumprod_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select-form twin of _cumprod_update - a nan is in no product: it leaves
    # the running product as it is and the group pending
    cur = st.running[ri]
    if isinstance(cur, (complex, np.complex64)):
        valid = val == val
        first = st.pending[ri]
        st.pending[ri] = first & (val != val)
        product = multiply_c(cur, val)
        st.running[ri] = (val if first else product) if valid else cur
    elif isinstance(val, (float, np.float32)):
        st.running[ri] *= val if val == val else 1.0
    else:
        # integer and bool input have no nan, see _sum_update_nan
        st.running[ri] *= val


def _cumprod_record(st: CumulativeState, ri: int, i: int) -> None:
    st.out[i] = st.running[ri]


cumprod_k = build_kernel(
    "cumprod",
    init=_cumprod_init,
    update=_cumprod_update,
    update_nan=_cumprod_update_nan,
    record=_cumprod_record,
    rule=rule_widen_int,
    fill_default=0,
    nton=True,
    doc="Running product within every group",
)


def _cummax_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> CumulativeState:
    return CumulativeState(
        np.full(n_groups, fill_value, out_dtype),
        np.full(n_input, fill_value, out_dtype),
        np.ones(n_groups, np.bool_),
    )


def _cummax_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select-form on purpose, see reductions._max_update
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.running[ri]
    # the comparison is resolved into a local before the select expression -
    # reaching it as a call defeats the branchless form (2.5ms vs 0.8ms per 500k)
    best = is_less(cur, val)
    # temporal input: a NaT poisons the rest of its group (numpy carries it
    # through the running maximum) - the comparison alone would order NaT as
    # the smallest tick and let the next value win; a NaT is the value not
    # equal to itself
    # no short circuit: python's or is a branch, and a branch a fifth of the
    # values take mispredicts (temporal NaTs sit at random places)
    st.running[ri] = val if (first | (val != val) | (best & (cur == cur))) else cur


def _cummax_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select-form twin of _cummax_update - nans neither win nor clear pending
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.running[ri]
    # the comparison is resolved into a local before the select expression -
    # reaching it as a call defeats the branchless form (2.5ms vs 0.8ms per 500k)
    best = is_less(cur, val)
    st.running[ri] = val if (valid & (first | best)) else cur


def _cummax_record(st: CumulativeState, ri: int, i: int) -> None:
    st.out[i] = st.running[ri]


cummax_k = build_kernel(
    "cummax",
    init=_cummax_init,
    update=_cummax_update,
    update_nan=_cummax_update_nan,
    record=_cummax_record,
    rule=rule_same,
    fill_default=0,
    nton=True,
    doc="Running maximum within every group",
)


def _cummin_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> CumulativeState:
    return CumulativeState(
        np.full(n_groups, fill_value, out_dtype),
        np.full(n_input, fill_value, out_dtype),
        np.ones(n_groups, np.bool_),
    )


def _cummin_update(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select-form on purpose, see reductions._min_update
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.running[ri]
    # the comparison is resolved into a local before the select expression -
    # reaching it as a call defeats the branchless form (2.5ms vs 0.8ms per 500k)
    best = is_less(val, cur)
    # the short circuit stays: without it this kernel is a third slower
    # (2.0ms vs 3.0ms per million values) - it saves the comparison branch of
    # a value that does not win the group
    st.running[ri] = val if (first or val != val or best) else cur


def _cummin_update_nan(st: CumulativeState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.running[ri]
    # the comparison is resolved into a local before the select expression -
    # reaching it as a call defeats the branchless form (2.5ms vs 0.8ms per 500k)
    best = is_less(val, cur)
    st.running[ri] = val if (valid & (first | best)) else cur


def _cummin_record(st: CumulativeState, ri: int, i: int) -> None:
    st.out[i] = st.running[ri]


cummin_k = build_kernel(
    "cummin",
    init=_cummin_init,
    update=_cummin_update,
    update_nan=_cummin_update_nan,
    record=_cummin_record,
    rule=rule_same,
    fill_default=0,
    nton=True,
    doc="Running minimum within every group",
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "cumsum": cumsum_k,
    "cumprod": cumprod_k,
    "cummax": cummax_k,
    "cummin": cummin_k,
}
