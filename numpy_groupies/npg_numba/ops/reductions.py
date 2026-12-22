"""Streaming one-pass reductions: sums, products, lengths, logic, min/max."""

import functools
from collections.abc import Callable
from typing import NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.arithmetic import multiply
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import (
    _FAULT_NEGATIVE,
    _FAULT_TOO_LARGE,
    _raise_fault,
    build_custom_kernel,
    build_kernel,
)
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import (
    checked_max_groups,
    fill_differs,
    raise_too_large_for_size,
    read_itemsize,
    resolve_max_groups,
)
from numpy_groupies.npg_numba.kernel.rules import (
    rule_bool,
    rule_int64,
    rule_same,
    rule_sumofsquares,
    rule_widen_int,
)
from numpy_groupies.npg_numba.mt import MachineLimits, mt_thread_plan
from numpy_groupies.npg_numba.ordering import is_less, is_less_at
from numpy_groupies.validation import NEGATIVE_INDICES, check_size_fits_memory, count_groups


class ReductionState(NamedTuple):
    """The state of the streaming reductions: ``out`` accumulates and is the
    answer; ``untouched`` marks the groups without a value, kept only if
    ``track`` (a non-default fill needs it; the complex ``prod`` always, for
    ``_prod_combine``)."""

    out: npt.NDArray[np.number]
    untouched: npt.NDArray[np.bool_]
    track: bool


class SelectionState(NamedTuple):
    """The state of min/max: ``out`` holds the running best, ``pending`` the
    groups without a value - the first value wins, a nan poisons."""

    out: npt.NDArray[np.number]
    pending: npt.NDArray[np.bool_]


def _reduction_state_bytes(layout: StateLayout) -> int:
    """The bytes of state per group: the answer and one byte for
    ``untouched`` - counted even where that is off: the byte is of no weight,
    and the safe side is the bigger one."""
    return layout.out_dtype.itemsize + 1


@njit_stable
def _allocate_untouched(n_groups: int, track: bool) -> npt.NDArray[np.bool_]:
    """The flags of the groups without a value: all set where they are
    tracked, none where not."""
    return np.ones(n_groups, np.bool_) if track else np.empty(0, np.bool_)


def _reduction_init_factory(seed: int, boolean: bool) -> Callable[..., ReductionState]:
    """The init of a streaming reduction: ``out`` seeded with 0 or 1 (flags
    for the boolean ones), ``untouched`` only where the fill is the caller's own.

    One function per seed, named after it: numba mangles the symbol from
    module and qualname (see ``njit_stable``).
    """
    make = np.ones if seed else np.zeros

    if boolean:

        def init(
            n_groups: int,
            n_input: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            in_dtype: np.dtype,
            fill_value: float,
            forced_fill: float,
        ) -> ReductionState:
            track = fill_differs(fill_value, forced_fill)
            return ReductionState(make(n_groups, np.bool_), _allocate_untouched(n_groups, track), track)

    else:

        def init(
            n_groups: int,
            n_input: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            in_dtype: np.dtype,
            fill_value: float,
            forced_fill: float,
        ) -> ReductionState:
            track = fill_differs(fill_value, forced_fill)
            return ReductionState(make(n_groups, out_dtype), _allocate_untouched(n_groups, track), track)

    kind = ("true" if seed else "false") if boolean else ("ones" if seed else "zeros")
    init.__name__ = init.__qualname__ = f"reduction_init_{kind}"
    return init


# sums and counts start at 0, all at True, any at False
_init_zeros = _reduction_init_factory(0, False)
_init_false = _reduction_init_factory(0, True)
_init_true = _reduction_init_factory(1, True)


def _untouched(st: ReductionState) -> npt.NDArray[np.bool_]:
    """The groups without a value, of every reduction that keeps them."""
    return st.untouched


def _sum_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] += val


def _sum_update_nan(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # branchless: nans add 0; the guarded form compiles ~3x slower.
    # float32/complex64 are named: numba maps python float/complex to the
    # 64-bit types only.  The 0 is of the type of the value: a literal 0.0
    # widens the select of a float32 to float64, and a select with a
    # conversion in an arm is compiled into a branch, which a randomly placed
    # nan mispredicts
    valid = val == val
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    if isinstance(val, (float, complex, np.float32, np.complex64)):
        st.out[ri] += val if valid else type(val)(0)
    elif isinstance(val, (np.datetime64, np.timedelta64)):
        # temporal: NaT contributes nothing (NaT - NaT is NaT, not zero) -
        # the plain variant adds it, which the addition propagates like numpy
        st.out[ri] += val if valid else st.out[ri] - st.out[ri]
    else:
        # integer/bool have no nan - the plain path keeps wide uint64 exact
        # (a literal 0 would unify uint64 with int64 into float64)
        st.out[ri] += val


@njit_stable
def _combine_untouched(acc: ReductionState, other: ReductionState) -> None:
    """The groups that neither chunk touched stay untouched."""
    if acc.track:
        untouched: np.ndarray = acc.untouched
        untouched &= other.untouched


def _combine_sums(acc: ReductionState, other: ReductionState, fill_value: float, extra: ExtraSlot) -> None:
    """Two chunk states folded into one: the sums (and the counts) add up."""
    out: np.ndarray = acc.out
    out += other.out
    _combine_untouched(acc, other)


sum_k = build_kernel(
    "sum",
    init=_init_zeros,
    update=_sum_update,
    update_nan=_sum_update_nan,
    combine=_combine_sums,
    untouched=_untouched,
    forced_fill=0,
    fill_default=0,
    rule=rule_widen_int,
    doc="Sum of the values of every group",
    state_bytes=_reduction_state_bytes,
)


def _prod_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> ReductionState:
    # starts at 1 as numpy's does, also for complex ((1+0j)*(inf+infj) is
    # nan+nanj); complex always tracks ``untouched`` for the fold of the parallel path
    track = fill_differs(fill_value, forced_fill)
    out = np.ones(n_groups, out_dtype)
    return ReductionState(out, _allocate_untouched(n_groups, track or np.iscomplexobj(out)), track)


def _prod_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    cur = st.out[ri]
    if isinstance(cur, (complex, np.complex64)):
        # numpy's product, not numba's (see multiply)
        st.untouched[ri] = False
        st.out[ri] = multiply(cur, val)
    else:
        if st.track:
            st.untouched[ri] = False
        st.out[ri] *= val


def _prod_update_nan(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    valid = val == val
    cur = st.out[ri]
    if isinstance(cur, (complex, np.complex64)):
        # a nan is in no product: it leaves it as is (times 1+0j an infinity
        # would become nan)
        st.untouched[ri] = st.untouched[ri] & (val != val)
        product = multiply(cur, val)
        st.out[ri] = product if valid else cur
        return
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    if isinstance(val, (float, np.float32)):
        # the 1 of the type of the value, see _sum_update_nan
        st.out[ri] *= val if valid else type(val)(1)
    else:
        # integer and bool input have no nan, see _sum_update_nan
        st.out[ri] *= val


def _prod_combine(acc: ReductionState, other: ReductionState, fill_value: float, extra: ExtraSlot) -> None:
    """Two chunk states folded into one: the products multiply - of complex
    values only where both chunks saw a value of the group: the 1 a chunk
    without one holds is no identity of their product, and a group of one
    chunk answers what the sequential pass does."""
    out: np.ndarray = acc.out
    if np.iscomplexobj(out):
        untouched: np.ndarray = acc.untouched
        for g in range(out.size):
            product = multiply(out[g], other.out[g])
            if not other.untouched[g]:
                out[g] = other.out[g] if untouched[g] else product
                untouched[g] = False
    else:
        out *= other.out
    _combine_untouched(acc, other)


prod_k = build_kernel(
    "prod",
    init=_prod_init,
    update=_prod_update,
    update_nan=_prod_update_nan,
    combine=_prod_combine,
    untouched=_untouched,
    forced_fill=1,
    fill_default=1,
    rule=rule_widen_int,
    doc="Product of the values of every group",
    state_bytes=_reduction_state_bytes,
)


def _len_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] += 1


def _len_update_nan(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    valid = val == val
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    st.out[ri] += 1 if valid else 0


len_k = build_kernel(
    "len",
    init=_init_zeros,
    update=_len_update,
    update_nan=_len_update_nan,
    combine=_combine_sums,
    untouched=_untouched,
    forced_fill=0,
    fill_default=0,
    rule=rule_int64,
    doc="Number of values of every group",
    state_bytes=_reduction_state_bytes,
)


def _all_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] &= bool(val)


def _all_update_nan(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    st.out[ri] &= (val != val) | bool(val)


def _combine_all(acc: ReductionState, other: ReductionState, fill_value: float, extra: ExtraSlot) -> None:
    """Two chunk states folded into one: a group is true only if it is true
    in both chunks."""
    out: np.ndarray = acc.out
    out &= other.out
    _combine_untouched(acc, other)


all_k = build_kernel(
    "all",
    init=_init_true,
    update=_all_update,
    update_nan=_all_update_nan,
    combine=_combine_all,
    untouched=_untouched,
    forced_fill=1,
    fill_default=False,
    rule=rule_bool,
    doc="Whether all values of every group are truthy",
    state_bytes=_reduction_state_bytes,
)


def _any_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] |= bool(val)


def _any_update_nan(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    valid = val == val
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    st.out[ri] |= bool(val) & valid


def _combine_any(acc: ReductionState, other: ReductionState, fill_value: float, extra: ExtraSlot) -> None:
    """Two chunk states folded into one: a group is true if it is true in one
    of the chunks."""
    out: np.ndarray = acc.out
    out |= other.out
    _combine_untouched(acc, other)


any_k = build_kernel(
    "any",
    init=_init_false,
    update=_any_update,
    update_nan=_any_update_nan,
    combine=_combine_any,
    untouched=_untouched,
    forced_fill=0,
    fill_default=False,
    rule=rule_bool,
    doc="Whether any value of every group is truthy",
    state_bytes=_reduction_state_bytes,
)


# first/last run outside build_kernel like argmax/argmin (see argreductions):
# one scan for both paths, the state arrays passed in


@functools.lru_cache(maxsize=4)
def _ordered_scan_factory(nans: bool, last: bool) -> Callable[..., int]:
    """The scan that finds the first (or last) value of every group; ``nans``
    left out or taking the group over, ``last`` the direction."""

    @njit_stable(name=f"{'nan' if nans else ''}{'last' if last else 'first'}_scan")
    def scan(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        out: npt.NDArray[np.number],
        seen: npt.NDArray[np.bool_],
    ) -> int:
        """The fault of the indices (a number); the first (or last) value of every group is written into ``out``.

        The last walks backwards (a forward walk writes every value: 813
        against 564 us per million values); a value is read only while its
        group is pending.
        """
        n = group_idx.shape[0]
        start, stop, step = (n - 1, -1, -1) if last else (0, n, 1)
        fault = 0
        for i in range(start, stop, step):
            ri = group_idx[i]
            if ri < 0:
                fault = 1
                continue
            if not seen[ri]:
                val = a[i]
                if nans and val != val:
                    # a nan does not take the group over: the first (last)
                    # valid value is wanted
                    continue
                seen[ri] = True
                out[ri] = val
        return fault

    return scan


def _ordered_driver_factory(nans: bool, last: bool) -> Callable[..., npt.NDArray[np.number]]:
    """The sequential driver of the first (or the last): the state, the scan,
    and the complaint about the indices."""
    scan = _ordered_scan_factory(nans, last)
    name = "last" if last else "first"

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
    ) -> npt.NDArray[np.number]:
        n_groups = checked_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        out = np.full(n_groups, fill_value, out_dtype)
        seen = np.zeros(n_groups, np.bool_)
        fault = scan(group_idx, a, out, seen)
        if fault and not skip_negative_idx:
            raise ValueError(NEGATIVE_INDICES)
        return out

    return njit_stable(driver, name=f"{'nan' if nans else ''}{name}_driver")


def _ordered_mt_driver_factory(
    nans: bool,
    driver: Callable[..., npt.NDArray[np.number]],
    last: bool,
) -> Callable[..., npt.NDArray[np.number]]:
    """The parallel driver of the first (or the last): the same scan per
    chunk, the chunk states folded in index order - the sequential result
    bit for bit."""
    scan = _ordered_scan_factory(nans, last)
    name = "last" if last else "first"

    @njit_stable(name=f"{'nan' if nans else ''}{name}_combine")
    def combine(
        outs: npt.NDArray[np.number],
        flags: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.number]:
        """The states of the chunks, folded in the order of their index."""
        acc: npt.NDArray[np.number] = outs[0]
        if last:
            # the last chunk that has a value for a group wins
            for c in range(1, outs.shape[0]):
                other_flag = flags[c]
                for g in range(acc.size):
                    if other_flag[g]:
                        acc[g] = outs[c][g]
        else:
            # the first chunk that has a value for a group wins
            acc_flag = flags[0]
            for c in range(1, outs.shape[0]):
                other_flag = flags[c]
                for g in range(acc.size):
                    if other_flag[g] and not acc_flag[g]:
                        acc[g] = outs[c][g]
                        acc_flag[g] = True
        # a copy: the chunk states are released with the array they live in
        return acc.copy()

    def mt_driver(
        n_threads: int,
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
        machine: MachineLimits,
        state_bytes: int,
    ) -> npt.NDArray[np.number]:
        # count_groups is inlined here so prange spreads its scan (see
        # _count_groups_overload)
        if n_groups_requested < 0:
            n_groups = count_groups(group_idx, read_itemsize(out_dtype))
        else:
            check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype))
            # a requested number may be larger than the largest index, never smaller
            if count_groups(group_idx) > n_groups_requested:
                raise_too_large_for_size(n_groups_requested)
            n_groups = n_groups_requested
        n_values = group_idx.shape[0]
        threads = mt_thread_plan(n_groups, n_threads, n_values, state_bytes, machine)
        if threads < 2:
            # the sequential scan, without a second count of the groups
            out = np.full(n_groups, fill_value, out_dtype)
            done = np.zeros(n_groups, np.bool_)
            if scan(group_idx, a, out, done) and not skip_negative_idx:
                raise ValueError(NEGATIVE_INDICES)
            return out
        # one chunk per planned thread; the chunk states are rows of arrays,
        # not a list (see argreductions)
        n_chunks = threads
        chunk = (n_values + n_chunks - 1) // n_chunks
        outs = np.full((n_chunks, n_groups), fill_value, out_dtype)
        seen = np.zeros((n_chunks, n_groups), np.bool_)
        faults = np.zeros(n_chunks, np.int64)
        for c in nb.prange(n_chunks):
            start = c * chunk
            stop = np.minimum(start + chunk, n_values)
            faults[c] = scan(group_idx[start:stop], a[start:stop], outs[c], seen[c])
        if faults.any() and not skip_negative_idx:
            raise ValueError(NEGATIVE_INDICES)
        return combine(outs, seen)

    return njit_stable(mt_driver, name=f"{'nan' if nans else ''}{name}_mt_driver", parallel=True)


last_k = build_custom_kernel(
    "last",
    driver_factory=functools.partial(_ordered_driver_factory, last=True),
    mt_driver_factory=functools.partial(_ordered_mt_driver_factory, last=True),
    plans_threads=True,
    rule=rule_same,
    fill_default=np.nan,
    doc="Last value of every group",
)


first_k = build_custom_kernel(
    "first",
    driver_factory=functools.partial(_ordered_driver_factory, last=False),
    mt_driver_factory=functools.partial(_ordered_mt_driver_factory, last=False),
    plans_threads=True,
    rule=rule_same,
    fill_default=np.nan,
    doc="First value of every group",
)


def _allnan_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] &= val != val


allnan_k = build_kernel(
    "allnan",
    init=_init_true,
    update=_allnan_update,
    combine=_combine_all,
    untouched=_untouched,
    forced_fill=1,
    fill_default=False,
    rule=rule_bool,
    nans=False,
    doc="Whether all values of every group are nan",
    state_bytes=_reduction_state_bytes,
)


def _anynan_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    st.out[ri] |= val != val


anynan_k = build_kernel(
    "anynan",
    init=_init_false,
    update=_anynan_update,
    combine=_combine_any,
    untouched=_untouched,
    forced_fill=0,
    fill_default=False,
    rule=rule_bool,
    nans=False,
    doc="Whether any value of every group is nan",
    state_bytes=_reduction_state_bytes,
)


def _selection_init(
    n_groups: int,
    n_input: int,
    out_dtype: np.dtype,
    aux_dtype: np.dtype,
    in_dtype: np.dtype,
    fill_value: float,
    forced_fill: float,
) -> SelectionState:
    return SelectionState(np.full(n_groups, fill_value, out_dtype), np.ones(n_groups, np.bool_))


def _extreme_string_driver_factory(greater: bool) -> Callable[..., npt.NDArray[np.str_]]:
    """The driver of the maximum (``greater``) or the minimum of strings, of
    both variants - a string is no missing value.

    The select form of ``_max_update`` tests every string for a nan by
    comparing it with itself (numba's ``==`` of strings, in the square of
    their width) and writes every string whole; this scan compares a string
    with the best of its group where the arrays hold them, and writes it
    only where it wins.
    """

    @njit_stable(name=f"{'max' if greater else 'min'}_string_scan")
    def scan(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.str_],
        out: npt.NDArray[np.str_],
        pending: npt.NDArray[np.bool_],
    ) -> int:
        """The faults of the indices, as the kernels of ``build_kernel`` return
        them; the best string of every group is written into ``out``.  A
        function of its own, apart from the allocation of the arrays (see
        argreductions)."""
        n_groups = out.shape[0]
        fault = 0
        for i in range(group_idx.shape[0]):
            ri = group_idx[i]
            if ri < 0:
                fault |= _FAULT_NEGATIVE
                continue
            if ri >= n_groups:
                fault |= _FAULT_TOO_LARGE
                continue
            # the first string of a group takes the place of the fill, and
            # wins a tie
            if pending[ri] or (is_less_at(out, ri, a, i) if greater else is_less_at(a, i, out, ri)):
                pending[ri] = False
                out[ri] = a[i]
        return fault

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.str_],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: str,
        skip_negative_idx: bool,
    ) -> npt.NDArray[np.str_]:
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        # seeded with the fill: a group without a string keeps it
        out = np.full(n_groups, fill_value, out_dtype)
        pending = np.ones(n_groups, np.bool_)
        _raise_fault(scan(group_idx, a, out, pending), n_groups, skip_negative_idx)
        return out

    return njit_stable(driver, name=f"{'max' if greater else 'min'}_string_driver")


def _max_update(st: SelectionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select form: the branchy form compiles ~15x slower under numba >= 0.66;
    # out[ri] and the comparison are read into locals first (a call in the
    # select defeats it: 2.5 against 0.8 ms per 500k values).  val != val is
    # tested: a nan compares neither way, so is_less would miss a late nan,
    # unlike np.max; a NaT is the value not equal to itself.  No short
    # circuit: a branch a fifth of the values take mispredicts
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.out[ri]
    best = is_less(cur, val)
    st.out[ri] = val if (first | (val != val) | (best & (cur == cur))) else cur


def _max_update_nan(st: SelectionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # nans neither win nor clear the pending flag
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.out[ri]
    best = is_less(cur, val)
    st.out[ri] = val if (valid & (first | best)) else cur


def _max_combine(acc: SelectionState, other: SelectionState, fill_value: float, extra: ExtraSlot) -> None:
    """Fold two chunk states in data order - the sequential result bit for
    bit.  The select is repeated, not called (a call defeats the branchless form)."""
    out: np.ndarray = acc.out
    pending = acc.pending
    other_out: np.ndarray = other.out
    other_pending: np.ndarray = other.pending
    for g in range(out.size):
        if not other_pending[g]:
            if pending[g]:
                out[g] = other_out[g]
                pending[g] = False
            else:
                val = other_out[g]
                # the temporal guard is dead code for the numeric dtypes - a
                # NaT of the running value poisons its group like a nan does
                if val != val or (out[g] == out[g] and is_less(out[g], val)):
                    out[g] = val


def _max_combine_nan(acc: SelectionState, other: SelectionState, fill_value: float, extra: ExtraSlot) -> None:
    """The counterpart of ``_max_combine`` for the nan variant - nans neither win nor
    clear the pending flag."""
    out: np.ndarray = acc.out
    pending = acc.pending
    other_out: np.ndarray = other.out
    other_pending: np.ndarray = other.pending
    for g in range(out.size):
        if not other_pending[g]:
            if pending[g]:
                out[g] = other_out[g]
                pending[g] = False
            elif is_less(out[g], other_out[g]):
                out[g] = other_out[g]


def _min_combine(acc: SelectionState, other: SelectionState, fill_value: float, extra: ExtraSlot) -> None:
    """The counterpart of ``_max_combine`` for the minimum."""
    out: np.ndarray = acc.out
    pending = acc.pending
    other_out: np.ndarray = other.out
    other_pending: np.ndarray = other.pending
    for g in range(out.size):
        if not other_pending[g]:
            if pending[g]:
                out[g] = other_out[g]
                pending[g] = False
            else:
                val = other_out[g]
                if val != val or is_less(val, out[g]):
                    out[g] = val


def _min_combine_nan(acc: SelectionState, other: SelectionState, fill_value: float, extra: ExtraSlot) -> None:
    """The counterpart of ``_max_combine_nan`` for the minimum."""
    for g in range(acc.out.size):
        if not other.pending[g]:
            if acc.pending[g]:
                acc.out[g] = other.out[g]
                acc.pending[g] = False
            elif is_less(other.out[g], acc.out[g]):
                acc.out[g] = other.out[g]


max_k = build_kernel(
    "max",
    init=_selection_init,
    update=_max_update,
    update_nan=_max_update_nan,
    combine=_max_combine,
    combine_nan=_max_combine_nan,
    rule=rule_same,
    fill_default=np.nan,
    string_driver=_extreme_string_driver_factory(greater=True),
    doc="Maximum value of every group",
    state_bytes=_reduction_state_bytes,
)


def _min_update(st: SelectionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # select form, see _max_update
    first = st.pending[ri]
    st.pending[ri] = False
    cur = st.out[ri]
    best = is_less(val, cur)
    st.out[ri] = val if (first or val != val or best) else cur


def _min_update_nan(st: SelectionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    # see _max_update_nan
    valid = val == val
    first = st.pending[ri]
    st.pending[ri] = first & (val != val)
    cur = st.out[ri]
    best = is_less(val, cur)
    st.out[ri] = val if (valid & (first | best)) else cur


min_k = build_kernel(
    "min",
    init=_selection_init,
    update=_min_update,
    update_nan=_min_update_nan,
    combine=_min_combine,
    combine_nan=_min_combine_nan,
    rule=rule_same,
    fill_default=np.nan,
    string_driver=_extreme_string_driver_factory(greater=False),
    doc="Minimum value of every group",
    state_bytes=_reduction_state_bytes,
)


def _sumofsquares_update(st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot) -> None:
    if st.track:
        st.untouched[ri] = False
    # squared magnitude - real for complex like np.var; bool keeps the plain
    # val * val product (isinstance resolves at compile time per dtype)
    if isinstance(val, (np.float32, np.complex64)) and isinstance(st.out[ri], (np.float64, np.complex128)):
        # a wider dtype is computed in from the start: the square of a
        # float32 rounds, overflows or underflows in float32
        real = np.float64(val.real)
        imag = np.float64(val.imag)
        st.out[ri] += real * real + imag * imag
    elif isinstance(val, bool):
        st.out[ri] += val * val
    elif not isinstance(val, (float, complex, np.float32, np.complex64)) and isinstance(
        st.out[ri], (float, complex, np.float32, np.complex64)
    ):
        # integers asked for in a float or complex dtype are squared in it: their square leaves int64
        part = type(st.out[ri].real)(val)
        st.out[ri] += part * part
    else:
        st.out[ri] += val.real * val.real + val.imag * val.imag


def _sumofsquares_update_nan(
    st: ReductionState, ri: int, i: int, val: float, fill_value: float, extra: ExtraSlot
) -> None:
    valid = val == val
    if st.track:
        st.untouched[ri] = st.untouched[ri] & (val != val)
    if isinstance(val, (np.float32, np.complex64)) and isinstance(st.out[ri], (np.float64, np.complex128)):
        # Select between two float64 values, keeping the conversion out of the select.
        real = np.float64(val.real)
        imag = np.float64(val.imag)
        st.out[ri] += real * real + imag * imag if valid else np.float64(0)
    elif isinstance(val, bool):
        st.out[ri] += val * val
    elif isinstance(val, (float, complex, np.float32, np.complex64)):
        # the 0 of the type of the square, see _sum_update_nan
        square = val.real * val.real + val.imag * val.imag
        st.out[ri] += square if valid else type(square)(0)
    elif isinstance(st.out[ri], (float, complex, np.float32, np.complex64)):
        # integer input has no nan, see _sum_update_nan; squared in a float or complex dtype asked for
        part = type(st.out[ri].real)(val)
        st.out[ri] += part * part
    else:
        st.out[ri] += val.real * val.real + val.imag * val.imag


sumofsquares_k = build_kernel(
    "sumofsquares",
    init=_init_zeros,
    update=_sumofsquares_update,
    update_nan=_sumofsquares_update_nan,
    combine=_combine_sums,
    untouched=_untouched,
    forced_fill=0,
    fill_default=0,
    rule=rule_sumofsquares,
    doc="Sum of the squared magnitudes of the values of every group",
    state_bytes=_reduction_state_bytes,
)


KERNELS = {
    "sum": sum_k,
    "prod": prod_k,
    "len": len_k,
    "all": all_k,
    "any": any_k,
    "last": last_k,
    "first": first_k,
    "allnan": allnan_k,
    "anynan": anynan_k,
    "min": min_k,
    "max": max_k,
    "sumofsquares": sumofsquares_k,
}
