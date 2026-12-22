"""Index-returning reductions: argmax and argmin."""

import functools
from collections.abc import Callable

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import build_custom_kernel
from numpy_groupies.npg_numba.kernel.checks import checked_max_groups, raise_too_large_for_size, read_itemsize
from numpy_groupies.npg_numba.kernel.rules import rule_int64
from numpy_groupies.npg_numba.mt import MachineLimits, mt_thread_plan
from numpy_groupies.npg_numba.ordering import is_less, is_missing
from numpy_groupies.validation import NEGATIVE_INDICES, check_size_fits_memory, count_groups

# argmax/argmin run outside build_kernel (the per-element update call costs
# more than the bodies: 1.06 against 0.60 ms, numba 0.68); one scan serves both
# paths, with the state arrays passed in (allocated inside, ~25% slower: numba
# reloads the data pointers around every store)


@functools.lru_cache(maxsize=4)
def _arg_scan_factory(nans: bool, greater: bool) -> Callable[..., int]:
    """The scan that finds the best value of every group (``greater``: the
    maximum), the nans left out (``nans``) or poisoning their group.

    Branchy on purpose: it writes only when a group changes and the branches
    predict well - the select form measured ~30% slower.
    """

    @njit_stable(name=f"{'nan' if nans else ''}{'argmax' if greater else 'argmin'}_scan")
    def scan(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        out: npt.NDArray[np.int64],
        running: npt.NDArray[np.number],
        pending: npt.NDArray[np.bool_],
        fill_value: float,
        start: int,
    ) -> int:
        """The fault of the indices (a number: an exception cannot leave the
        parallel region); the position of the best value of every group is
        written into ``out``.

        ``out`` holds positions of the whole input (``start`` is the offset of
        the chunk), ``running`` the best value, ``pending`` the groups without
        one.  A nan or NaT in ``running`` poisons its group: it compares
        neither way, so nothing wins it any more.
        """
        fault = 0
        for i in range(group_idx.shape[0]):
            ri = group_idx[i]
            if ri < 0:
                fault = 1
                continue
            val = a[i]
            cur = running[ri]
            # resolved into a local before the branch (872 against 1004 us per
            # million values); a poisoned group's running value is not equal
            # to itself
            live = not is_missing(cur)
            if greater:
                best = live and is_less(cur, val)
            else:
                best = live and is_less(val, cur)
            if is_missing(val):
                if not nans:
                    pending[ri] = False
                    running[ri] = val
                    # poisoned by nan/NaT: the group falls back to the fill
                    # value (numpy names the position of the first one, numpy/numpy#14717)
                    out[ri] = fill_value
                # the nan variant skips the NaT too, unlike np.nanargmin
                # (numpy/numpy#5222, numpy/numpy#14717)
                continue
            if pending[ri] or best:
                # the first value of a group wins a tie
                pending[ri] = False
                running[ri] = val
                out[ri] = start + i
        return fault

    return scan


def _arg_driver_factory(nans: bool, greater: bool) -> Callable[..., npt.NDArray[np.int64]]:
    """The sequential driver of the argmax (``greater``) or the argmin: the
    state, the scan, and the complaint about the indices."""
    scan = _arg_scan_factory(nans, greater)
    name = "argmax" if greater else "argmin"

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
    ) -> npt.NDArray[np.int64]:
        n_groups = checked_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        out = np.full(n_groups, fill_value, out_dtype)
        running = np.empty(n_groups, a.dtype)
        pending = np.ones(n_groups, np.bool_)
        fault = scan(group_idx, a, out, running, pending, fill_value, 0)
        if fault and not skip_negative_idx:
            raise ValueError(NEGATIVE_INDICES)
        return out

    return njit_stable(driver, name=f"{'nan' if nans else ''}{name}_driver")


# the parallel path: the same scan per chunk, the chunk states folded in index
# order, so the result is the sequential one bit for bit


def _arg_mt_driver_factory(
    nans: bool,
    driver: Callable[..., npt.NDArray[np.int64]],
    greater: bool,
) -> Callable[..., npt.NDArray[np.int64]]:
    """The parallel driver of the argmax (``greater=True``) or the argmin."""
    scan = _arg_scan_factory(nans, greater)
    name = "argmax" if greater else "argmin"

    @njit_stable(name=f"{'nan' if nans else ''}{name}_combine")
    def combine(
        outs: npt.NDArray[np.int64],
        runs: npt.NDArray[np.number],
        pends: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.int64]:
        """The chunk states folded in index order: the better value wins, a tie
        the earlier chunk; a poisoned group keeps its fill value."""
        acc_out: npt.NDArray[np.intp] = outs[0]
        acc_run = runs[0]
        acc_pend = pends[0]
        for c in range(1, outs.shape[0]):
            other_out = outs[c]
            other_run = runs[c]
            other_pend = pends[c]
            for g in range(acc_out.size):
                if other_pend[g]:
                    continue
                if acc_pend[g]:
                    # nothing yet: take the other's
                    acc_out[g] = other_out[g]
                    acc_run[g] = other_run[g]
                    acc_pend[g] = False
                    continue
                # a nan/NaT poisons the group: its fill value stands
                if other_run[g] != other_run[g]:
                    acc_out[g] = other_out[g]
                    acc_run[g] = other_run[g]
                    continue
                if acc_run[g] != acc_run[g]:
                    continue
                if greater:
                    if is_less(acc_run[g], other_run[g]):
                        acc_out[g] = other_out[g]
                        acc_run[g] = other_run[g]
                else:
                    if is_less(other_run[g], acc_run[g]):
                        acc_out[g] = other_out[g]
                        acc_run[g] = other_run[g]
        # a copy: the chunk states are released with the array they live in
        return acc_out.copy()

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
    ) -> npt.NDArray[np.int64]:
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
            running = np.empty(n_groups, a.dtype)
            pending = np.ones(n_groups, np.bool_)
            if scan(group_idx, a, out, running, pending, fill_value, 0) and not skip_negative_idx:
                raise ValueError(NEGATIVE_INDICES)
            return out
        # one chunk per planned thread; the chunk states are rows of arrays, not
        # a list (a list in the parallel region: 160 against 96 us per 200k values)
        n_chunks = threads
        chunk = (n_values + n_chunks - 1) // n_chunks
        outs = np.full((n_chunks, n_groups), fill_value, out_dtype)
        runs = np.empty((n_chunks, n_groups), a.dtype)
        pends = np.ones((n_chunks, n_groups), np.bool_)
        faults = np.zeros(n_chunks, np.int64)
        for c in nb.prange(n_chunks):
            start = c * chunk
            stop = np.minimum(start + chunk, n_values)
            faults[c] = scan(
                group_idx[start:stop],
                a[start:stop],
                outs[c],
                runs[c],
                pends[c],
                fill_value,
                start,
            )
        if faults.any() and not skip_negative_idx:
            raise ValueError(NEGATIVE_INDICES)
        return combine(outs, runs, pends)

    return njit_stable(mt_driver, name=f"{'nan' if nans else ''}{name}_mt_driver", parallel=True)


argmax_k = build_custom_kernel(
    "argmax",
    driver_factory=functools.partial(_arg_driver_factory, greater=True),
    mt_driver_factory=functools.partial(_arg_mt_driver_factory, greater=True),
    plans_threads=True,
    rule=rule_int64,
    fill_default=-1,
    doc="Position of the maximum value of every group",
)


argmin_k = build_custom_kernel(
    "argmin",
    driver_factory=functools.partial(_arg_driver_factory, greater=False),
    mt_driver_factory=functools.partial(_arg_mt_driver_factory, greater=False),
    plans_threads=True,
    rule=rule_int64,
    fill_default=-1,
    doc="Position of the minimum value of every group",
)


KERNELS = {
    "argmin": argmin_k,
    "argmax": argmax_k,
}
