"""Index-returning reductions: argmax and argmin."""

import functools
from collections.abc import Callable

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import build_custom_kernel
from numpy_groupies.npg_numba.kernel.checks import checked_max_groups, raise_too_large_for_size
from numpy_groupies.npg_numba.kernel.rules import rule_int64
from numpy_groupies.npg_numba.mt import MachineLimits, mt_thread_plan
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.validation import NEGATIVE_INDICES, count_groups

# the scan state per chunk: the best index, the value, the pending groups -
# three arrays of the size of the groups, counted against the sum's two
_ARG_MT_STATE_SIZE = 2


# The scan and the driver of the argmax and the argmin: neither body reaches
# build_kernel (the per-element update call costs more than the bodies save,
# 1.06ms against 0.60ms on numba 0.68), and the loop lives in a function of
# its own with the state arrays passed in - allocating them inside measures
# ~25% slower, numba reloads the data pointers around every store.  ONE scan
# serves both paths, so the tie-break (first of two equal values wins) and
# the poisoning by a nan or a NaT are written down once.


@functools.lru_cache(maxsize=4)
def _arg_scan_factory(nans: bool, greater: bool) -> Callable[..., int]:
    """The scan that finds the best value of every group; ``nans`` left out
    or poisoning, ``greater`` the direction.

    Branchy on purpose: it writes only when a group changes, and with a data
    dependent index the select form could not vectorize anyway - the groups
    settle after a few thousand values, so the branches predict perfectly
    (the select-form nan variant measured ~30% slower: the pointless stores
    cost more than the branches save).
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
        """The index of the best value of every group, and the fault of the indices.

        ``out`` is in whole-input coordinates (``start`` is the chunk
        offset), ``running`` carries the value, ``pending`` marks the unseen
        groups.  A group poisoned by a nan or a NaT says so in ``running`` - it
        compares neither way, so nothing wins it any more, no fourth flag
        array needed.  The fault travels as a number: an exception cannot
        leave the parallel region, the complaint is made after it.
        """
        fault = 0
        for i in range(group_idx.shape[0]):
            ri = group_idx[i]
            if ri < 0:
                fault = 1
                continue
            val = a[i]
            cur = running[ri]
            # resolved into a local before the branch, computed before it -
            # a call costs more than the loop around it (872us against 1004us
            # per million values).  A nan or NaT in the running value poisons
            # its group, and it is the value that is not equal to itself.
            live = cur == cur
            if greater:
                best = live and is_less(cur, val)
            else:
                best = live and is_less(val, cur)
            if val != val:
                if not nans:
                    pending[ri] = False
                    running[ri] = val
                    # a nan or a NaT poisons its group: it wins, the result
                    # falls back to the fill value (numpy names the position
                    # of the first one instead, gh-14717)
                    out[ri] = fill_value
                # the nan variant skips the NaT too, deliberately unlike
                # np.nanargmin/nanargmax, which answer the NaT position where
                # np.nanmin/nanmax skip it (numpy/numpy#5222, #14717, now
                # #33207) - the nan forms of the package skip the missing
                # value of every dtype, as their contract says
                continue
            if pending[ri] or best:
                # the first value of a group wins a tie
                pending[ri] = False
                running[ri] = val
                out[ri] = start + i
        return fault

    return scan


def _arg_driver_factory(nans: bool, greater: bool) -> Callable[..., npt.NDArray[np.int64]]:
    """The compiled driver of the argmax (the greater one) and the argmin:
    allocates the state, runs the scan, raises the fault complaint the
    parallel path cannot raise itself."""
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
        n_groups = checked_max_groups(group_idx, n_groups_requested)
        out = np.full(n_groups, fill_value, out_dtype)
        # the state is allocated here, not in the scan itself: inside the
        # looping function it measures ~25% slower (numba reloads the data
        # pointers around every store)
        running = np.empty(n_groups, a.dtype)
        pending = np.ones(n_groups, np.bool_)
        fault = scan(group_idx, a, out, running, pending, fill_value, 0)
        if fault and not skip_negative_idx:
            raise ValueError(NEGATIVE_INDICES)
        return out

    return njit_stable(driver, name=f"{'nan' if nans else ''}{name}_driver")


# ---------------------------------------------------------------------------
# the parallel path - the same scan per chunk of the data, the chunk states
# folded in index order (the better value wins, a tie the earlier chunk),
# so the result is the sequential one bit for bit


def _arg_mt_driver_factory(
    nans: bool,
    driver: Callable[..., npt.NDArray[np.int64]],
    greater: bool,
) -> Callable[..., npt.NDArray[np.int64]]:
    """The parallel driver of the argmax (the greater one) and the argmin."""
    scan = _arg_scan_factory(nans, greater)
    name = "argmax" if greater else "argmin"

    @njit_stable(name=f"{'nan' if nans else ''}{name}_combine")
    def combine(
        outs: npt.NDArray[np.int64],
        runs: npt.NDArray[np.number],
        pends: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.int64]:
        """The chunk states, folded in index order: the better value
        wins, a tie the earlier chunk; a nan or a NaT says the group is poisoned -
        the fill value it wrote stands, nothing wins it any more."""
        acc_out: npt.NDArray[np.intp] = outs[0]
        acc_run = runs[0]
        acc_pend = pends[0]
        for c in range(1, outs.shape[0]):
            other_out = outs[c]
            other_run = runs[c]
            other_pend = pends[c]
            for g in range(acc_out.size):
                if other_pend[g]:
                    # the other chunk has no value for this group
                    continue
                if acc_pend[g]:
                    # the accumulator has no value yet: the other
                    # chunk's value is the group's
                    acc_out[g] = other_out[g]
                    acc_run[g] = other_run[g]
                    acc_pend[g] = False
                    continue
                if other_run[g] != other_run[g]:
                    # a nan or a NaT of the other chunk poisons the group - its
                    # fill value stands
                    acc_out[g] = other_out[g]
                    acc_run[g] = other_run[g]
                    continue
                if acc_run[g] != acc_run[g]:
                    # the group is poisoned already: nothing wins it any
                    # more
                    continue
                if greater:
                    if is_less(acc_run[g], other_run[g]):
                        acc_out[g] = other_out[g]
                        acc_run[g] = other_run[g]
                else:
                    if is_less(other_run[g], acc_run[g]):
                        acc_out[g] = other_out[g]
                        acc_run[g] = other_run[g]
        # the result is a copy of the first chunk's row - the chunk
        # states are released with the array they live in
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
        # the count of the groups is inlined (``count_groups``): in this parallel
        # function the compiler spreads its scan over the threads (5 million
        # indices: 0.5 ms against 1.5 ms), and the sequential driver behind it
        # is not asked to scan a second time
        n_groups_counted = count_groups(group_idx)
        if n_groups_requested < 0:
            n_groups = n_groups_counted
        else:
            # a requested number may be larger than the largest index, never smaller
            if n_groups_counted > n_groups_requested:
                raise_too_large_for_size(n_groups_requested)
            n_groups = n_groups_requested
        n_values = group_idx.shape[0]
        threads = mt_thread_plan(n_groups, n_threads, n_values, _ARG_MT_STATE_SIZE, state_bytes, machine)
        if threads < 2:
            # not worth it, or one thread only: the scan of the sequential
            # driver over the whole input, with its result bit for bit -
            # and without its pass for the number of the groups, which is known here
            out = np.full(n_groups, fill_value, out_dtype)
            running = np.empty(n_groups, a.dtype)
            pending = np.ones(n_groups, np.bool_)
            if scan(group_idx, a, out, running, pending, fill_value, 0) and not skip_negative_idx:
                raise ValueError(NEGATIVE_INDICES)
            return out
        # one chunk per thread the plan asks for: the states of the
        # chunks are the rows of the arrays below, and the threads of the
        # pool beyond the plan idle
        n_chunks = threads
        chunk = (n_values + n_chunks - 1) // n_chunks
        # the chunk states are the rows of four arrays, not a list of
        # arrays - a list inside the parallel region costs more than the
        # region saves (160us against 96us per 200k values on four threads)
        outs = np.full((n_chunks, n_groups), fill_value, out_dtype)
        runs = np.empty((n_chunks, n_groups), a.dtype)
        pends = np.ones((n_chunks, n_groups), np.bool_)
        # the fault of the indices of every chunk
        faults = np.zeros(n_chunks, np.int64)
        for c in nb.prange(n_chunks):
            start = c * chunk
            # np.minimum and not min: the module global 'min' is the min
            # kernel, not the builtin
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


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "argmin": argmin_k,
    "argmax": argmax_k,
}
