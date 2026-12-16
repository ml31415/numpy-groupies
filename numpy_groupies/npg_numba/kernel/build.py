"""The factories of the kernels: the compiled driver of an operation, assembled
from its building blocks, behind the stub of its signature.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot, func_extras
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.call import StateLayout, build_driver_call
from numpy_groupies.npg_numba.kernel.checks import (
    fill_differs,
    raise_answer_out_of_range,
    raise_too_large_for_size,
    resolve_max_groups,
    write_narrowed,
)
from numpy_groupies.npg_numba.kernel.stub import make_stub
from numpy_groupies.npg_numba.kernel.temporal import TickKernel, tick_call, tick_handle, tick_python_call
from numpy_groupies.npg_numba.mt import (
    GROUP_MT_MIN_VALUES,
    MT_MIN_VALUES,
    MachineLimits,
    mt_thread_plan,
)
from numpy_groupies.typing import AResult, AScalar
from numpy_groupies.validation import (
    NEGATIVE_INDICES,
    NO_NAN_VERSION,
    count_groups,
)

# ---------------------------------------------------------------------------
# The drivers of an operation - one contract for every module of the backend,
# the composed kernels of ``build_kernel``, the hand-written ones of
# ``build_custom_kernel`` and the group path of ``grouped.drivers`` alike.
#
# The driver is the function that does the work, with no compiled wrapper
# around it: in numba every level of compiled calls is a library of its own,
# which is optimized and compiled to machine code once more with all of its
# callees linked in - a wrapper that only adapts the arguments repeats the
# most expensive step of its whole tree, per operation, variant and signature.
#
# The sequential driver, ``driver`` in python and ``{op}_driver`` compiled:
#
#     driver(group_idx, a, n_groups_requested, out_dtype, aux_dtype,
#            fill_value, skip_negative_idx, <the arguments of the operation>)
#
# Three numbers of the groups, told apart by their suffix:
#
# - ``n_groups_requested``: the number the call asks for - the ``size`` of the
#   call, or the number a parallel driver resolved already and hands on - and
#   -1 where none is requested;
# - ``n_groups_counted``: one past the largest index, counted from the labels
#   (``count_groups``);
# - ``n_groups``: the number the answer has, resolved from the two - the only
#   one that sizes an array or bounds a loop.
#
# A driver reads ``n_groups = resolve_max_groups(group_idx,
# n_groups_requested)``, which hands a requested number back without a scan.
# The arguments of the operation follow one by one, in the order of
# ``functions.FUNC_EXTRAS``, and an operation without one takes nothing
# there: the stub, ``kernel.call`` and the tick kernels call it so.  A driver
# of ``build_kernel`` has the one slot ``extra=0`` for them - no composed
# operation has more than one, and the zero is the one of an operation that
# has none.  It is the only default a driver has.  One by one is what a small
# call from python can afford - the dispatcher of numba types a tuple that
# holds a string in python, 12 us a call of the quantile, several times what
# the rest of the call takes.
#
# The parallel driver, ``mt_driver`` in python and ``{op}_mt_driver`` compiled:
#
#     mt_driver(n_threads, group_idx, a, n_groups_requested, out_dtype,
#               aux_dtype, fill_value, skip_negative_idx, extra, machine,
#               state_bytes)
#
# The thread count comes first, read of every call (``kernel.call``): a number
# read inside the compiled code would keep the driver out of the on-disk cache
# (numba refuses to cache a function that reads a dynamic global).  The
# arguments of the operation travel in the one slot ``extra`` - the value
# itself where the operation has one, the tuple of them where it has several,
# a zero where it has none: only a call big enough for the parallel path pays
# the typing of a tuple.  ``machine`` holds the limits of the machine
# (``mt.MachineLimits``) and ``state_bytes`` the bytes the state of the
# operation holds per group, both for the cost model; an operation that cuts
# its groups into ranges asks neither.  No argument has a default: an omitted
# one would be a signature of its own, compiled once more.  Where the plan
# keeps the call on one thread, the parallel driver runs the sequential one
# (or its scan), with its result bit for bit - called with the arguments of
# the operation one by one, as the stub calls it, so that both share one
# compiled signature.
#
# The factories of a hand-written driver: ``..._driver_factory(nans)`` returns
# the sequential driver, ``..._mt_driver_factory(nans, driver)`` the parallel
# one, handed the sequential driver to fall back to.


def _output_state_bytes(layout: StateLayout) -> int:
    """The bytes a group of the answer holds - the state of the operations
    that write nothing else per group."""
    return layout.out_dtype.itemsize


def _proxy_state_bytes(state_size: int) -> Callable[..., int]:
    """The bytes the state holds per group, guessed from its arrays.

    The guess of the model: the number of the arrays of the state times the
    width of a float64.  Every operation declares its own - the guess is
    wrong by a factor of two for the float32 and the complex input, and in
    the direction that lets the parallel path into a state that does not fit
    the cache.
    """

    def state_bytes(layout: StateLayout) -> int:
        return state_size * 8

    return state_bytes


@njit_stable
def first_in_group(group_idx: npt.NDArray[np.integer]) -> int:
    """The first row that is in a group - the length where none is.

    The state of an operation is seeded with the first value it will see (the
    exactness gates of the integer averages start their extrema there), and a
    row of a skipped negative index is no value of any group: a value it
    holds must not widen the extrema the gates refuse on.  Almost always the
    answer of the first row.
    """
    for i in range(group_idx.shape[0]):
        if group_idx[i] >= 0:
            return i
    n_rows: int = group_idx.shape[0]
    return n_rows


# the faults a kernel of ``build_kernel`` returns: a negative index, an index
# beyond the size, and a running answer beyond the narrower integer dtype of
# the answer, whose row the code carries above the three bits (#318)
_FAULT_NEGATIVE = 1
_FAULT_TOO_LARGE = 2
_FAULT_BEYOND = 4
_FAULT_ROW_SHIFT = 3


@njit_stable
def _raise_fault(fault: int, n_groups: int, skip_negative_idx: bool) -> None:
    """The complaint about the indices a kernel of ``build_kernel`` returned,
    in the words of the validation module - the kernel could not raise it
    itself.  A negative index the kernel skipped in any case: the call decides
    whether that is what it asked for.

    One function for every operation and variant: nothing in it is the
    operation's, so its symbol, cache entry and specialization are shared
    like the ones of the unnamed no-ops of ``build_kernel``.
    """
    if fault & _FAULT_NEGATIVE and not skip_negative_idx:
        raise ValueError(NEGATIVE_INDICES)
    if fault & _FAULT_TOO_LARGE:
        raise_too_large_for_size(n_groups)


class KernelHandle(NamedTuple):
    """The compiled artifact of one operation variant.

    ``stub``        the kernel of the operation: the function it is exported
                    under, by name - the same call from python and jitted code
    ``driver``      the compiled sequential driver (see the contract at the
                    top of the module) - the stub, ``call`` and the tick
                    kernels call it with fully resolved arguments and
                    ``n_groups_requested``: the number of the groups asked
                    for (-1: none, counted from the indices) or resolved
                    already
    ``forced_fill`` the seeding default of the output (None: seeded with the
                    fill value itself)
    ``aux_widen``   the auxiliary dtype is the input dtype widened with
                    float64 (the dispersion accumulators)
    ``nton``        the output has the input length (the cumulatives)
    ``fallback``    python-level callable for dtypes the compiled driver
                    cannot handle (complex medians: numba cannot partition
                    complex values)
    ``refusal``     the TypeError message for the dtypes the driver cannot
                    take at all - raised ahead of the kernel, where nothing
                    parallel is running yet
    ``placeable``   the dtypes the compiled driver can take - None means the
                    default: only complex input goes to the fallback
    ``post``        turns the driver result into the caller's (the collecting
                    function assembles an object array of the groups)
    ``assembles``   the driver assembles the result - the fill value is then
                    the post hook's business, not the driver's
    ``mt_driver``   the parallel driver beside the sequential one (chunked via
                    ``combine``, or ranged group loops via
                    ``mt_driver_factory``), under the contract at the top of
                    the module: the thread count in front, the arguments of
                    the operation in one slot, falling back to the very
                    driver that always ran, so a fallback cannot change a
                    result
    ``mt_min_values`` the values from which the parallel path is worth a look
                    - the cost model's floor; the pool size is a runtime call
                    a too-small call should not pay for
    ``state_bytes_per_group_of`` the bytes the state of the operation holds
                    per group, measured from the state itself: the cost model
                    measures the state against the cache of the machine
    """

    name: str
    nans: bool
    stub: Callable[..., Any]
    # the call of the drivers from python: the sequential or the parallel one
    call: Callable[..., AResult | list[AResult]]
    # the driver returns the result array - or the list of the group arrays,
    # for the collecting function
    driver: Callable[..., AResult | list[AResult]]
    forced_fill: float | int | None
    aux_widen: bool
    nton: bool
    fallback: Callable[..., AResult] | None = None
    refusal: str | None = None
    placeable: Callable[[np.dtype | None], bool] | None = None
    post: Callable[..., AResult] | None = None
    assembles: bool = False
    mt_driver: Callable[..., AResult | list[AResult]] | None = None
    mt_min_values: int = 0
    state_bytes_per_group_of: Callable[[StateLayout], int] | None = None
    # whether the parallel path is a chunked one, whose number of threads
    # ``mt.mt_thread_plan`` says before the call as well
    plans_threads: bool = False
    # the kernel on the int64 ticks of temporal values, for the functions
    # whose numeric kernel is not exact on them (see ``kernel.temporal``)
    tick: "KernelHandle | None" = None
    # whether the driver writes its answer into a narrower integer out dtype
    # itself, range-checked, while it computes in the aux dtype (#318): the
    # running kernels of ``build_kernel``, at the write of every row
    narrows_at_write: bool = False


class KernelPair(NamedTuple):
    """Plain and nan-variant handles of one operation; the four operations that
    do not skip nans have no nan variant - ``nan_variant`` is None and the
    property raises there."""

    plain: KernelHandle
    nan_variant: KernelHandle | None

    @property
    def nan(self) -> KernelHandle:
        """The handle of the nan variant of the operation."""
        if self.nan_variant is None:
            raise ValueError(NO_NAN_VERSION.format(func=self.plain.name))
        return self.nan_variant


def build_kernel(
    name: str,
    *,
    # the building blocks are jitted - their state differs from operation to
    # operation, so their parameters stay open
    init: Callable[..., Any],
    update: Callable[..., None],
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar = 0,
    forced_fill: float | None = None,
    seed: Callable[..., None] | None = None,
    gate: Callable[..., None] | None = None,
    finish: Callable[..., Any] | None = None,
    untouched: Callable[..., npt.NDArray[np.bool_]] | None = None,
    update_nan: Callable[..., None] | None = None,
    combine: Callable[..., None] | None = None,
    combine_nan: Callable[..., None] | None = None,
    state_size: int = 1,
    # the bytes the state of the operation holds per group, as a function of
    # the dtypes of the call and of the fill value: the cost model measures
    # the state against the cache of the machine, and it needs the size of it
    # in bytes.  The declaration belongs beside the state, where the arrays
    # of it are named.
    state_bytes: Callable[[StateLayout], int] | None = None,
    nans: bool = True,
    aux_widen: bool = False,
    nton: bool = False,
    fallback: Callable[..., AResult] | None = None,
    refusal: str | None = None,
    placeable: Callable[[np.dtype | None], bool] | None = None,
    post: Callable[..., AResult] | None = None,
    assembles: bool = False,
    doc: str | None = None,
    tick: TickKernel | None = None,
) -> KernelPair:
    """Compose the kernels of one operation from jitted building blocks.

    See the module docstring for the building-block signatures.  Both the plain
    and (unless ``nans=False``) the nan-guarded variant are built; the nan one
    uses ``update_nan`` when provided - a branchless select-form body that
    folds the nan handling into its stores so LLVM keeps the loop vectorized -
    and otherwise the generic guard that skips nan values before ``update``.

    The argument the operation has of its own is read from the table of the
    package by its name, for the driver and the kernel together.
    ``combine`` folds two chunk states into one and enables the parallel path
    - the skewness and kurtosis moments fold as the merge of Chan et al. over
    their Welford running moments, not a plain addition.  ``state_size``
    counts the state arrays against the two of the sum - the state of every
    thread has to be filled and folded again, which the cost model needs to
    know.
    """
    init_c = njit_stable(init)

    # the bytes the state of this operation holds per group - declared
    # beside the state, where the arrays of it are named, and handed to the
    # cost model with every call: the state is measured against the cache of
    # the machine, and the model needs its size in bytes
    state_bytes_per_group_of = state_bytes if state_bytes is not None else _proxy_state_bytes(state_size)

    update_c = njit_stable(update)
    update_nan_c = njit_stable(update_nan) if update_nan is not None else None

    # synthesized no-ops for the unused building blocks - all of them get
    # inlined and folded away, the driver never branches on their presence.
    # They carry no operation in their name: one and the same function in
    # every operation - same source, no closure over anything operation
    # specific - so symbol, cache entry and specialization are shared instead
    # of copied.  Sharing is only sound while that holds, and these four once
    # did carry the operation: numba 0.68 corrupted the boxing of the second
    # driver's return array when the nan variants of sum and sumofsquares ran
    # in that order (one state struct, one signature between them), which #129
    # answered with a name per operation.  The corruption does not reproduce
    # in either order, cold or warm cache, so they are shared again - should
    # the error ("In 'NRT_adapt_ndarray_to_python', 'descr' is NULL") ever
    # come back, the name is the knob.  The blocks that *are* used are
    # different functions per operation and keep the operation's name (see
    # below), as do the drivers and the kernels - except the complaint about
    # the indices (``_raise_fault``), which is one function at module level
    # for the same reason as these: one source, no closure, and no state
    # struct or returned array that the corruption of #129 went through.  The
    # annotations below are documentation only - numba compiles from the
    # argument types, the type checker needs them
    def _seed_none(st: Any, a: Any) -> None:
        pass

    def _record_none(st: Any, ri: int, i: int) -> bool:
        return False

    def _raise_beyond_none(st: Any, group_idx: Any, fault: int) -> None:
        pass

    def record_running(st: Any, ri: int, i: int) -> bool:
        # the one write of a running kernel: the running value of the group,
        # computed in the aux dtype, into the row of the answer in the out
        # dtype - range-checked where that one is a narrower integer dtype
        # (#318), a plain store otherwise, decided when the driver is
        # compiled.  Every running kernel writes here, none on its own; the
        # kernel stops at the first answer beyond the range
        is_beyond: bool = write_narrowed(st.out, i, st.running[ri])
        return is_beyond

    def raise_beyond_running(st: Any, group_idx: Any, fault: int) -> None:
        # the running value of the row the kernel stopped at is the answer
        # beyond the range: the kernel returned right after it was computed
        if fault & _FAULT_BEYOND:
            raise_answer_out_of_range(st.out, st.running[group_idx[fault >> _FAULT_ROW_SHIFT]])

    def _gate_none(st: Any, n_values: int) -> None:
        pass

    def _finish_none(st: Any, g: int, fill_value: float, extra: ExtraSlot) -> np.generic:
        # the element of the array - the stubs of numpy know no type for it
        value: np.generic = st.out[g]
        return value

    # the same story in the other direction: nested blocks of this factory need
    # the operation in their name - two different functions that share module,
    # qualname and signature share numba's mangled symbol, and a driver loaded
    # from the on-disk cache would bind its callees into the environment of the
    # other function, correct types and wrong results (caught for ``last``
    # against ``nanlast``, both taking an int64 and a float64 array)
    seed_c = njit_stable(seed) if seed is not None else njit_stable(_seed_none)
    # (the running kernels - ``nton`` - keep the running value of a group in
    # ``running`` and the answer of a row in ``out``)
    record_c = njit_stable(record_running, name=f"{name}_record") if nton else njit_stable(_record_none)
    raise_beyond_c = (
        njit_stable(raise_beyond_running, name=f"{name}_raise_beyond") if nton else njit_stable(_raise_beyond_none)
    )
    gate_c = njit_stable(gate) if gate is not None else njit_stable(_gate_none)
    finish_c = njit_stable(finish) if finish is not None else njit_stable(_finish_none)
    if untouched is not None:
        untouched_c = njit_stable(untouched)

        def fill_untouched(st: Any, n_groups: int, fill_value: float) -> None:
            # a custom fill value also belongs to the untouched groups, whose
            # output was seeded with the forced default of the operation
            if forced_fill is not None and fill_differs(fill_value, forced_fill):
                un = untouched_c(st)
                for g in range(n_groups):
                    if un[g]:
                        st.out[g] = fill_value

    else:

        def fill_untouched(st: Any, n_groups: int, fill_value: float) -> None:
            pass

    fill_untouched = njit_stable(fill_untouched, name=f"{name}_fill_untouched")

    @njit_stable(name=f"{name}_finish_pass")
    def finish_pass(st: Any, n_groups: int, n_values: int, fill_value: float, extra: ExtraSlot) -> AResult:
        """The gate, the per-group finishing pass and the fill of the untouched
        groups - the same last third of an aggregation's work in the sequential
        and the parallel path."""
        gate_c(st, n_values)
        # the state array is bound to a local: a write through the field of a
        # state that came out of a list lands in a copy of it and is lost
        out: AResult = st.out
        for g in range(n_groups):
            out[g] = finish_c(st, g, fill_value, extra)
        fill_untouched(st, n_groups, fill_value)
        return out

    def build(nan_variant: bool) -> KernelHandle:
        # plain and nan variant are two compiled artifacts of the same source
        # block - without the name prefix their drivers share a symbol too
        # (caught for ``last`` and ``nanlast``)
        op_name = name if not nan_variant else f"nan{name}"
        if nan_variant:
            if update_nan_c is not None:
                update_ = update_nan_c
            else:

                def guarded_update(
                    st: Any,
                    ri: int,
                    i: int,
                    val: float,
                    fill_value: float,
                    extra: ExtraSlot,
                ) -> None:
                    if val == val:
                        update_c(st, ri, i, val, fill_value, extra)

                update_ = njit_stable(guarded_update, name=f"{op_name}_guarded_update")
        else:
            update_ = update_c

        @njit_stable(name=f"{op_name}_kernel")
        def kernel(
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            st: Any,
            fill_value: float,
            extra: ExtraSlot,
            n_groups: int,
        ) -> int:
            # a function of its own on purpose: arrays living in the caller's
            # frame (allocated there, reached through the state) measure the
            # same loop ~12% slower - numba reloads the data pointers around
            # every store (numba 0.68, argmax)
            # a fault of the indices is returned, not raised: an exception out
            # of the parallel region does not reach the caller in one piece
            # (numba hands it over mangled, and with a single chunk it loses it
            # altogether) - the driver reads the code and raises the same
            # complaint
            # the code travels as a number, not as a flag in an array: the
            # store into the array would keep the loop from being vectorized
            # (measured ten times slower)
            fault = 0
            for i in range(group_idx.shape[0]):
                ri = group_idx[i]
                if ri < 0:
                    fault |= _FAULT_NEGATIVE
                    continue
                if ri >= n_groups:
                    fault |= _FAULT_TOO_LARGE
                    continue
                update_(st, ri, i, a[i], fill_value, extra)
                if record_c(st, ri, i):
                    return fault | _FAULT_BEYOND | (i << _FAULT_ROW_SHIFT)
            return fault

        # the sequential driver (see the contract at the top of the module).
        # No composed operation has more than one argument of its own: the
        # ``extra`` is the ddof or the dx, and its default the zero of an
        # operation that has none - its stub hands the driver nothing
        n_extras = len(func_extras(op_name))

        @njit_stable(name=f"{op_name}_driver")
        def driver(
            group_idx: npt.NDArray[np.integer],
            a: npt.NDArray[np.number],
            n_groups_requested: int,
            out_dtype: np.dtype,
            aux_dtype: np.dtype,
            fill_value: float,
            skip_negative_idx: bool,
            extra: ExtraSlot = 0,
        ) -> AResult | list[AResult]:
            n_groups = resolve_max_groups(group_idx, n_groups_requested)
            st = init_c(n_groups, len(group_idx), out_dtype, aux_dtype, a.dtype, fill_value, forced_fill)
            seed_c(st, a[first_in_group(group_idx) :])
            fault = kernel(group_idx, a, st, fill_value, extra, n_groups)
            _raise_fault(fault, n_groups, skip_negative_idx)
            raise_beyond_c(st, group_idx, fault)
            return finish_pass(st, n_groups, len(group_idx), fill_value, extra)

        mt_driver = None
        if combine is not None:
            # The parallel path: one state per chunk, folded in the order of
            # their index - the sequential kernel's result up to the order of
            # the additions, and bit for bit with a single chunk.
            #
            # The nan variant folds with its own body where the plain one is
            # not enough (the select-form kernels); chosen here in the factory,
            # so the driver carries no branch for it.
            combine_c = njit_stable(
                combine_nan if (nan_variant and combine_nan is not None) else combine,
                name=f"{op_name}_combine",
            )

            @njit_stable(name=f"{op_name}_mt_driver", parallel=True)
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
            ) -> AResult | list[AResult]:
                # the count of the groups is inlined (``count_groups``): in this
                # parallel function the compiler spreads its scan over the threads
                # (5 million indices: 0.5 ms against 1.5 ms)
                n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx)
                n_values = len(group_idx)
                threads = mt_thread_plan(n_groups, n_threads, n_values, state_size, state_bytes, machine)
                if threads < 2:
                    # not worth it, or only one thread: the sequential path,
                    # with its result bit for bit - called as the stub calls
                    # it, the operation without an argument of its own
                    # handing it nothing (the branch is decided when the
                    # driver is compiled)
                    if n_extras == 0:
                        return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx)
                    return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, extra)
                # one chunk and one state per thread the plan asks for: the
                # state of a chunk is the state of the chunk, so no two
                # threads ever write into the same one - no lock, and the
                # fold runs in the order of the chunks, the same bits every
                # time.  The threads of the pool beyond the plan idle.
                n_chunks = threads
                chunk = (n_values + n_chunks - 1) // n_chunks
                faults = np.zeros(n_chunks, np.int64)
                n_states = n_chunks
                states = [
                    init_c(n_groups, n_values, out_dtype, aux_dtype, a.dtype, fill_value, forced_fill)
                    for _ in range(n_states)
                ]
                # a chunk with no row in a group is seeded with the first row
                # of the input that is in one: a value of the data, which
                # widens the extrema of the gates by nothing
                first = first_in_group(group_idx)
                for c in nb.prange(n_chunks):
                    start = c * chunk
                    stop = min(start + chunk, n_values)
                    if stop > start:
                        state = states[c]
                        seed_from = start + first_in_group(group_idx[start:stop])
                        if seed_from >= stop:
                            seed_from = first
                        seed_c(state, a[seed_from:])
                        faults[c] = kernel(group_idx[start:stop], a[start:stop], state, fill_value, extra, n_groups)
                # the states, folded in the order of their index
                acc = states[0]
                for c in range(1, n_states):
                    combine_c(acc, states[c], fill_value, extra)
                fault = faults[0]
                for c in range(1, n_chunks):
                    fault |= faults[c]
                _raise_fault(fault, n_groups, skip_negative_idx)
                return finish_pass(acc, n_groups, n_values, fill_value, extra)

        call = build_driver_call(
            driver,
            mt_driver,
            MT_MIN_VALUES if mt_driver is not None else 0,
            state_bytes_per_group_of,
            mt_driver is not None,
            n_extras,
        )
        stub = make_stub(
            op_name,
            driver,
            call,
            rule,
            fill_default,
            doc,
            tick=tick_call(op_name, tick, nan_variant),
            tick_python=tick_python_call(tick, nan_variant),
        )
        return KernelHandle(
            call=call,
            tick=tick_handle(tick, nan_variant),
            name=op_name,
            nans=nan_variant,
            stub=stub,
            driver=driver,
            forced_fill=forced_fill,
            aux_widen=aux_widen,
            nton=nton,
            fallback=fallback,
            refusal=refusal,
            placeable=placeable,
            post=post,
            assembles=assembles,
            mt_driver=mt_driver,
            mt_min_values=MT_MIN_VALUES if mt_driver is not None else 0,
            state_bytes_per_group_of=state_bytes_per_group_of,
            plans_threads=mt_driver is not None,
            narrows_at_write=nton,
        )

    plain = build(False)
    nan_variant = build(True) if nans else None
    return KernelPair(plain, nan_variant)


def build_custom_kernel(
    name: str,
    *,
    driver_factory: Callable[[bool], Any],
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar = 0,
    forced_fill: float | None = None,
    nans: bool = True,
    aux_widen: bool = False,
    nton: bool = False,
    fallback: Callable[..., AResult] | None = None,
    refusal: str | None = None,
    placeable: Callable[[np.dtype | None], bool] | None = None,
    post: Callable[..., AResult] | None = None,
    assembles: bool = False,
    reject_fill: bool = False,
    mt_driver_factory: Callable[[bool, Callable[..., Any]], Any] | None = None,
    plans_threads: bool = False,
    doc: str | None = None,
    tick: TickKernel | None = None,
) -> KernelPair:
    """Compose the kernels of an operation with a hand-written driver.

    ``driver_factory(nans)`` returns the compiled sequential driver, under the
    contract at the top of the module.  For the operations whose passes over
    the data do not fit the accumulate/finish pattern (median groups the data
    with a counting sort before selecting, sort before ordering).

    ``reject_fill`` says the driver cannot place a fill value: the kernel
    refuses one instead of ignoring it silently - a typing error to jitted
    code, a ValueError to python.

    ``mt_driver_factory(nans, driver)`` returns the compiled parallel driver,
    under the same contract; the sequential driver is handed to the factory
    as its second argument, so the parallel one can fall back to it - its
    decision whether the parallel path is worth it, and a fallback to the
    very driver that always ran is the one that cannot change a result.  For
    the operations that cannot be reduced in chunks by a ``combine`` of
    ``build_kernel``.
    """

    def build(nan_variant: bool) -> KernelHandle:
        driver = driver_factory(nan_variant)
        stub_name_variant = name if not nan_variant else "nan" + name
        mt_driver = mt_driver_factory(nan_variant, driver) if mt_driver_factory is not None else None
        call = build_driver_call(
            driver,
            mt_driver,
            GROUP_MT_MIN_VALUES if mt_driver is not None else 0,
            _output_state_bytes,
            plans_threads and mt_driver is not None,
            len(func_extras(stub_name_variant)),
        )
        stub = make_stub(
            stub_name_variant,
            driver,
            call,
            rule,
            fill_default,
            doc,
            reject_fill,
            tick=tick_call(stub_name_variant, tick, nan_variant),
            tick_python=tick_python_call(tick, nan_variant),
        )
        return KernelHandle(
            call=call,
            tick=tick_handle(tick, nan_variant),
            name=stub_name_variant,
            nans=nan_variant,
            stub=stub,
            driver=driver,
            forced_fill=forced_fill,
            aux_widen=aux_widen,
            nton=nton,
            fallback=fallback,
            refusal=refusal,
            # the state of these operations is the answer itself: one number
            # per group, in the output dtype
            state_bytes_per_group_of=_output_state_bytes,
            placeable=placeable,
            post=post,
            assembles=assembles,
            mt_driver=mt_driver,
            mt_min_values=GROUP_MT_MIN_VALUES if mt_driver is not None else 0,
            # a parallel driver that reduces chunks asks ``mt.mt_thread_plan``
            # like the composed kernels do; one that cuts the groups does not
            plans_threads=plans_threads and mt_driver is not None,
        )

    plain = build(False)
    nan_variant = build(True) if nans else None
    return KernelPair(plain, nan_variant)
