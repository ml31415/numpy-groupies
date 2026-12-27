"""The factories of the kernels: the compiled driver of an operation, assembled
from its building blocks, behind the stub of its signature.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import resolve_sum_dtype
from numpy_groupies.functions import ADDING_FUNCTIONS, ExtraSlot, default_fill_values, func_extras
from numpy_groupies.npg_numba.hints import align_function_and_loops, unlikely
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.call import StateLayout, build_driver_call
from numpy_groupies.npg_numba.kernel.checks import (
    fill_differs,
    raise_result_out_of_range,
    raise_too_large_for_size,
    read_itemsize,
    resolve_max_groups,
    write_narrowed,
)
from numpy_groupies.npg_numba.kernel.rules import resolve_result_array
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
    UNTAKEN_DRIVER_FILL,
    check_size_fits_memory,
    count_groups,
    has_no_fill,
)

# ---------------------------------------------------------------------------
# The driver contract, one for ``build_kernel``, ``build_custom_kernel`` and
# ``grouped.drivers``.  The driver is the work itself, with no compiled wrapper
# around it: every level of compiled calls is compiled again with its callees.
#
# Sequential, ``driver`` in python and ``{op}_driver`` compiled:
#
#     driver(group_idx, a, n_groups_requested, out_dtype, aux_dtype,
#            fill_value, skip_negative_idx, <the arguments of the operation>)
#
# Three numbers of the groups: ``n_groups_requested`` (the ``size`` of the
# call or a number resolved already, -1 for none), ``n_groups_counted`` (one
# past the largest index, ``count_groups``) and ``n_groups`` (the one that
# sizes arrays and bounds loops, ``resolve_max_groups``).  The arguments of the
# operation follow one by one, in the order of ``functions.FUNC_EXTRAS``: a
# tuple holding a string costs the python call ~12 us to type.  A driver of
# ``build_kernel`` has the one slot ``extra=0``, the only default of a driver.
#
# Parallel, ``mt_driver`` in python and ``{op}_mt_driver`` compiled:
#
#     mt_driver(n_threads, group_idx, a, n_groups_requested, out_dtype,
#               aux_dtype, fill_value, skip_negative_idx, extra, machine,
#               state_bytes)
#
# The thread count is read per call (``kernel.call``): read in compiled code
# it would keep the driver out of the on-disk cache.  The arguments of the
# operation travel in the one slot ``extra`` (the value, the tuple of several,
# or 0); ``machine`` (``mt.MachineLimits``) and ``state_bytes`` feed the cost
# model.  No argument has a default: an omitted one is a signature of its own.
# Where the plan keeps the call on one thread, the parallel driver runs the
# sequential one, bit for bit, with the arguments one by one.
#
# A hand-written driver: ``..._driver_factory(nans)`` returns the sequential
# driver, ``..._mt_driver_factory(nans, driver)`` the parallel one.


def _output_state_bytes(layout: StateLayout) -> int:
    """The bytes a group of the answer holds - the state of the operations
    that write nothing else per group."""
    return layout.out_dtype.itemsize


def _proxy_state_bytes(layout: StateLayout) -> int:
    """The bytes the state holds per group, guessed as one float64 - wrong by
    a factor of two for float32 and complex input, which is why operations
    can declare their own."""
    return 8


def _read_fill_default(name: str) -> AScalar:
    """The default fill of the kernel of the function ``name``, read from the
    table of the functions (``functions.default_fill_values``): the kernel of
    the ticks of a function (``tick_mean``) has the function's, whose nan is
    the 0 of its int64 answer, and a function that takes no fill
    (``validation.has_no_fill``: ``sort``, ``array``) the fill its driver
    is handed and places nowhere (``validation.UNTAKEN_DRIVER_FILL``)."""
    base = name.removeprefix("tick_")
    return UNTAKEN_DRIVER_FILL if has_no_fill(base) else cast("AScalar", default_fill_values[base])


@njit_stable
def first_in_group(group_idx: npt.NDArray[np.integer]) -> int:
    """The first row that is in a group, the length where none is: the state
    is seeded with it, and a skipped row must not widen the extrema of the
    exactness gates of the integer averages."""
    for i in range(group_idx.shape[0]):
        if group_idx[i] >= 0:
            return i
    n_rows: int = group_idx.shape[0]
    return n_rows


# the faults a kernel of ``build_kernel`` returns: a negative index, an index
# beyond the size, and a running answer beyond the narrower integer dtype of
# the answer, whose row the code carries above the three bits
_FAULT_NEGATIVE = 1
_FAULT_TOO_LARGE = 2
_FAULT_BEYOND = 4
_FAULT_ROW_SHIFT = 3


@njit_stable
def _raise_fault(fault: int, n_groups: int, skip_negative_idx: bool) -> None:
    """Raise for a fault a kernel of ``build_kernel`` returned: a negative
    label (unless ``skip_negative_idx``) or a label beyond ``n_groups``.
    One function for every operation: its symbol and cache entry are shared,
    like the no-ops of ``build_kernel``.
    """
    if fault & _FAULT_NEGATIVE and not skip_negative_idx:
        raise ValueError(NEGATIVE_INDICES)
    if fault & _FAULT_TOO_LARGE:
        raise_too_large_for_size(n_groups)


class IntegerDrivers(NamedTuple):
    """The drivers of an operation for integers and flags, of both variants
    (they have no nan): the sequential one, the parallel one and the bytes of
    their state per group."""

    driver: Callable[..., AResult]
    mt_driver: Callable[..., AResult]
    state_bytes: Callable[[StateLayout], int]


class KernelHandle(NamedTuple):
    """The compiled artifact of one operation variant."""

    name: str
    nans: bool
    # the kernel of the operation, exported under its name: the same call from
    # python and jitted code
    stub: Callable[..., Any]
    # the call of the drivers from python: the sequential or the parallel one
    call: Callable[..., AResult | list[AResult]]
    # the sequential driver (the contract at the top of the module): the
    # answer array, or the list of the group arrays of the collecting function
    driver: Callable[..., AResult | list[AResult]]
    # the seeding default of the output (None: seeded with the fill value)
    forced_fill: float | int | None
    # the auxiliary dtype is the input dtype widened with float64 (dispersion, moments)
    aux_widen: bool
    # the output has the input length (the cumulatives)
    nton: bool
    # the bytes of the state per group, measured against the cache by the model
    state_bytes_per_group_of: Callable[[StateLayout], int]
    # the python call for the dtypes the driver cannot take (float16, object and
    # float128 for array)
    fallback: Callable[..., AResult] | None = None
    # the TypeError message for the dtypes no implementation here takes
    refusal: str | None = None
    # the dtypes the driver takes; None: all but complex
    placeable: Callable[[np.dtype | None], bool] | None = None
    # turns the driver result into the caller's (the collecting function)
    post: Callable[..., AResult] | None = None
    # the driver assembles the result: the fill is the business of ``post``
    assembles: bool = False
    # the parallel driver, falling back to the sequential one
    mt_driver: Callable[..., AResult | list[AResult]] | None = None
    # the values from which the parallel path is worth a look
    mt_min_values: int = 0
    # the kernel on the int64 ticks of temporal values (``kernel.temporal``)
    tick: "KernelHandle | None" = None
    # the driver writes into a narrower out dtype itself, range-checked where
    # it is an integer one, computing in the aux dtype: the running kernels of
    # ``build_kernel``
    narrows_at_write: bool = False
    # the drivers of integers and flags, where the operation has its own
    integer_drivers: IntegerDrivers | None = None


class KernelPair(NamedTuple):
    """The plain and the nan-variant handle of one operation; ``nan_variant``
    is None for the operations without one."""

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
    forced_fill: float | None = None,
    seed: Callable[..., None] | None = None,
    gate: Callable[..., None] | None = None,
    finish: Callable[..., Any] | None = None,
    untouched: Callable[..., npt.NDArray[np.bool_]] | None = None,
    update_nan: Callable[..., None] | None = None,
    combine: Callable[..., None] | None = None,
    combine_nan: Callable[..., None] | None = None,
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
    tick_kernel: TickKernel | None = None,
    string_driver: Callable[..., AResult] | None = None,
    integer_drivers: IntegerDrivers | None = None,
) -> KernelPair:
    """The plain and (unless ``nans=False``) the nan variant of an operation,
    composed from jitted building blocks (``kernel`` module docstring).

    The nan variant uses ``update_nan`` where given (a select-form body that
    keeps the loop vectorized), else skips a nan before ``update``.
    ``combine`` folds two chunk states and enables the parallel path.
    ``state_bytes`` declares the bytes of the state per group as a function of
    the dtypes of the call; without it the state is guessed as one float64.
    The ``out`` of the state of a function that adds up (``ADDING_FUNCTIONS``)
    is float64 where the result is float32 (complex128 for complex64), rounded
    once by the finishing pass (``dtypes.resolve_sum_dtype``); an ``update``
    that computes with a value before it adds it widens the value first
    (``arithmetic.widen``).
    ``string_driver`` is the sequential driver of both variants for strings,
    which have no nan: the python call and the typing function of the kernel
    pick it by the type of the values, and the driver of the numbers stays
    as the building blocks compose it.  ``integer_drivers`` take the place of
    the composed drivers for integers and flags in the same way, the parallel
    one included.
    """
    init_c = njit_stable(init)
    adds_up = name in ADDING_FUNCTIONS
    declared_state_bytes = state_bytes if state_bytes is not None else _proxy_state_bytes

    def state_bytes_per_group_of(layout: StateLayout) -> int:
        if adds_up:
            layout = layout._replace(out_dtype=resolve_sum_dtype(layout.out_dtype))
        return declared_state_bytes(layout)

    update_c = njit_stable(update)
    update_nan_c = njit_stable(update_nan) if update_nan is not None else None

    # no-ops for the unused blocks, inlined and folded away: one shared
    # function each (same source, no closure), so symbol, cache entry and
    # specialization are shared.  If "'descr' is NULL" in
    # NRT_adapt_ndarray_to_python appears, give them a name per operation.
    def _seed_none(st: Any, a: Any) -> None:
        pass

    def _record_none(st: Any, ri: int, i: int) -> bool:
        return False

    def _raise_beyond_none(st: Any, group_idx: Any, fault: int) -> None:
        pass

    def record_running(st: Any, ri: int, i: int) -> bool:
        # the one write of a running kernel: the running value of the group,
        # computed in the aux dtype, into the row of the answer in the out
        # dtype - range-checked where that one is a narrower integer dtype,
        # a plain store otherwise, decided when the driver is
        # compiled.  Every running kernel writes here, none on its own; the
        # kernel stops at the first answer beyond the range
        is_beyond: bool = write_narrowed(st.out, i, st.running[ri])
        return is_beyond

    def raise_beyond_running(st: Any, group_idx: Any, fault: int) -> None:
        # the running value of the row the kernel stopped at is the answer
        # beyond the range: the kernel returned right after it was computed
        if fault & _FAULT_BEYOND:
            raise_result_out_of_range(st.out, st.running[group_idx[fault >> _FAULT_ROW_SHIFT]])

    def _keep(out_dtype: Any) -> Any:
        return out_dtype

    def _gate_none(st: Any, n_values: int) -> None:
        pass

    def _finish_none(st: Any, g: int, fill_value: float, extra: ExtraSlot) -> np.generic:
        # the element of the array - the stubs of numpy know no type for it
        value: np.generic = st.out[g]
        return value

    # the blocks that differ per operation carry its name: two functions of
    # one module, qualname and signature share numba's symbol, and a cached
    # driver would bind its callees into the other's environment
    resolve_state_dtype = resolve_sum_dtype if adds_up else njit_stable(_keep)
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

        def fill_untouched(st: Any, out: AResult, n_groups: int, fill_value: float) -> None:
            # a custom fill value also belongs to the untouched groups, whose
            # output was seeded with the forced default of the operation
            if forced_fill is not None and fill_differs(fill_value, forced_fill):
                un = untouched_c(st)
                for g in range(n_groups):
                    if un[g]:
                        out[g] = fill_value

    else:

        def fill_untouched(st: Any, out: AResult, n_groups: int, fill_value: float) -> None:
            pass

    fill_untouched = njit_stable(fill_untouched, name=f"{name}_fill_untouched")

    @njit_stable(name=f"{name}_finish_pass")
    def finish_pass(
        st: Any, n_groups: int, n_values: int, fill_value: float, extra: ExtraSlot, out_dtype: np.dtype
    ) -> AResult:
        """The result array after the gate, the per-group finishing pass and the
        fill of the untouched groups; shared by the sequential and the parallel
        driver."""
        gate_c(st, n_values)
        # the array is bound to a local: a write through the field of a
        # state that came out of a list lands in a copy of it and is lost
        out = resolve_result_array(st.out, out_dtype)
        # results in the first half of the memory of their sums are written in
        # ranges of 1, 1, 2, 4, 8, ... groups: the results of such a range lie
        # before its own sums, so the compiler may compute several at once (and
        # does where the index is unsigned: a negative one counts from the end)
        is_first_half = read_itemsize(st.out.dtype) != read_itemsize(out_dtype)
        first = 0
        while first < n_groups:
            last = min(max(1, 2 * first), n_groups) if is_first_half else n_groups
            for g in range(np.uint64(first), np.uint64(last)):
                out[g] = finish_c(st, g, fill_value, extra)
            first = last
        fill_untouched(st, out, n_groups, fill_value)
        return out

    def build(nan_variant: bool) -> KernelHandle:
        # plain and nan variant are two compiled artifacts of the same source
        # block - without the name prefix their drivers share a symbol too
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
            skip_negative_idx: bool,
        ) -> int:
            # a function of its own: arrays allocated in the caller's frame make
            # the loop ~12% slower (numba reloads the data pointers).  A fault
            # is returned as a number, not raised (an exception out of a
            # parallel region arrives mangled) and not stored in an array (that
            # keeps the loop from vectorizing)

            # the function and its loops start on a fetch window, wherever the
            # linker puts the function
            align_function_and_loops()
            fault = 0
            for i in range(group_idx.shape[0]):
                ri = group_idx[i]
                # the refused rows are marked rare: laid out in line, their
                # blocks put a taken branch behind every row, and the loop's
                # speed then depends on where it lands mod 64 bytes.  A skipped
                # row is routine and needs no fault: it is not marked, a rare
                # block per skipped row would cost two taken branches (the
                # compiler makes one loop of each case)
                if skip_negative_idx:
                    if ri < 0:
                        continue
                elif unlikely(ri < 0):
                    fault |= _FAULT_NEGATIVE
                    continue
                if unlikely(ri >= n_groups):
                    fault |= _FAULT_TOO_LARGE
                    continue
                update_(st, ri, i, a[i], fill_value, extra)
                if record_c(st, ri, i):
                    return fault | _FAULT_BEYOND | (i << _FAULT_ROW_SHIFT)
            return fault

        # the sequential driver; no composed operation has more than one
        # argument of its own (the ddof or the dx)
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
            n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
            state_dtype = resolve_state_dtype(out_dtype)
            st = init_c(n_groups, len(group_idx), state_dtype, aux_dtype, a.dtype, fill_value, forced_fill)
            seed_c(st, a[first_in_group(group_idx) :])
            fault = kernel(group_idx, a, st, fill_value, extra, n_groups, skip_negative_idx)
            _raise_fault(fault, n_groups, skip_negative_idx)
            raise_beyond_c(st, group_idx, fault)
            return finish_pass(st, n_groups, len(group_idx), fill_value, extra, out_dtype)

        mt_driver = None
        if combine is not None:
            # the parallel path: one state per chunk, folded in chunk order;
            # the nan variant folds with its own body where it has one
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
                # (``count_groups`` is inlined: the compiler spreads its scan
                # over the threads)
                if n_groups_requested >= 0:
                    check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype))
                n_groups = (
                    n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx, read_itemsize(out_dtype))
                )
                n_values = len(group_idx)
                threads = mt_thread_plan(n_groups, n_threads, n_values, state_bytes, machine)
                if threads < 2:
                    # the sequential path, bit for bit, called as the stub
                    # calls it
                    if n_extras == 0:
                        return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx)
                    return driver(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx, extra)
                # one chunk and one state per planned thread: no two threads
                # write one state, and the fold in chunk order gives the same
                # bits every time
                n_chunks = threads
                chunk = (n_values + n_chunks - 1) // n_chunks
                faults = np.zeros(n_chunks, np.int64)
                state_dtype = resolve_state_dtype(out_dtype)
                states = [
                    init_c(n_groups, n_values, state_dtype, aux_dtype, a.dtype, fill_value, forced_fill)
                    for _ in range(n_chunks)
                ]
                # a chunk with no row in a group is seeded with the first row
                # of the input that is in one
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
                        faults[c] = kernel(
                            group_idx[start:stop], a[start:stop], state, fill_value, extra, n_groups, skip_negative_idx
                        )
                # the states, folded in the order of their index
                acc = states[0]
                for c in range(1, n_chunks):
                    combine_c(acc, states[c], fill_value, extra)
                fault = faults[0]
                for c in range(1, n_chunks):
                    fault |= faults[c]
                _raise_fault(fault, n_groups, skip_negative_idx)
                return finish_pass(acc, n_groups, n_values, fill_value, extra, out_dtype)

        integer_call = None
        if integer_drivers is not None:
            integer_call = build_driver_call(
                integer_drivers.driver,
                integer_drivers.mt_driver,
                MT_MIN_VALUES,
                integer_drivers.state_bytes,
                True,
                n_extras,
            )
        call = build_driver_call(
            driver,
            mt_driver,
            MT_MIN_VALUES if mt_driver is not None else 0,
            state_bytes_per_group_of,
            mt_driver is not None,
            n_extras,
            string_driver,
            integer_call,
        )
        stub = make_stub(
            op_name,
            driver,
            call,
            rule,
            _read_fill_default(name),
            doc,
            tick=tick_call(op_name, tick_kernel, nan_variant),
            tick_python=tick_python_call(tick_kernel, nan_variant),
            string_driver=string_driver,
            integer_driver=integer_drivers.driver if integer_drivers is not None else None,
        )
        return KernelHandle(
            call=call,
            tick=tick_handle(tick_kernel, nan_variant),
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
            narrows_at_write=nton,
            integer_drivers=integer_drivers,
        )

    plain = build(False)
    nan_variant = build(True) if nans else None
    return KernelPair(plain, nan_variant)


def build_custom_kernel(
    name: str,
    *,
    driver_factory: Callable[[bool], Any],
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    forced_fill: float | None = None,
    nans: bool = True,
    aux_widen: bool = False,
    nton: bool = False,
    fallback: Callable[..., AResult] | None = None,
    refusal: str | None = None,
    placeable: Callable[[np.dtype | None], bool] | None = None,
    post: Callable[..., AResult] | None = None,
    assembles: bool = False,
    mt_driver_factory: Callable[[bool, Callable[..., Any]], Any] | None = None,
    plans_threads: bool = False,
    doc: str | None = None,
    tick_kernel: TickKernel | None = None,
    string_driver: Callable[..., AResult] | None = None,
) -> KernelPair:
    """The plain and the nan variant of an operation with a hand-written
    driver, for the passes that do not fit the accumulate/finish pattern.

    ``driver_factory(nans)`` returns the sequential driver,
    ``mt_driver_factory(nans, driver)`` the parallel one, which falls back to
    ``driver``.  ``string_driver`` is the sequential driver of both variants for
    strings, as in ``build_kernel``.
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
            string_driver,
        )
        stub = make_stub(
            stub_name_variant,
            driver,
            call,
            rule,
            _read_fill_default(name),
            doc,
            tick=tick_call(stub_name_variant, tick_kernel, nan_variant),
            tick_python=tick_python_call(tick_kernel, nan_variant),
            string_driver=string_driver,
        )
        return KernelHandle(
            call=call,
            tick=tick_handle(tick_kernel, nan_variant),
            name=stub_name_variant,
            nans=nan_variant,
            stub=stub,
            driver=driver,
            forced_fill=forced_fill,
            aux_widen=aux_widen,
            nton=nton,
            fallback=fallback,
            refusal=refusal,
            # the state of these operations is the answer itself
            state_bytes_per_group_of=_output_state_bytes,
            placeable=placeable,
            post=post,
            assembles=assembles,
            mt_driver=mt_driver,
            mt_min_values=GROUP_MT_MIN_VALUES if mt_driver is not None else 0,
        )

    plain = build(False)
    nan_variant = build(True) if nans else None
    return KernelPair(plain, nan_variant)
