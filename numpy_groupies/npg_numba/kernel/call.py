"""The call of a kernel from python: the sequential driver or the parallel one,
by the cost model of the threads."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraValues
from numpy_groupies.npg_numba.mt import MachineLimits, machine_limits, mt_thread_count, mt_thread_plan, run_in_team
from numpy_groupies.typing import AResult, AScalar
from numpy_groupies.validation import STRING_KINDS, is_string_dtype

# the kinds of the values the drivers of integers take
INTEGER_AND_FLAG_KINDS = "iub"


class StateLayout(NamedTuple):
    """The dtypes of the call the bytes of the state of an operation depend on."""

    out_dtype: np.dtype
    aux_dtype: np.dtype
    in_dtype: np.dtype


def build_driver_call(
    driver: Callable[..., AResult | list[AResult]],
    mt_driver: Callable[..., AResult | list[AResult]] | None,
    min_values: int,
    measure_state: Callable[[StateLayout], int],
    plans_threads: bool,
    n_extras: int,
    string_driver: Callable[..., AResult] | None = None,
    integer_call: Callable[..., AResult | list[AResult]] | None = None,
) -> Callable[..., AResult | list[AResult]]:
    """The python call of the drivers of one kernel: the sequential driver,
    or the parallel one where the cost model (``npg_numba.mt``) says it pays.

    Every python call of a kernel ends here (the stub and ``aggregate()``);
    jitted code calls the sequential driver alone, since a compiled caller of
    a parallel function is not cached on disk.  The thread count is read per
    call, and only from ``min_values`` on.  The own arguments of the operation
    arrive as one tuple and travel as the contract of ``kernel.build`` says.
    ``measure_state`` gives the bytes of the state per group;
    ``string_driver`` takes the place of ``driver`` for strings, and
    ``integer_call`` (the call of the drivers of integers) the place of the
    whole call for integers and flags.
    """

    def plan_team(
        n_threads: int, n_values: int, n_groups_requested: int, state_bytes: int
    ) -> tuple[int, MachineLimits]:
        """The threads the call runs with and the limits of the machine it is
        handed.  Where ``n_groups_requested`` is given the chunked path is
        planned here, so the team is the plan; otherwise (-1) the driver plans
        within the team.  The limits are read per call, never compiled in.
        """
        machine = machine_limits()
        if machine.forced_threads >= 2:
            return min(machine.forced_threads, n_threads), machine
        if plans_threads and n_groups_requested >= 0:
            threads = int(mt_thread_plan(n_groups_requested, n_threads, n_values, state_bytes, machine))
            if threads > 1:
                machine = machine._replace(forced_threads=threads)
            return threads, machine
        return n_threads, machine

    def call_in_team(
        parallel_driver: Callable[..., AResult | list[AResult]],
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: AScalar,
        extra: ExtraValues,
        skip_negative_idx: bool,
    ) -> AResult | list[AResult] | None:
        """The result of the parallel driver run by a team of threads; None where the plan gives the call no
        second thread."""
        # the thread count is asked of every call, see above
        n_threads = mt_thread_count()
        if n_threads < 2:
            # without a second thread the parallel region is pure overhead
            return None
        state_bytes = measure_state(StateLayout(out_dtype, aux_dtype, a.dtype))
        threads, machine = plan_team(n_threads, group_idx.size, n_groups_requested, state_bytes)
        if threads < 2:
            return None
        return run_in_team(
            threads,
            parallel_driver,
            threads,
            group_idx,
            a,
            n_groups_requested,
            out_dtype,
            aux_dtype,
            fill_value,
            skip_negative_idx,
            0 if n_extras == 0 else extra[0] if n_extras == 1 else extra,
            machine,
            state_bytes,
        )

    def call(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: AScalar,
        extra: ExtraValues,
        skip_negative_idx: bool = False,
    ) -> AResult | list[AResult]:
        # (the kind alone: the whole test of a string dtype costs numbers a
        # tenth of a microsecond per call)
        if string_driver is not None and a.dtype.kind in STRING_KINDS:
            return string_driver(
                group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, skip_negative_idx, *extra
            )
        if integer_call is not None and a.dtype.kind in INTEGER_AND_FLAG_KINDS:
            return integer_call(
                group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, extra, skip_negative_idx
            )
        # strings stay sequential: the compiler does not build the parallel
        # loops over an array of them (its rewrite of the array constructors
        # asks numpy for a dtype of the name numba has for it)
        if mt_driver is not None and group_idx.size >= min_values and not is_string_dtype(a.dtype):
            result = call_in_team(
                mt_driver, group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, extra, skip_negative_idx
            )
            if result is not None:
                return result
        if n_extras == 0:
            # most operations have no argument of their own, and the plain
            # call is the quicker one
            return driver(group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, skip_negative_idx)
        return driver(group_idx, a, n_groups_requested, out_dtype, aux_dtype, fill_value, skip_negative_idx, *extra)

    return call
