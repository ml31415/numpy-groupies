"""The call of a kernel from python: the sequential driver or the parallel one,
by the cost model of the threads."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraValues
from numpy_groupies.npg_numba import mt as npg_mt
from numpy_groupies.npg_numba.mt import mt_thread_count, mt_thread_plan, run_in_team
from numpy_groupies.typing import AResult, AScalar
from numpy_groupies.validation import is_string_dtype


class StateLayout(NamedTuple):
    """What the size of the state of an operation depends on: the dtypes of
    the call.

    The bytes of the state are a function of them - the dtype of the answer
    says how wide it is, the auxiliary dtype how wide the deviations are, the
    dtype of the input how wide the anchor is.  The operations take what they
    need of it.
    """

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
) -> Callable[..., AResult | list[AResult]]:
    """The call of the compiled drivers of one kernel from python: the
    sequential one, or the parallel one where the cost model says it pays.

    Every python call of a kernel ends here - the one of its stub
    (``npg_numba.mean(group_idx, a)``) and the one of ``aggregate()``.  Jitted
    code calls the sequential driver alone: a compiled function that calls a
    parallel one cannot be cached on disk, and the pool cannot be narrowed
    from inside of one.

    ``skip_negative_idx`` says whether a negative index is skipped - a row that
    belongs to no group - or refused; it travels behind the fill value.

    The arguments the operation has of its own arrive as one tuple, in the
    order of ``functions.FUNC_EXTRAS``, and travel last: the sequential driver
    takes them one by one, the parallel one in the one slot it has for them -
    the value itself where it is one, the tuple where they are several, a zero
    where the operation has none.  One by one is what a small call can afford:
    the dispatcher of numba types a tuple that holds a string in python, at
    15 us a call of the quantile - more than the whole call takes otherwise.

    A parallel driver takes the thread count as its first argument, read of
    every call: a number captured when the call was built would break numba's
    on-disk cache (a dynamic global) and freeze the ``numba.set_num_threads``
    knob - and it is read only where the call is big enough for the parallel
    path at all (``min_values``).  Whether the parallel path pays off is the
    cost model of ``npg_numba.mt``: asked here where the size of the output
    is given (``plan_team``), and by the driver itself otherwise.
    ``measure_state`` says the bytes the state of the operation holds per
    group - the model measures the state against the cache of the machine.
    """

    def plan_team(n_threads: int, n_values: int, size_arg: int, state_bytes: int) -> tuple[int, npg_mt.MachineLimits]:
        """The threads the call runs with - the team its pool is narrowed to - and the limits it is handed.

        Where the size of the output is given, the chunked path is planned
        here already: the plan of the driver would be the same one, and the
        team can be as small as the threads that work.  The plan goes into the
        call as a forced one.  A size the indices have to be scanned for is
        left to the driver, with a team of the threads it may plan with.

        The limits of the machine are asked of every call, like the thread
        count: ``npg_mt.forced_threads`` replaces them for the calls inside it,
        and a value of the machine must not be baked into the compiled
        artifact, whose cache is the user-wide one.
        """
        machine = npg_mt.machine_limits()
        if machine.forced_threads >= 2:
            return min(machine.forced_threads, n_threads), machine
        if plans_threads and size_arg >= 0:
            threads = int(mt_thread_plan(size_arg, n_threads, n_values, 1, state_bytes, machine))
            if threads > 1:
                machine = machine._replace(forced_threads=threads)
            return threads, machine
        return n_threads, machine

    def call(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size_arg: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: AScalar,
        extra: ExtraValues,
        skip_negative_idx: bool = False,
    ) -> AResult | list[AResult]:
        # strings stay sequential: the compiler does not build the parallel
        # loops over an array of them (its rewrite of the array constructors
        # asks numpy for a dtype of the name numba has for it)
        if mt_driver is not None and group_idx.size >= min_values and not is_string_dtype(a.dtype):
            # the thread count is asked of every call, see above
            n_threads = mt_thread_count()
            if n_threads > 1:
                # without a second thread the parallel region is pure overhead
                state_bytes = measure_state(StateLayout(out_dtype, aux_dtype, a.dtype))
                threads, machine = plan_team(n_threads, group_idx.size, size_arg, state_bytes)
                if threads > 1:
                    return run_in_team(
                        threads,
                        mt_driver,
                        threads,
                        group_idx,
                        a,
                        size_arg,
                        out_dtype,
                        aux_dtype,
                        fill_value,
                        skip_negative_idx,
                        0 if n_extras == 0 else extra[0] if n_extras == 1 else extra,
                        machine,
                        state_bytes,
                    )
        if n_extras == 0:
            # most operations have no argument of their own, and the plain
            # call is the quicker one
            return driver(group_idx, a, size_arg, out_dtype, aux_dtype, fill_value, skip_negative_idx)
        return driver(group_idx, a, size_arg, out_dtype, aux_dtype, fill_value, skip_negative_idx, *extra)

    return call
