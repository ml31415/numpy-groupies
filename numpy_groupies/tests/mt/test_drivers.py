"""The parallel drivers called directly, under the contract of ``kernel.build``:
the thread count in front, the arguments of the operation in one slot, the
limits of the machine and the bytes of the state behind them.

With one thread a parallel driver runs the sequential one, and its answer is
the same bytes; with more of them it is the same answer - the same bytes again
where the groups are cut into ranges or the chunks keep the first or the last
value, the same up to the order of the additions where chunks are summed.
"""

import numpy as np
import pytest

from numpy_groupies.npg_numba import mt
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.ops.distinct import NS_PER_VALUE_MODE, NS_PER_VALUE_NUNIQUE
from numpy_groupies.npg_numba.ops.order import NS_PER_VALUE_SELECT
from numpy_groupies.npg_numba.ops.sorting import NS_PER_VALUE_SORT, NS_PER_VALUE_TOPK
from numpy_groupies.tests.kernels.helpers import all_kernel_handles, driver_arguments
from numpy_groupies.tests.mt.helpers import N_GROUPS, N_VALUES, assert_same

# the parallel paths compile kernels of their own: the shard of the threads
pytestmark = pytest.mark.mt

# every operation that has a parallel driver, plain and nan variant, the
# kernels of the ticks with them
_HANDLES = {name: handle for name, handle in all_kernel_handles() if handle.mt_driver is not None}

# the cost of a value of every operation that cuts its groups into ranges
_GROUP_NS_PER_VALUE = [
    NS_PER_VALUE_SELECT,
    NS_PER_VALUE_SORT,
    NS_PER_VALUE_TOPK,
    NS_PER_VALUE_NUNIQUE,
    NS_PER_VALUE_MODE,
]


def _calls(name, group_idx, values):
    """The sequential and the parallel driver of ``name``, called as
    ``kernel.call`` calls them: the dtypes the stub resolves, a zero fill of
    the dtype of the answer, the arguments of the operation at their defaults
    - one by one for the sequential driver, in the one slot of the parallel
    one."""
    handle = _HANDLES[name]
    if "tick_" in name:
        # the kernels of the ticks take int64 ticks
        values = np.nan_to_num(values).astype(np.int64)
    else:
        # below one in magnitude, by a power of two: the sums stay exact, and
        # no product of a chunk overflows - an infinite chunk times a zero one
        # is a nan the sequential product never meets
        values = values / 1024
    extra = driver_arguments(name)
    slot = 0 if not extra else extra[0] if len(extra) == 1 else extra
    out_dtype = handle.stub(group_idx[:10], values[:10], *extra).dtype
    fill = out_dtype.type(0)
    state_bytes = handle.state_bytes_per_group_of(StateLayout(out_dtype, out_dtype, values.dtype))

    def sequential(n_groups_requested):
        return handle.driver(group_idx, values, n_groups_requested, out_dtype, out_dtype, fill, False, *extra)

    def parallel(n_threads, n_groups_requested, machine):
        return handle.mt_driver(
            n_threads,
            group_idx,
            values,
            n_groups_requested,
            out_dtype,
            out_dtype,
            fill,
            False,
            slot,
            machine,
            state_bytes,
        )

    return sequential, parallel


@pytest.mark.parametrize("n_groups_requested", [-1, N_GROUPS + 2], ids=["scanned", "given"])
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_parallel_driver_on_one_thread_is_sequential_driver(name, n_groups_requested, group_data):
    """One thread is the sequential path, bit for bit - and the parallel
    driver calls the sequential one the way the stub does, so the fallback
    compiles no second signature of it."""
    sequential, parallel = _calls(name, *group_data)
    desired = sequential(n_groups_requested)
    signatures = set(_HANDLES[name].driver.signatures)
    actual = parallel(1, n_groups_requested, mt.machine_limits())
    assert actual.dtype == desired.dtype
    assert actual.tobytes() == desired.tobytes()
    assert set(_HANDLES[name].driver.signatures) == signatures


@pytest.mark.parametrize("n_threads", [2, 4])
@pytest.mark.parametrize("n_groups_requested", [-1, N_GROUPS + 2], ids=["scanned", "given"])
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_parallel_driver_on_more_threads_gives_same_answer(name, n_groups_requested, n_threads, group_data):
    """More threads, forced past the cost model, give the same answer - up to
    the order of the additions of the chunks."""
    sequential, parallel = _calls(name, *group_data)
    desired = sequential(n_groups_requested)
    machine = mt.machine_limits()._replace(forced_threads=n_threads)
    actual = parallel(n_threads, n_groups_requested, machine)
    assert actual.dtype == desired.dtype
    assert_same(actual, desired, rtol=1e-12)


@pytest.mark.parametrize("n_threads", [2, 4])
def test_data_of_more_threads_takes_parallel_path(n_threads):
    """The comparison above is one of two paths: the shape of the data sends
    every operation to its parallel region - the chunked ones by the forced
    plan, the ones that cut their groups by the cost model itself."""
    machine = mt.machine_limits()._replace(forced_threads=n_threads)
    assert mt.mt_thread_plan(N_GROUPS + 2, n_threads, N_VALUES, 1, 8, machine) == n_threads
    for ns_per_value in _GROUP_NS_PER_VALUE:
        assert mt.should_use_group_mt(N_GROUPS + 2, n_threads, N_VALUES, ns_per_value), ns_per_value
