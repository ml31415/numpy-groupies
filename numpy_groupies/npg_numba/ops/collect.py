"""Collecting the values of every group - the ``array`` function.

One sequence of values per group, returned as a reflected list of arrays (numba
has no object arrays); the python-level ``aggregate()`` assembles that list into
an object array, so it matches the numpy implementation's result exactly.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.grouped.place import place_values
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import build_custom_kernel
from numpy_groupies.npg_numba.kernel.checks import resolve_max_groups
from numpy_groupies.npg_numba.kernel.rules import rule_object
from numpy_groupies.npg_numpy import aggregate as aggregate_np
from numpy_groupies.npg_numpy.ops.collect import blocks_to_object_array

# the dtypes the compiled driver can place: the other operations let numba
# refuse a dtype it cannot take (a clean NumbaNotImplementedError), while this
# one hands the values to the numpy implementation - the driver would refuse a
# float128 mid-frontend, with its own source in the traceback.  No float16:
# numba has none, and this operation hands the values out unchanged.
_PLACEABLE = frozenset(
    map(
        np.dtype,
        (
            np.bool_,
            *(getattr(np, f"int{w}") for w in (8, 16, 32, 64)),
            *(getattr(np, f"uint{w}") for w in (8, 16, 32, 64)),
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
        ),
    )
)


def _is_placeable(dtype: np.dtype | None) -> bool:
    """Whether the compiled driver can place this dtype.

    No float16 - the numpy implementation copies those values around unchanged.
    """
    return dtype in _PLACEABLE


def _array_driver_factory(nans: bool) -> Callable[..., list[npt.NDArray[np.generic]]]:
    """The compiled driver of the collecting function.

    A group's values are placed in a contiguous block, in input order, so the
    sequence of a group is a slice of one array; handed out as a list of arrays
    - the reflected list numba holds where it cannot hold an object array.  An
    absent group holds an empty array: a custom fill value is applied by the
    post hook, which knows the groups that received no value.
    """

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
    ) -> list[npt.NDArray[np.generic]]:
        # the fill value and the dtypes are of no use - the sequences carry the
        # dtype of the values
        n_groups = resolve_max_groups(group_idx, n_groups_requested)
        counts, starts, values = place_values(group_idx, a, n_groups, skip_negative_idx)
        return [values[s : s + c] for s, c in zip(starts, counts)]

    # (array has no nan variant)
    return njit_stable(driver, name="array_driver")


array_k = build_custom_kernel(
    "array",
    driver_factory=_array_driver_factory,
    rule=rule_object,
    fill_default=0,
    nans=False,
    # the values of a dtype numba has none for (float16, object, float128)
    fallback=aggregate_np,
    # the placeable dtypes, and the assembly of the result into the caller's
    # object array
    placeable=_is_placeable,
    post=blocks_to_object_array,
    assembles=True,
    # an absent group holds an empty sequence - the kernel says so instead of
    # ignoring the fill argument
    reject_fill=True,
    doc="The values of every group, one sequence per group",
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "array": array_k,
}
