"""The ``array`` function: one array of the values per group, returned as a
reflected list (numba has no object arrays); ``blocks_to_object_array``
assembles it into the object array of the numpy implementation."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from numpy_groupies.npg_numba.grouped.place import place_values
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import build_custom_kernel
from numpy_groupies.npg_numba.kernel.checks import read_itemsize, resolve_max_groups
from numpy_groupies.npg_numba.kernel.rules import rule_object
from numpy_groupies.npg_numpy import aggregate as aggregate_np
from numpy_groupies.npg_numpy.ops.collect import blocks_to_object_array

# the dtypes the compiled driver places; others go to the numpy implementation
# (float16: numba has none, float128: the driver would refuse mid-frontend)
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
    """Whether the compiled driver places this dtype."""
    return dtype in _PLACEABLE


def _array_driver_factory(nans: bool) -> Callable[..., list[npt.NDArray[np.generic]]]:
    """The driver of ``array``: the values placed group by group, each
    sequence a slice of one array, as a list of arrays.  An absent group holds
    an empty array (the post hook applies the fill)."""

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
    ) -> list[npt.NDArray[np.generic]]:
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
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
    # the dtypes the driver does not place (float16, float128, objects, strings, dates and durations)
    fallback=aggregate_np,
    placeable=_is_placeable,
    post=blocks_to_object_array,
    assembles=True,
    # an absent group holds an empty sequence: a fill is refused, not ignored
    reject_fill=True,
    doc="The values of every group, one sequence per group",
)


KERNELS = {
    "array": array_k,
}
