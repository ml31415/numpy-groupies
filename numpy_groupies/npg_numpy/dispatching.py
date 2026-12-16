"""The registry of the numpy implementation: every operation under the name it
answers to, and the dispatch behind a name or a callable of the caller."""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.driver import aliasing
from numpy_groupies.npg_numpy.ops import (
    argreductions,
    averaging,
    collect,
    cumulative,
    distinct,
    integration,
    order,
    reductions,
    sorting,
)
from numpy_groupies.npg_numpy.ops.collect import apply_callable_per_group
from numpy_groupies.npg_numpy.temporal import build_temporal_ops
from numpy_groupies.registry import (
    Registry,
    Resolved,
    add_nan_forms,
    custom_callable,
    merge_tables,
)
from numpy_groupies.typing import AResult, AScalar

# the families of the functions, in the order of their registration: every
# module names its operations in ``OPS``, and the table of the backend is all
# of them - a family that is not named here does not exist
_FAMILIES = (reductions, argreductions, averaging, order, integration, cumulative, sorting, distinct, collect)

_op_dict: dict[str, Callable[..., AResult]] = add_nan_forms(merge_tables(_FAMILIES, "OPS"))


def _custom_operation(func: Callable[..., AScalar]) -> Resolved:
    """The operation of a callable of the caller's own: the callable is applied
    to every collected group - one operation per caller's callable."""
    callable_ = custom_callable(func)

    def op(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size: int,
        fill_value: AScalar | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Any,
    ) -> npt.NDArray[np.number]:
        return apply_callable_per_group(group_idx, a, size, fill_value, func=callable_, dtype=dtype, **kwargs)

    return Resolved(callable_, op)


# the temporal operations of the backend: one per function for the datetime64
# and timedelta64 input, built like the numeric ones and registered beside them
_temporal_ops = build_temporal_ops(_op_dict)

dispatch = Registry(_op_dict, aliasing, _custom_operation, _temporal_ops)
