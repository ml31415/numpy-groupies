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
from numpy_groupies.validation import is_beyond_float_range

# the families of the functions, in the order of their registration
_FAMILIES = (reductions, argreductions, averaging, order, integration, cumulative, sorting, distinct, collect)

_op_dict: dict[str, Callable[..., AResult]] = add_nan_forms(merge_tables(_FAMILIES, "OPS"))


def _custom_operation(func: Callable[..., AScalar]) -> Resolved:
    """The operation of a callable of the caller's own: applied to every collected group."""
    callable_ = custom_callable(func)

    def op(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        size: int,
        fill_value: AScalar | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Any,
    ) -> npt.NDArray[np.number]:
        ret = apply_callable_per_group(group_idx, a, size, fill_value, func=callable_, dtype=dtype, **kwargs)
        # float16 values answer float16 where no dtype was asked for, as the named functions and the
        # numba implementation do - unless the fill is beyond the range of float16
        if dtype is None and a.dtype == np.float16 and not is_beyond_float_range(fill_value, np.float16):
            with np.errstate(over="ignore"):
                return ret.astype(np.float16)
        return ret

    return Resolved(callable_, op)


_temporal_ops = build_temporal_ops(_op_dict)

dispatch = Registry(_op_dict, aliasing, _custom_operation, _temporal_ops)
