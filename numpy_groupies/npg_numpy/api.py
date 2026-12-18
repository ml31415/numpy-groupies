"""The entry point of the numpy implementation: ``aggregate`` behind the driver
(``driver.aggregate_with``) it shares with the comparison backends of the benchmarks.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.driver import aggregate_with
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.functions import (
    aggregate_common_doc,
)
from numpy_groupies.npg_numpy.dispatching import dispatch
from numpy_groupies.registry import (
    FuncName,
)
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder


def aggregate(
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    func: FuncName | Callable[..., AScalar] = "sum",
    size: int | Sequence[int] | None = None,
    fill_value: AFillValue = DEFAULT_FILL_VALUE,
    order: RavelOrder = "C",
    dtype: npt.DTypeLike | None = None,
    axis: int | None = None,
    out: AResult | None = None,
    skip_negative_idx: bool = False,
    **kwargs: Any,
) -> AResult:
    # a nan or an infinity the arithmetic of a group makes is its answer, and
    # no fault of the call: no implementation warns about it
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return aggregate_with(
            dispatch,
            group_idx,
            a,
            func,
            size=size,
            fill_value=fill_value,
            order=order,
            dtype=dtype,
            axis=axis,
            out=out,
            skip_negative_idx=skip_negative_idx,
            **kwargs,
        )


aggregate.__doc__ = (
    """
    This is the numpy implementation of aggregate.
    """
    + aggregate_common_doc
)
