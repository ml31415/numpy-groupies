"""The temporal operations of the numpy implementation, one per function, built from the policy of
``numpy_groupies.temporal`` and the operations of the implementation. Mean, median and quantile have exact
tick operations here; every other function is exact on the ticks with its numeric operation.
"""

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.npg_numpy.ops.order import temporal_median, temporal_quantile
from numpy_groupies.npg_numpy.ops.reductions import all_op, any_op
from numpy_groupies.registry import function_names
from numpy_groupies.temporal import NAT_TICK, build_temporal_op
from numpy_groupies.typing import AFillValue, AResult, AValue, RavelOrder


def _call_by_keyword(
    op: Callable[..., AResult],
    group_idx: npt.NDArray[np.integer],
    values: AValue,
    size: int,
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None,
    order: RavelOrder,
    **kwargs: Any,
) -> AResult:
    """Call an operation of this implementation, the arguments after the values by keyword."""
    return op(group_idx, values, size, fill_value=fill_value, dtype=dtype, **kwargs)


def _drop_nat_ticks(
    group_idx: npt.NDArray[np.integer], ticks: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.int64]]:
    """The labels and the ticks of the rows that are no NaT."""
    good = ticks != NAT_TICK
    if good.all():
        return group_idx, ticks
    return group_idx[good], ticks[good]


def _tick_mean(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_value: int = 0,
    dtype: npt.DTypeLike | None = None,
    nan: bool = False,
    **kwargs: Any,
) -> AResult:
    """The mean of the ticks of every group, exact (``exact.exact_integer_group_mean``) and cut towards zero."""
    if nan:
        # the NaT tick is the smallest one - left out, or the sums count it
        group_idx, ticks = _drop_nat_ticks(group_idx, ticks)
    return cast(
        "AResult",
        exact_integer_group_mean(group_idx, ticks, size, int(fill_value), np.dtype(np.int64)),
    )


def _tick_median(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_value: int = 0,
    dtype: npt.DTypeLike | None = None,
    nan: bool = False,
    **kwargs: Any,
) -> AResult:
    """The exact median of the ticks of every group; the nan form drops the NaT ticks first."""
    if nan:
        group_idx, ticks = _drop_nat_ticks(group_idx, ticks)
    return temporal_median(group_idx, ticks, size, int(fill_value))


def _tick_quantile(
    group_idx: npt.NDArray[np.integer],
    ticks: npt.NDArray[np.int64],
    size: int,
    fill_value: int = 0,
    dtype: npt.DTypeLike | None = None,
    q: float = 0.5,
    method: str = "linear",
    **kwargs: Any,
) -> AResult:
    """The exact quantile of the ticks of every group."""
    return temporal_quantile(group_idx, ticks, size, fill_value, q, method)


def _nan_tick_op(op: Callable[..., AResult]) -> Callable[..., AResult]:
    """The nan form of a tick operation: the NaT ticks are left out."""

    def nan_op(*args: Any, **kwargs: Any) -> AResult:
        kwargs["nan"] = True
        return op(*args, **kwargs)

    return nan_op


# the tick operations by function name; the nan forms of mean and median set the nan flag, the policy drops
# the NaT rows of the quantile ones
_TICK_OPS: dict[str, Callable[..., AResult]] = {
    "mean": _tick_mean,
    "nanmean": _nan_tick_op(_tick_mean),
    "median": _tick_median,
    "nanmedian": _nan_tick_op(_tick_median),
    "quantile": _tick_quantile,
    "nanquantile": _tick_quantile,
    "percentile": _tick_quantile,
    "nanpercentile": _tick_quantile,
}


def _resolve_flag_operation(name: str) -> Callable[..., AResult] | None:
    """The operation behind ``"any"`` and ``"all"``, of which the missing-value flags are made; else None."""
    if name == "any":
        return any_op
    if name == "all":
        return all_op
    return None


def build_temporal_ops(op_dict: Mapping[str, Callable[..., AResult]]) -> dict[str, Callable[..., tuple[AResult, Any]]]:
    """The temporal operation of every function, also of the ones the implementation lacks (the temporal policy
    refuses those first).
    """
    ops: dict[str, Callable[..., tuple[AResult, Any]]] = {}
    for name in function_names():
        ops[name] = build_temporal_op(
            name,
            op_dict.get(name),
            tick_op=_TICK_OPS.get(name),
            call=_call_by_keyword,
            resolve=_resolve_flag_operation,
        )
    return ops
