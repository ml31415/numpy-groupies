"""The temporal policy of the numpy and numba implementations: refusals, NaT handling and fills of dates and durations.

``build_temporal_op`` composes it with the operations of an implementation (numeric, on the int64 ticks, and the
kernel that takes temporal values as they are) into the operation for temporal input.
"""

import enum
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import is_temporal_scalar, is_tick_number, scalar_dtype
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    resolve_fill_value,
    unwrap_scalar_fill,
)
from numpy_groupies.functions import default_fill_values, has_count_result, has_position_result
from numpy_groupies.inputs import check_call_result_fits_memory, position_marker
from numpy_groupies.registry import function_names, refuse_missing_operation
from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder, ValidatedInput
from numpy_groupies.validation import (
    TEMPORAL_FUNCTION_REFUSED,
    VALUES_DTYPE_FUNCTIONS,
    VALUES_SUBJECT,
    check_fill_kind,
    check_scalar_input,
    fill_unit_refusal,
    resolve_result_fill_number,
    temporal_fill_refusal,
    tick_range_refusal,
)

# the tick of NaT - the smallest tick of a group, skipped by the nan forms
NAT_TICK: int = -(2**63)
# the largest tick, which stands in for a NaT that has to lose every comparison
_MAX_TICK: int = 2**63 - 1

# the attoseconds of a tick of each unit; a year and a month of durations are the fixed spans numpy counts
# them as (365.2425 days and a twelfth of it)
_ATTOSECONDS_PER_UNIT: dict[str, int] = {
    "Y": 31_556_952 * 10**18,
    "M": 2_629_746 * 10**18,
    "W": 604_800 * 10**18,
    "D": 86_400 * 10**18,
    "h": 3_600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
# the gregorian calendar repeats after 400 years: as many ticks of a date in years, twelve times as many
# in months, and 146097 days
_CALENDAR_CYCLE_TICKS: dict[str, int] = {"Y": 400, "M": 4800}
_CALENDAR_CYCLE_DAYS = 146_097

# functions whose answer is viewed back into the dtype of the input
TEMPORAL_VALUE_FUNCS = frozenset(
    {
        "min",
        "max",
        "sum",
        "mean",
        "median",
        "quantile",
        "percentile",
        "first",
        "last",
        "sort",
        "topk",
        "mode",
        "cumsum",
        "cummax",
        "cummin",
    }
)
# what numpy refuses for datetime64, plain and nan forms (not the quantile: numpy computes it, numpy/numpy#11620)
TEMPORAL_DATETIME_REJECTED = frozenset(
    {
        "sum",
        "prod",
        "cumsum",
        "cumprod",
        "median",
        "var",
        "std",
        "skew",
        "kurt",
        "trapezoid",
        "sumofsquares",
    }
)
# what numpy refuses for timedelta64
TEMPORAL_TIMEDELTA_REJECTED = frozenset({"prod", "cumprod", "var", "std", "skew", "kurt", "trapezoid", "sumofsquares"})
# kernels that take temporal values as they are (they order values and see NaT as val != val). The
# mean is excluded: a duration sum can wrap int64, the tick mean is exact.
TEMPORAL_NATIVE_FUNCS = frozenset(
    {
        "min",
        "max",
        "nanmin",
        "nanmax",
        "first",
        "last",
        "nanfirst",
        "nanlast",
        "argmin",
        "argmax",
        "nanargmin",
        "nanargmax",
        "len",
        "nanlen",
        "allnan",
        "anynan",
        "array",
        "nunique",
        "nannunique",
        "mode",
        "sum",
        "nansum",
        "cumsum",
        "nancumsum",
        "cummax",
        "cummin",
    }
)
# plain forms whose group a single NaT poisons (a duration sum would wrap in int64)
TEMPORAL_NAT_POISON = frozenset({"sum", "mean", "max", "median", "quantile", "percentile"})
# value functions whose default fill is NaT: those whose default is a nan, and the sort, whose default is a
# placeholder; the others fill with 0 (the epoch, no duration)
TEMPORAL_NAT_FILL = frozenset(
    {name for name in TEMPORAL_VALUE_FUNCS if default_fill_values[name] != default_fill_values[name]} | {"sort"}
)

# the functions answering a position or a count: a date or duration fill names neither
TEMPORAL_POSITION_FUNCS = frozenset(name for name in function_names() if has_position_result(name))
TEMPORAL_COUNT_FUNCS = frozenset(name for name in function_names() if has_count_result(name))
_TEMPORAL_COUNT_OR_POSITION_FUNCS = TEMPORAL_COUNT_FUNCS | TEMPORAL_POSITION_FUNCS


def _is_default_missing_fill(fill_value: Any) -> bool:
    """Whether the fill asks for the function's default missing answer: unnamed, None or nan."""
    return (
        fill_value is None
        or fill_value is DEFAULT_FILL_VALUE
        or (isinstance(fill_value, (float, np.floating)) and fill_value != fill_value)
    )


def check_temporal_fill(fill_value: AFillValue, a_dtype: np.dtype, subject: str = VALUES_SUBJECT) -> None:
    """Refuse a fill that names no date or duration.

    Taken: a same-kind temporal value (any unit), an int64 tick, the default, ``None`` or a nan. A fraction, string or
    sequence is a TypeError; a tick beyond int64 is an OutOfRangeError, an inexact unit a
    LossyConversionError. ``subject`` names what ``a_dtype`` is of in the refusals: the values, or the results
    of a callable.
    """
    if is_temporal_scalar(fill_value):
        check_fill_kind(fill_value, a_dtype, subject)
    if is_tick_number(fill_value):
        # the ticks are int64 and widen for no fill
        resolve_result_fill_number(fill_value, np.int64, requested=True)
        return
    if is_temporal_scalar(fill_value):
        resolve_temporal_value_tick(fill_value, a_dtype, subject)
        return
    if _is_default_missing_fill(fill_value):
        return
    raise temporal_fill_refusal(fill_value, a_dtype)


def check_temporal_function(funcname: str, a_dtype: np.dtype) -> None:
    """Refuse a function numpy computes nothing of for dates (``a_dtype`` of kind ``M``), or for durations, the nan
    form as well. Example: the ``nansum`` of dates is refused, of durations it is taken."""
    base = funcname.removeprefix("nan")
    is_datetime = a_dtype.kind == "M"
    if base in (TEMPORAL_DATETIME_REJECTED if is_datetime else TEMPORAL_TIMEDELTA_REJECTED):
        raise TypeError(
            TEMPORAL_FUNCTION_REFUSED.format(
                func=funcname, dtype=a_dtype.name, base=base, kind="datetime64" if is_datetime else "timedelta64"
            )
        )


def check_temporal_position_fill(func_name: object, fill_value: AFillValue, dtype: npt.DTypeLike | None) -> None:
    """Refuse a fill intp cannot hold for a position or count of temporal values.

    Example: argmax of dates with ``fill_value=2**63`` is an OutOfRangeError.
    """
    if dtype is None and (has_position_result(func_name) or has_count_result(func_name)):
        resolve_result_fill_number(fill_value, np.intp, requested=True)


def resolve_temporal_fill_and_marker(
    funcname: str | Callable[..., AScalar],
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None,
    validated: ValidatedInput,
    size: int | Sequence[int] | npt.NDArray[np.integer] | None,
    axis: int | None,
) -> tuple[AFillValue, AFillValue]:
    """The fill of a validated call of dates or durations, and the fill that marks its absent groups for the
    temporal operation (``inputs.position_marker``), checked before the operation runs: the default fill of a
    position resolved in intp, so that absent groups are marked as for numbers; the fill of a position or a
    count held by intp (``check_temporal_position_fill``); the result, a tick a group, in the memory
    (``inputs.check_call_result_fits_memory``).
    Example: the argmax of dates along an axis takes the default fill ``-1``, which marks its absent groups as
    it is; with ``fill_value=3``, which could be a position, the absent groups are marked with ``-1`` and filled
    with ``3`` once the positions are unraveled.
    """
    if has_position_result(funcname):
        fill_value = resolve_fill_value(funcname, fill_value, np.dtype(np.intp))
    check_temporal_position_fill(funcname, fill_value, dtype)
    check_call_result_fits_memory(validated, size, axis, funcname, scalar_dtype(validated.a).itemsize)
    return fill_value, position_marker(validated, fill_value)


def _count_attoseconds(tick: int, dtype: np.dtype) -> int:
    """The attoseconds a tick of a date or duration dtype stands for, exactly: since the epoch for a date.

    A date in years or months is its first day by the calendar: whole cycles of 400 years, and numpy's
    days of the rest. Example: the tick 13 of ``M8[M]``, February 1971, is the attoseconds of 396 days.
    """
    unit, count = np.datetime_data(dtype)
    ticks = tick * count
    if dtype.kind == "M" and unit in _CALENDAR_CYCLE_TICKS:
        cycles, rest = divmod(ticks, _CALENDAR_CYCLE_TICKS[unit])
        rest_date = np.array(rest, dtype=np.int64).view(f"M8[{unit}]")
        rest_days = int(rest_date.astype("M8[D]").view(np.int64))
        return (cycles * _CALENDAR_CYCLE_DAYS + rest_days) * _ATTOSECONDS_PER_UNIT["D"]
    return ticks * _ATTOSECONDS_PER_UNIT[unit]


def _floor_tick_of_attoseconds(attoseconds: int, dtype: np.dtype) -> int:
    """The last tick of a date or duration dtype that starts no later than ``attoseconds``: the inverse of
    ``_count_attoseconds``, cut towards the earlier tick.

    A date in years or months counts the months of its day: whole cycles of 400 years, and numpy's months
    of the days of the rest. Example: the attoseconds of 396 days and a second among ``M8[M]`` are the
    tick 13, February 1971.
    """
    unit, count = np.datetime_data(dtype)
    if dtype.kind == "M" and unit in _CALENDAR_CYCLE_TICKS:
        cycles, rest_days = divmod(attoseconds // _ATTOSECONDS_PER_UNIT["D"], _CALENDAR_CYCLE_DAYS)
        rest_date = np.array(rest_days, dtype=np.int64).view("M8[D]")
        rest_ticks = int(rest_date.astype(f"M8[{unit}]").view(np.int64))
        return (cycles * _CALENDAR_CYCLE_TICKS[unit] + rest_ticks) // count
    return attoseconds // (_ATTOSECONDS_PER_UNIT[unit] * count)


def resolve_temporal_value_tick(fill_value: Any, a_dtype: np.dtype, subject: str = VALUES_SUBJECT) -> int:
    """The tick of a date or duration in the unit of the values.

    Another unit is read exactly or refused: 5000 ms among seconds is taken, -1500 ms is refused, and a
    tick beyond int64 (``np.timedelta64(2**62, "s")`` among nanoseconds) is refused before that. The
    fill is read in attoseconds, not through numpy's casts, which overflow or wrap near the ends of int64.
    ``subject`` names what ``a_dtype`` is of in the refusal.
    """
    fill = np.asarray(fill_value)
    fill_tick = int(fill.view(np.int64))
    # a NaT, a fill of the generic unit and any fill among values of the generic unit keep their ticks
    if (
        fill.dtype == a_dtype
        or np.datetime_data(fill.dtype)[0] == "generic"
        or fill_value != fill_value
        or np.datetime_data(a_dtype)[0] == "generic"
    ):
        return fill_tick
    attoseconds = _count_attoseconds(fill_tick, fill.dtype)
    tick = _floor_tick_of_attoseconds(attoseconds, a_dtype)
    if not -_MAX_TICK <= tick <= _MAX_TICK:
        raise tick_range_refusal(fill_value)
    if _count_attoseconds(tick, a_dtype) != attoseconds:
        raise fill_unit_refusal(fill_value, a_dtype, subject)
    return tick


def resolve_temporal_fill_tick(fill_value: AFillValue, a_dtype: np.dtype, default_is_nat: bool) -> int:
    """The tick of a fill ``check_temporal_fill`` let through: the missing answer is NaT or 0 as
    ``default_is_nat`` says, an integer is a tick, a date or duration is read in the unit of the values.
    """
    if _is_default_missing_fill(fill_value):
        return NAT_TICK if default_is_nat else 0
    if is_tick_number(fill_value):
        return int(cast("int | np.integer | np.bool_", fill_value))
    return resolve_temporal_value_tick(fill_value, a_dtype)


def resolve_temporal_fill(
    fill_value: AFillValue, a_dtype: np.dtype, default_is_nat: bool, subject: str = VALUES_SUBJECT
) -> np.datetime64 | np.timedelta64:
    """The fill of a result of dates or durations as a scalar of ``a_dtype``, once checked
    (``check_temporal_fill``, ``subject`` names what ``a_dtype`` is of in a refusal): the missing answer is NaT
    or 0 as ``default_is_nat`` says, an integer is a tick, a date or duration is read in the unit of
    ``a_dtype`` (``resolve_temporal_fill_tick``). A callable of the caller whose results are dates or durations
    is filled as ``first`` of them, NaT by default.

    Example: ``np.datetime64(5000, "ms")`` and ``5`` are both the tick 5 of ``M8[s]``; ``1.5`` is a TypeError.
    """
    check_temporal_fill(fill_value, a_dtype, subject)
    tick = resolve_temporal_fill_tick(fill_value, a_dtype, default_is_nat)
    return cast("np.datetime64 | np.timedelta64", np.asarray(tick, dtype=np.int64).view(a_dtype)[()])


def _groups_holding(
    group_idx: npt.NDArray[np.integer], mask: npt.NDArray[np.bool_], size: int
) -> npt.NDArray[np.bool_]:
    """Mask of the groups holding at least one true value of ``mask``."""
    positions = np.flatnonzero(mask)
    return np.bincount(group_idx[positions], minlength=size) > 0


def _rank_within_groups(labels: npt.NDArray[np.integer], counts: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
    """The rank of every entry among the entries of its label, in input order; ``counts`` is ``np.bincount(labels)``."""
    starts = np.zeros(counts.size, dtype=np.intp)
    np.cumsum(counts[:-1], out=starts[1:])
    order = np.argsort(labels, kind="stable")
    ranks = np.empty(labels.size, dtype=np.intp)
    ranks[order] = np.arange(labels.size, dtype=np.intp) - starts[labels[order]]
    return ranks


def _restore_sorted_nat(
    ret: npt.NDArray[Any],
    group_idx: npt.NDArray[np.integer],
    nat: npt.NDArray[np.bool_],
    size: int,
    reverse: bool,
) -> None:
    """Turn the largest ticks that stood in for NaT in a sorted answer back into NaT.

    A group may hold that tick as a value too: as many are turned back as the group had NaT, the last ones
    of the group (the first ones where the sort is reversed).
    """
    # (a skipped row of a negative label is in no group, whatever it holds)
    positions = np.flatnonzero((ret == _MAX_TICK) & (group_idx >= 0))
    labels = group_idx[positions]
    n_nat = np.bincount(group_idx[nat], minlength=size)
    n_largest = np.bincount(labels, minlength=size)
    ranks = _rank_within_groups(labels, n_largest)
    stood_in = ranks < n_nat[labels] if reverse else ranks >= (n_largest - n_nat)[labels]
    ret[positions[stood_in]] = NAT_TICK


def _per_group_running_mask(
    group_idx: npt.NDArray[np.integer], nat: npt.NDArray[np.bool_], size: int
) -> npt.NDArray[np.bool_]:
    """Mask of the positions from the first NaT of their group on."""
    ranks = _rank_within_groups(group_idx, np.bincount(group_idx, minlength=size))
    # the rank of the first NaT of each group
    unranked = np.iinfo(np.intp).max
    first_nat = np.full(size, unranked, dtype=np.intp)
    np.minimum.at(first_nat, group_idx, np.where(nat, ranks, unranked))
    return cast("npt.NDArray[np.bool_]", ranks >= first_nat[group_idx])


# policy of one function, decided when the operation is built


class _NatPatch(enum.Enum):
    """What a NaT of the values does to the answer of a kernel on the ticks."""

    ARG = enum.auto()  # its group has no extreme to name and answers the fill
    POISON = enum.auto()  # its group answers NaT
    SORT = enum.auto()  # it sorts last
    RUNNING = enum.auto()  # it carries to the end of its group
    SKIP_RUNNING = enum.auto()  # it is left out; the rows before the first value hold the fill


@dataclass(frozen=True)
class _Policy:
    """The temporal policy of one function: its plain form, its operations, its refusals, fill and NaT patch."""

    funcname: str
    base: str  # the name of the plain form
    op: Callable[..., AResult]
    tick_op: Callable[..., AResult]  # the operation on the int64 ticks
    flag_op: Callable[..., AResult]  # the operation behind allnan and anynan
    call: Callable[..., AResult]  # how an operation of the implementation is called
    is_native: bool  # the kernel takes temporal values as they are
    drops_nat: bool
    swaps_nat: bool  # nan-argreductions stand NaT rows in as a sentinel
    flag: str | None  # the question the function asks, if any
    patch: _NatPatch | None
    value_result: bool
    fill_is_nat: bool
    is_array: bool  # the function collects the values of its groups


def build_temporal_op(
    funcname: str,
    op: Callable[..., AResult],
    call: Callable[..., AResult],
    tick_op: Callable[..., AResult] | None = None,
    native: bool = False,
    resolve: Callable[[str], Callable[..., AResult] | None] | None = None,
    tick_handles_nat: bool = False,
) -> Callable[..., tuple[AResult, AFillValue]]:
    """The operation of ``funcname`` for temporal input.

    ``op``: the operation of the implementation on the values. ``call``: how the implementation calls its operations,
    ``call(op, group_idx, values, size, fill_value, dtype, order, **kwargs)`` on flat values.
    ``tick_op``: the operation on the int64 ticks for mean, median and quantiles. ``native``: the kernel
    takes temporal values as they are. ``resolve``: the operation of the implementation behind ``"any"``/``"all"``, for
    the missing-value flags. ``tick_handles_nat``: ``tick_op`` applies the NaT policy itself, so no row is
    dropped and no answer patched.
    """
    base = funcname.removeprefix("nan")
    is_nan = funcname.startswith("nan")
    is_native = native and base in TEMPORAL_NATIVE_FUNCS
    # nan-argreductions keep every row (they answer input positions): NaT stands in as a skipped tick
    swaps_nat = is_nan and base in ("argmin", "argmax")
    # nan forms drop the NaT rows, except where the tick op skips NaT itself (mean, the numba median) and
    # the running forms, which keep every row; topk and mode drop them too
    handles_nat = tick_handles_nat and tick_op is not None
    drops_nat = (
        False
        if handles_nat
        else (
            (
                is_nan
                and base not in ("cumsum", "cummax", "cummin", "mean")
                and not (base == "median" and tick_op is not None)
            )
            or base in ("topk", "mode")
        )
    )
    # the patches of the answers on the ticks: the plain argmin/argmax answer the fill for a group with
    # a NaT (numpy names the first NaT, numpy/numpy#14717); the sort puts NaT last (numpy/numpy#12629)
    if base in ("argmin", "argmax") and not is_nan:
        patch = _NatPatch.ARG
    elif base in TEMPORAL_NAT_POISON and not is_nan and not handles_nat:
        patch = _NatPatch.POISON
    elif base == "sort":
        patch = _NatPatch.SORT
    elif base in ("cummax", "cummin") and is_nan:
        patch = _NatPatch.SKIP_RUNNING
    elif base in ("cumsum", "cummax", "cummin"):
        patch = _NatPatch.RUNNING
    else:
        patch = None
    flag = base if base in ("all", "any", "allnan", "anynan") else None
    flag_op: Callable[..., AResult] | None = None
    if flag in ("allnan", "anynan") and resolve is not None:
        flag_op = resolve("any" if flag == "anynan" else "all")
    policy = _Policy(
        funcname=funcname,
        base=base,
        op=op,
        tick_op=tick_op if tick_op is not None else refuse_missing_operation,
        flag_op=flag_op if flag_op is not None else refuse_missing_operation,
        call=call,
        is_native=is_native,
        drops_nat=drops_nat,
        swaps_nat=swaps_nat,
        flag=flag,
        patch=patch,
        value_result=base in TEMPORAL_VALUE_FUNCS,
        fill_is_nat=base in TEMPORAL_NAT_FILL,
        is_array=base == "array",
    )

    def temporal_op(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        dtype: npt.DTypeLike | None = None,
        order: RavelOrder = "C",
        **kwargs: Any,
    ) -> tuple[AResult, AFillValue]:
        return _temporal_aggregation(policy, group_idx, a, size, fill_value, dtype, kwargs, order)

    temporal_op.__name__ = f"temporal_{funcname}"
    temporal_op.__qualname__ = f"temporal_{funcname}"
    temporal_op.__doc__ = f"The {funcname} of every group of temporal values, in the unit of the input."
    return temporal_op


@dataclass
class _Patches:
    """The masks of the NaT patches, gathered before the kernel is asked and applied after."""

    nat_groups: npt.NDArray[np.bool_] | None = None  # groups a NaT poisons
    running_nat: npt.NDArray[np.bool_] | None = None  # from first NaT on
    leading_nat: npt.NDArray[np.bool_] | None = None  # before the first value that is no NaT
    sort_nat: npt.NDArray[np.bool_] | None = None  # rows the largest tick stood in for while sorting


@dataclass
class _Context:
    """The state of one temporal call."""

    policy: _Policy
    group_idx: npt.NDArray[np.integer]
    values: npt.NDArray[Any]
    a_dtype: np.dtype
    size: int
    fill_value: AFillValue
    # the dtype asked for a position or count (an answer of values keeps theirs)
    user_dtype: np.dtype | None
    kwargs: dict[str, Any]
    order: RavelOrder
    # the operations of the implementation skip the rows of a negative label
    skip_negative_idx: bool
    # the rows of a label that is not negative, where some are skipped (the NaT patches read it)
    in_group: npt.NDArray[np.bool_] | None = None
    ticks: npt.NDArray[np.int64] = field(init=False)  # the int64 the kernels work on
    empty_groups: npt.NDArray[np.bool_] | None = None  # groups that answer the fill value
    patches: _Patches = field(default_factory=_Patches)

    def __post_init__(self) -> None:
        self.ticks = self.values.view(np.int64)

    @cached_property
    def fill_tick(self) -> int:
        """The tick of the fill of an answer of values, read once."""
        return resolve_temporal_fill_tick(self.fill_value, self.a_dtype, self.policy.fill_is_nat)

    def in_groups(self, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """The rows of a mask that are in a group."""
        return mask if self.in_group is None else mask & self.in_group

    def grouped(self, rows: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """The entries of the rows that are in a group: the labels, the ticks, a mask."""
        return rows if self.in_group is None else rows[self.in_group]

    def call(
        self,
        op: Callable[..., AResult],
        values: AValue,
        fill_value: AFillValue,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Any,
    ) -> AResult:
        """Call an operation of the implementation; it skips the rows of a negative label itself."""
        if self.skip_negative_idx:
            kwargs["skip_negative_idx"] = True
        return self.policy.call(
            op,
            self.group_idx,
            values,
            self.size,
            fill_value,
            dtype,
            self.order,
            **kwargs,
        )


def _resolve_position_or_count(policy: _Policy) -> str | None:
    """``"position"`` or ``"count"`` for the functions answering where or how many, else None.

    The flags are not named: their fill has to be a bool and says so itself.
    """
    if policy.base in TEMPORAL_POSITION_FUNCS:
        return "position"
    if policy.base in TEMPORAL_COUNT_FUNCS:
        return "count"
    return None


def _native_fill_value(ctx: _Context) -> Any:
    """The fill of a native kernel: a number, flag or object for positions, counts, flags and arrays; the fill
    tick in the unit of the values otherwise.
    """
    policy = ctx.policy
    base = policy.base
    if base in _TEMPORAL_COUNT_OR_POSITION_FUNCS:
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.int64))
    if base in ("allnan", "anynan"):
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.bool_))
    if base == "array":
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(object))
    return _view_tick_as_value(ctx.fill_tick, ctx.a_dtype)


@lru_cache(maxsize=256)
def _view_tick_as_value(tick: int, a_dtype: np.dtype) -> np.datetime64 | np.timedelta64:
    """The tick as a value of ``a_dtype``, one object per tick and dtype: an implementation may memoize by the
    fill, and a NaT, unequal to itself, is found there as the same object only (as the one ``np.nan``)."""
    return cast("np.datetime64 | np.timedelta64", np.asarray(tick, dtype=np.int64).view(a_dtype)[()])


def _swap_nat_rows(ctx: _Context) -> None:
    """Replace the NaT rows of the nan-argreductions by the tick the reduction skips; groups of only NaT
    keep the fill.

    Every row is in a group here: an implementation that skips rows in its kernels answers the
    argreductions natively.
    """
    nat = np.isnat(ctx.values)
    skip = _MAX_TICK if ctx.policy.base == "argmin" else NAT_TICK + 1
    ctx.values = np.where(nat, np.int64(skip), ctx.values.view(np.int64)).view(ctx.a_dtype)
    only_nat = _groups_holding(ctx.group_idx, nat, ctx.size)
    counts = np.bincount(ctx.group_idx, minlength=ctx.size)
    only_nat &= counts == np.bincount(ctx.group_idx, weights=nat, minlength=ctx.size)
    ctx.empty_groups = only_nat


def _drop_nat_rows(ctx: _Context) -> None:
    """Drop the NaT rows the nan forms, topk and mode leave out."""
    nat = np.isnat(ctx.values)
    if not nat.any():
        return
    good = ~nat
    ctx.values = ctx.values[good]
    ctx.group_idx = ctx.group_idx[good]
    if ctx.in_group is not None:
        ctx.in_group = ctx.in_group[good]


def _flag_result(ctx: _Context) -> tuple[AResult, AFillValue]:
    """The answer of the flag functions.

    A temporal value is true where its tick is not zero (NaT is true, as numpy reads it); ``allnan`` and
    ``anynan`` are ``all`` and ``any`` of the NaT mask.
    """
    policy = ctx.policy
    if policy.flag in ("all", "any"):
        truth: npt.NDArray[np.bool_] = ctx.values.view(np.int64) != 0
        ret = ctx.call(
            policy.op,
            truth,
            resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.bool_)),
            **ctx.kwargs,
        )
        return ret, ctx.fill_value
    ret = ctx.call(
        policy.flag_op,
        np.isnat(ctx.values),
        resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.bool_)),
        **ctx.kwargs,
    )
    return ret, ctx.fill_value


def _nan_patches(ctx: _Context) -> None:
    """Gather the patches the NaT of the values puts on the kernel answers."""
    policy = ctx.policy
    patches = ctx.patches
    if policy.patch is None:
        return
    nat = np.isnat(ctx.values)
    if not nat.any():
        return
    if policy.patch is _NatPatch.ARG:
        # every row is in a group, as in _swap_nat_rows
        ctx.empty_groups = _groups_holding(ctx.group_idx, nat, ctx.size)
        return
    if policy.patch is _NatPatch.POISON:
        patches.nat_groups = _groups_holding(ctx.group_idx, ctx.in_groups(nat), ctx.size)
        return
    if policy.patch is _NatPatch.SORT:
        # the largest tick stands in for NaT through the sort
        ctx.ticks = np.where(nat, _MAX_TICK, ctx.ticks)
        patches.sort_nat = ctx.in_groups(nat)
        return
    if policy.patch is _NatPatch.SKIP_RUNNING:
        # NaT stands in as the tick that loses every comparison
        if policy.base == "cummin":
            ctx.ticks = np.where(nat, _MAX_TICK, ctx.ticks)
        if ctx.in_group is None:
            patches.leading_nat = ~_per_group_running_mask(ctx.group_idx, ~nat, ctx.size)
        else:
            patches.leading_nat = np.zeros_like(nat)
            patches.leading_nat[ctx.in_group] = ~_per_group_running_mask(
                ctx.grouped(ctx.group_idx), ctx.grouped(~nat), ctx.size
            )
        return
    if ctx.in_group is None:
        patches.running_nat = _per_group_running_mask(ctx.group_idx, nat, ctx.size)
    else:
        patches.running_nat = np.zeros_like(nat)
        patches.running_nat[ctx.in_group] = _per_group_running_mask(
            ctx.grouped(ctx.group_idx), ctx.grouped(nat), ctx.size
        )


class _TickResult(NamedTuple):
    """The result computed on the int64 ticks ahead of the kernel; ``ticks`` is None where the kernel computes it."""

    ticks: npt.NDArray[Any] | None
    is_temporal: bool


def _compute_tick_result(ctx: _Context, **kwargs: Any) -> _TickResult:
    """The answer of the implementation's tick operation, a tick again, exact for every span of the ticks.

    The plain numba kernels poison the group of a NaT themselves, the nan ones leave it out.
    """
    policy = ctx.policy
    computed = ctx.call(policy.tick_op, ctx.ticks, ctx.fill_tick, dtype=np.dtype(np.int64), **kwargs)
    return _TickResult(cast("npt.NDArray[Any]", computed), is_temporal=True)


def _quantile_result(ctx: _Context) -> _TickResult:
    """The quantile of the ticks of every group, with the method of ``np.quantile``."""
    policy = ctx.policy
    fraction = ctx.kwargs.get("q", 50.0 if policy.base == "percentile" else 0.5)
    if policy.base == "percentile":
        fraction = fraction / 100.0
    return _compute_tick_result(ctx, q=fraction, method=ctx.kwargs.get("method", "linear"))


def _ticks_result(ctx: _Context) -> _TickResult:
    """The tick answer of mean, median and quantiles; no answer for every other function."""
    policy = ctx.policy
    if policy.base in ("mean", "median"):
        return _compute_tick_result(ctx, **ctx.kwargs)
    if policy.base in ("quantile", "percentile"):
        return _quantile_result(ctx)
    return _TickResult(None, is_temporal=policy.value_result)


def _array_result(ctx: _Context) -> tuple[AResult, AFillValue]:
    """The values of every group, in the dtype of the input."""
    policy = ctx.policy
    empty = resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(object))
    ret = ctx.call(policy.op, ctx.ticks, empty, **ctx.kwargs)
    groups = ret if isinstance(ret, np.ndarray) else np.asarray(ret, dtype=object)
    # filled one by one: np.array would stack groups of one length into a matrix
    result = np.empty(len(groups), dtype=object)
    for index, one in enumerate(groups):
        result[index] = one.view(ctx.a_dtype) if isinstance(one, np.ndarray) and one.ndim == 1 else one
    return cast("AResult", result), ctx.fill_value


def _kernel_result(ctx: _Context, computed: npt.NDArray[Any] | None, value_result: bool) -> AResult:
    """The kernel answer: values in ticks with the fill tick; positions and counts in their own dtype and fill."""
    policy = ctx.policy
    if computed is not None:
        return computed
    if value_result:
        if policy.funcname in VALUES_DTYPE_FUNCTIONS:
            # sort and topk take no dtype
            return ctx.call(policy.op, ctx.ticks, ctx.fill_tick, **ctx.kwargs)
        return ctx.call(policy.op, ctx.ticks, ctx.fill_tick, dtype=np.dtype(np.int64), **ctx.kwargs)
    # a bool fill is the integer it is and turns no position into a bool
    out_dtype = ctx.user_dtype if ctx.user_dtype is not None else np.dtype(np.intp)
    return ctx.call(
        policy.op,
        ctx.ticks,
        resolve_fill_value(policy.funcname, ctx.fill_value, out_dtype),
        dtype=out_dtype,
        **ctx.kwargs,
    )


def _patch_result(ctx: _Context, ret: AResult) -> AResult:
    """The kernel answer with the NaT patches applied."""
    patches = ctx.patches
    ret = np.asarray(ret)
    if patches.running_nat is not None:
        ret[patches.running_nat] = NAT_TICK
    if patches.leading_nat is not None:
        ret[patches.leading_nat] = ctx.fill_tick
    if patches.sort_nat is not None:
        _restore_sorted_nat(ret, ctx.group_idx, patches.sort_nat, ctx.size, bool(ctx.kwargs.get("reverse", False)))
    if patches.nat_groups is not None:
        ret[patches.nat_groups] = NAT_TICK
    if ctx.empty_groups is not None:
        empty_fill = resolve_fill_value(ctx.policy.funcname, ctx.fill_value, np.dtype(np.int64))
        ret[ctx.empty_groups] = cast("int | np.integer | np.bool_", empty_fill)
    return ret


def _temporal_aggregation(
    policy: _Policy,
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    size: int,
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None,
    kwargs: dict[str, Any],
    order: RavelOrder = "C",
) -> tuple[AResult, AFillValue]:
    """The answer of a temporal aggregation and the fill it used.

    Plain reductions carry NaT, nan forms skip it; mean, median and quantiles are exact on the ticks; an
    answer of values is in the unit of the input.
    """
    # the temporal operation asks the operations of the implementation to skip the rows of a negative label
    kwargs = dict(kwargs)
    skip_negative_idx = bool(kwargs.pop("skip_negative_idx", False))
    if policy.value_result:
        fill_value = unwrap_scalar_fill(fill_value)
    values = np.asarray(a)
    if values.ndim == 0:
        check_scalar_input(policy.funcname)
        values = np.full(len(group_idx), values)
    is_position_or_count = _resolve_position_or_count(policy) is not None
    ctx = _Context(
        policy=policy,
        group_idx=group_idx,
        values=values,
        a_dtype=values.dtype,
        size=size,
        fill_value=fill_value,
        user_dtype=np.dtype(dtype) if dtype is not None and is_position_or_count else None,
        kwargs=kwargs,
        order=order,
        skip_negative_idx=skip_negative_idx,
    )
    check_temporal_function(policy.funcname, ctx.a_dtype)
    if policy.value_result:
        check_temporal_fill(fill_value, ctx.a_dtype)

    # a position or count, or a date or duration fill: the native kernel answers (numpy counts a
    # timedelta64 among the integers, so the temporal scalars are asked first); a plain integer fill
    # names a tick, so the ticks answer it
    if policy.is_native and (is_position_or_count or not is_tick_number(fill_value)):
        fill = _native_fill_value(ctx)
        ret = ctx.call(policy.op, ctx.values, fill, ctx.user_dtype, **kwargs)
        return ret, fill_value
    # the mask of the skipped rows, built after the native kernels, which skip them in their loop
    if skip_negative_idx:
        in_group = np.asarray(group_idx) >= 0
        if not in_group.all():
            ctx.in_group = in_group

    if policy.swaps_nat:
        _swap_nat_rows(ctx)
    elif policy.drops_nat:
        _drop_nat_rows(ctx)
    # the ticks after the nan forms dropped their NaT rows
    ctx.ticks = ctx.values.view(np.int64)

    if policy.flag is not None:
        return _flag_result(ctx)

    _nan_patches(ctx)

    computed = _ticks_result(ctx)

    if policy.is_array:
        return _array_result(ctx)

    ret = _kernel_result(ctx, computed.ticks, computed.is_temporal)

    ret = _patch_result(ctx, ret)

    if computed.is_temporal:
        # the fill tick as a value of the input: what a skipped row holds (``inputs.restore_skipped_rows``)
        fill_in_result = cast("AFillValue", np.asarray(ctx.fill_tick, dtype=np.int64).view(ctx.a_dtype)[()])
        return np.asarray(ret).view(ctx.a_dtype), fill_in_result
    return ret, fill_value
