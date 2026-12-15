"""The temporal policy of the numpy based backends.

The functions a temporal dtype refuses (the ones numpy refuses itself),
the functions whose kernels take the values as they are, the NaT handling
of plain and nan reductions, and the fills of the answers.

``build_temporal_op`` composes the policy of this module with the kernels
of a backend: it takes the backend operation, its operation on the int64
ticks, and the kernel that takes temporal values as they are, and returns
the operation for temporal input. Nothing here reaches into a backend, so
both backends reach into this module.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import TEMPORAL_KINDS, is_temporal_scalar, is_tick_number
from numpy_groupies.exact import exact_integer_group_mean
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    resolve_fill_value,
)
from numpy_groupies.functions import answers_count, answers_position
from numpy_groupies.registry import function_names, missing_impl_error
from numpy_groupies.typing import AFillValue, AResult, AValue, RavelOrder
from numpy_groupies.validation import (
    FILL_NOT_A_TEMPORAL_VALUE,
    FILL_TEMPORAL_NAMES_NO_ANSWER,
    FILL_WORDS,
    KIND_WORDS,
    TEMPORAL_FUNCTION_REFUSED,
    VALUES_DTYPE_FUNCTIONS,
    check_fill_of_result,
    check_scalar_input,
    fill_kind_refusal,
    resolve_fill_kind,
)

# ---------------------------------------------------------------------------
# datetime64 and timedelta64 support
#
# NaT is the int64 tick ``-2**63``, so every tick-kernel result is a tick
# again and is viewed back into the dtype of the input.  The policy follows
# numpy: plain reductions propagate NaT, nan variants skip it; what numpy
# refuses, we refuse (numpy raises itself).  numpy does compute the quantile
# and percentile of a datetime64 (numpy/numpy#11620, closed with
# numpy/numpy#11627), and so do we - not the median, since it would need to
# add two middles.  The unit of the input is the unit of the answer; NaT is
# the fill value.

# the tick of NaT - the smallest tick of a group, skipped by the nan forms
NAT_TICK: int = -(2**63)

# functions whose result is viewed back into the dtype of the input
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
# what numpy refuses for datetime64 - plain and nan variants alike (the
# quantile and percentile are not among them: numpy computes them)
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
# functions whose kernel takes temporal values as they are: compiled code
# orders the values and ``val != val`` detects NaT like a nan, so the kernel
# finds NaT, its position and empty groups on its own, in one pass.  The sum
# and cumsum of durations join in: duration addition is compiled and
# propagates NaT like numpy.  The mean stays out: the sum of the durations of
# a group would wrap in int64 where the ticks of the tick mean stay exact.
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
# plain variants poison their whole group with a single NaT.  The sum of
# durations joins in: the ticks would wrap around in the int64 accumulation.
TEMPORAL_NAT_POISON = frozenset({"sum", "mean", "max", "median", "quantile", "percentile"})
# value functions whose default fill is NaT; the zero-filling ones fill with
# 0 (the epoch, or no duration)
TEMPORAL_NAT_FILL = frozenset(
    # (the sort fills no group - only the row of a skipped negative label)
    {"min", "max", "mean", "median", "quantile", "percentile", "first", "last", "topk", "mode", "sort"}
)

# the functions that answer a position in the group - a date and a duration
# names none of them
TEMPORAL_POSITION_FUNCS = frozenset(name for name in function_names() if answers_position(name))
# the functions that answer a count of the group - the same answer no date and
# no duration names
TEMPORAL_COUNT_FUNCS = frozenset(name for name in function_names() if answers_count(name))


def _refuse_other_kind(fill_value: Any, a_dtype: np.dtype) -> TypeError:
    """The complaint about a fill of the other temporal kind.

    A conversion across the kinds re-reads the ticks: five seconds become the
    fifth of January 1970.  That neither fills a group nor converts a value, so
    the mix is refused before either of the two is attempted - the kernels of
    the numba backend refuse it the same way (``check_temporal_fill`` in
    ``tick_fill`` and ``temporal_fill_scalar``).
    """
    return fill_kind_refusal(f"fill_value {fill_value!r}", fill_value.dtype.kind, a_dtype)


def _is_missing_answer(fill_value: Any) -> bool:
    """Whether the caller asked for the answer this function gives when it has
    none: the missing value it was built to fill with, left unnamed or spelled
    as a nan.
    """
    return (
        fill_value is None
        or fill_value is DEFAULT_FILL_VALUE
        or isinstance(fill_value, (float, np.floating))
        and fill_value != fill_value
    )


def _check_fill_kind(fill_value: Any, a_dtype: np.dtype) -> None:
    """Refuse a fill of the other temporal kind before it is read as anything."""
    if is_temporal_scalar(fill_value) and fill_value.dtype.kind != a_dtype.kind:
        raise _refuse_other_kind(fill_value, a_dtype)


def unwrap_scalar_fill(fill_value: AFillValue) -> AFillValue:
    """The fill a 0-d array holds, as the scalar it is: numpy reads the one as
    the other, and the questions of a temporal fill are asked of scalars -
    ``np.array(5)`` names the tick 5 like ``5``, ``np.array(2.5)`` is a float."""
    if isinstance(fill_value, np.ndarray) and fill_value.ndim == 0:
        return cast("AFillValue", fill_value[()])
    return fill_value


def check_temporal_fill(fill_value: AFillValue, a_dtype: np.dtype) -> None:
    """Refuse a fill of an answer of dates or durations that names none of them.

    A date or a duration of the same kind is one, in any unit; a plain integer
    names a tick of the unit of the values, one an int64 holds; the missing
    answer - unnamed, or a nan - is the default of the function.  Anything
    else, a fraction of a tick (``2.5``), a string or a sequence, is refused
    once and before any stage, with the ``TypeError`` of a fill of the wrong
    type: numpy would refuse it in words of its own or cut the fraction off,
    depending on the stage that reads it first.  A fill of the other kind is
    refused in the words of the kinds, a tick beyond int64 as out of its
    range.
    """
    _check_fill_kind(fill_value, a_dtype)
    if is_tick_number(fill_value):
        # the ticks are int64 and widen for no fill: a tick beyond them is
        # out of their range, in every backend and every function
        check_fill_of_result(fill_value, np.int64, requested=True)
        return
    if is_temporal_scalar(fill_value) or _is_missing_answer(fill_value):
        return
    fill_kind = resolve_fill_kind(fill_value)
    if fill_kind is not None:
        fill_word = FILL_WORDS.get(fill_kind, "a value")
    else:
        # no scalar: a sequence or an array names a value per place, and no
        # place of the answer
        fill_word = "a sequence" if hasattr(fill_value, "__len__") else "a value"
    raise TypeError(
        FILL_NOT_A_TEMPORAL_VALUE.format(
            fill=fill_value,
            fill_word=fill_word,
            value_word=KIND_WORDS[a_dtype.kind],
            dtype=a_dtype.name,
        )
    )


def resolve_temporal_fill_tick(fill_value: AFillValue, a_dtype: np.dtype, default_is_nat: bool) -> int:
    """The tick of a fill that ``check_temporal_fill`` let through: the missing
    answer is NaT where the function fills with NaT and the zero of the unit
    where it fills with zero, a plain integer is a tick of the unit of the
    input, and a date or a duration of the caller is read in that unit.
    """
    if _is_missing_answer(fill_value):
        return NAT_TICK if default_is_nat else 0
    if is_tick_number(fill_value):
        return int(cast("int | np.integer | np.bool_", fill_value))
    # a date or a duration of the same kind: the unit of the input is the unit
    # of the fill value
    return int(np.asarray(fill_value).astype(a_dtype).view(np.int64))


def _groups_holding(
    group_idx: npt.NDArray[np.integer], mask: npt.NDArray[np.bool_], size: int
) -> npt.NDArray[np.bool_]:
    """Which groups hold at least one true value of ``mask``, as a mask over
    the groups.

    Groups are counted rather than picked out: picking them out copies the
    labels (~2ms per million values vs ~0.2ms), and ``np.unique`` would sort
    on top of that.
    """
    positions = np.flatnonzero(mask)
    return np.bincount(group_idx[positions], minlength=size) > 0


def _restore_sorted_nat(
    ret: npt.NDArray[Any],
    group_idx: npt.NDArray[np.integer],
    nat: npt.NDArray[np.bool_],
    size: int,
    reverse: bool,
) -> None:
    """Turn the ticks that stood in for the NaT of a sorted answer back into NaT.

    The largest tick stood in, and a group may hold that very tick as a value
    of its own: as many of them are turned back as the group had NaT, and no
    more.  The answer of a group is in the order of the sort, so they are the
    last of its largest ticks - the first, where the sort is reversed.
    """
    # (a skipped row of a negative label is in no group, whatever it holds)
    positions = np.flatnonzero((ret == np.iinfo(np.int64).max) & (group_idx >= 0))
    labels = group_idx[positions]
    n_nat = np.bincount(group_idx[nat], minlength=size)
    n_largest = np.bincount(labels, minlength=size)
    # the rank of every largest tick among the ones of its group
    order = np.argsort(labels, kind="stable")
    starts = np.zeros(size, dtype=np.intp)
    np.cumsum(n_largest[:-1], out=starts[1:])
    ranks = np.empty(positions.size, dtype=np.intp)
    ranks[order] = np.arange(positions.size, dtype=np.intp) - starts[labels[order]]
    stood_in = ranks < n_nat[labels] if reverse else ranks >= (n_largest - n_nat)[labels]
    ret[positions[stood_in]] = NAT_TICK


def _per_group_running_mask(group_idx: npt.NDArray[np.integer], nat: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """The positions from the first NaT of their group on.

    Groups are interleaved in the input, so a mask over the whole input
    would poison following groups too; positions are ranked inside their
    group and masked from the rank of the first NaT on.
    """
    n = nat.size
    counts = np.bincount(group_idx)
    starts = np.zeros(counts.size, dtype=np.intp)
    np.cumsum(counts[:-1], out=starts[1:])
    # the rank of every position inside its group
    order = np.argsort(group_idx, kind="stable")
    ranks = np.empty(n, dtype=np.intp)
    ranks[order] = np.arange(n, dtype=np.intp) - starts[group_idx[order]]
    # the rank of the first NaT of each group
    unranked = np.iinfo(np.intp).max
    first_nat = np.full(counts.size, unranked, dtype=np.intp)
    np.minimum.at(first_nat, group_idx, np.where(nat, ranks, unranked))
    return cast("npt.NDArray[np.bool_]", ranks >= first_nat[group_idx])


# ---------------------------------------------------------------------------
# the way a backend calls its operations
#
# A backend states how its operations are called:
#
#     call(op, group_idx, values, size, fill_value, dtype, order, **kwargs)
#
# The values are flat: a call along an axis is flattened by the backend before
# it reaches the engine, and shaped after.
#
# There is no default: a backend that does not say how it calls its
# operations does not get any.


# ---------------------------------------------------------------------------
# the policy of one function
#
# The policy decisions are the same for every call of a function; they are
# taken when the operation is built, so the call itself holds no questions
# about the function it answers.


@dataclass(frozen=True)
class _Policy:
    """What the policy of one function says about temporal input."""

    funcname: str
    base: str  # the name of the plain form
    op: Callable[..., AResult]
    tick_op: Callable[..., AResult] | None  # the operation on the int64 ticks
    flag_op: Callable[..., AResult]
    call: Callable[..., AResult]  # how a backend operation is called
    rejects_datetime: bool
    rejects_timedelta: bool
    is_native: bool  # the kernel takes temporal values as they are
    drops_nat: bool
    swaps_nat: bool  # nan-argreductions stand NaT rows in as a sentinel
    flag: str | None  # the question the function asks, if any
    patch: str | None  # what the NaT does to the answer of the kernel
    value_result: bool
    fill_is_nat: bool
    is_array: bool  # the function collects the values of its groups


def _missing_operation(funcname: str) -> Callable[..., AResult]:
    """The operation of a function the backend does not implement.

    The temporal policy refuses some functions before they are answered at
    all, so the refusal comes first and only then the missing-operation
    complaint.
    """

    def missing(*args: Any, **kwargs: Any) -> AResult:
        raise missing_impl_error(funcname)

    return missing


def build_temporal_op(
    funcname: str,
    op: Callable[..., AResult] | None,
    call: Callable[..., AResult],
    tick_op: Callable[..., AResult] | None = None,
    native: bool = False,
    resolve: Callable[[str], Callable[..., AResult] | None] | None = None,
    tick_handles_nat: bool = False,
) -> Callable[..., tuple[AResult, AFillValue]]:
    """The operation of one function for temporal input.

    ``op`` answers the numeric values; ``tick_op`` is the backend operation
    on the int64 ticks, for the functions whose numeric kernel is not exact
    on the ticks (mean, median, quantile).  ``native`` says the kernel takes
    temporal values as they are (the numba compiled kernels order them and
    find their NaT on their own); a backend without such a kernel says no
    and everything is answered on the ticks.

    ``call`` is how the backend operations are called - each backend states
    its own convention.  ``resolve`` is how the backend resolves an operation
    name: the missing-value flags are the plain any and all of the NaT mask,
    resolved here.  ``tick_handles_nat`` says the tick op carries the NaT
    policy of the function itself (plain poisons the group, nan skips it),
    so no NaT row is dropped and the kernel answer is not patched.
    """
    base = funcname.removeprefix("nan")
    is_nan = funcname.startswith("nan")
    if op is None:
        # the policy still refuses what numpy refuses before any missing-op
        # complaint
        op = _missing_operation(funcname)
    # only the functions of TEMPORAL_NATIVE_FUNCS can take values as they are
    is_native = native and base in TEMPORAL_NATIVE_FUNCS
    # nan-argreductions keep every row - the positions they name are the ones
    # of the input - so NaT rows stand in as the extreme tick the reduction
    # skips
    swaps_nat = is_nan and base in ("argmin", "argmax")
    # nan variants skip NaT like nan; plain ones propagate it, and the
    # cumulative ones carry it through their group like numpy.  The nan mean
    # does not filter: the tick mean leaves the NaT of a group out on its
    # own, and filtering would cost a copy of the data.  The nan median
    # filters in its own backend (numba kernel leaves the NaT tick out, the
    # exact numpy one drops rows).  Topk and mode have no nan variant and
    # leave NaT out as well: a NaT is in no selection of theirs.  When the
    # tick op carries the NaT policy itself (the numba kernel of mean,
    # median, quantile), the engine neither drops rows nor patches.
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
            # the topk and the mode have no nan variant, and the missing value
            # is in no selection of theirs - the rows of the NaT are dropped
            # where the engine answers on the ticks
            or base in ("topk", "mode")
        )
    )
    # what the NaT does to the answer: a group holding one has no minimum or
    # maximum to name, so the plain argmin and argmax answer the fill value
    # for it, like a group holding a nan (unlike numpy, which names the
    # position of the first NaT, gh-14717, and of the first nan).  A single NaT
    # poisons the sum, the maximum and the middles of its group.  The sort
    # puts NaT to the end although it compares as the smallest value
    # (numpy/numpy#12629), and the accumulation carries it through to the
    # end of its group, nancumsum included.  The running extreme of the nan
    # forms keeps every row and leaves the NaT out: the rows of a group before
    # its first value hold the fill, as the nans do for numbers.  The native
    # kernels do all of that on their own; the patches are for the answers of
    # the ticks, in every backend.
    if base in ("argmin", "argmax") and not is_nan:
        patch = "arg"
    elif base in TEMPORAL_NAT_POISON and not is_nan and not handles_nat:
        patch = "poison"
    elif base == "sort":
        patch = "sort"
    elif base in ("cummax", "cummin") and is_nan:
        patch = "skip_running"
    elif base in ("cumsum", "cummax", "cummin"):
        patch = "running"
    else:
        patch = None
    # the missing-value flags are the plain any and all of the NaT mask
    flag = base if base in ("all", "any", "allnan", "anynan") else None
    flag_op = _missing_operation(funcname)
    if flag in ("allnan", "anynan"):
        if resolve is None:
            raise missing_impl_error(funcname)
        resolved_flag_op = resolve("any" if flag == "anynan" else "all")
        if resolved_flag_op is None:
            raise missing_impl_error(funcname)
        flag_op = resolved_flag_op
    policy = _Policy(
        funcname=funcname,
        base=base,
        op=op,
        tick_op=tick_op,
        flag_op=flag_op,
        call=call,
        rejects_datetime=base in TEMPORAL_DATETIME_REJECTED,
        rejects_timedelta=base in TEMPORAL_TIMEDELTA_REJECTED,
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
    temporal_op.__doc__ = (
        f"The {funcname} of every group of temporal values - the answer of the ticks, in the unit of the input."
    )
    return temporal_op


# ---------------------------------------------------------------------------
# the engine of a temporal aggregation
#
# One stage per concern: the refusal, the scalar, the native kernel, the
# NaT rows, the questions, the patches, the tick answer, the kernel answer,
# and the view back into the unit of the input.


@dataclass
class _Patches:
    """The patches the NaT of the values puts on the kernel answers, gathered
    so that answering and repairing stay apart."""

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
    user_dtype: np.dtype | None
    kwargs: dict[str, Any]
    order: RavelOrder
    # the rows of a label that is not negative, where negative ones are
    # skipped and there are any: the operations of the backend skip the others
    # in their own loops, the engine asks numpy about these alone
    in_group: npt.NDArray[np.bool_] | None = None
    ticks: npt.NDArray[np.int64] = field(init=False)  # the int64 the kernels work on
    empty_groups: npt.NDArray[np.bool_] | None = None  # groups that answer the fill value
    patches: _Patches = field(default_factory=_Patches)

    def __post_init__(self) -> None:
        self.ticks = self.values.view(np.int64)

    @cached_property
    def fill_tick(self) -> int:
        """The tick of the fill of an answer of values, read once for every
        stage that fills with it: the kernel, the patches, the mean, the
        middles, and the fill handed back for the skipped rows."""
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
        """The call of an operation of the backend - which skips the rows of a
        negative label itself, where they are skipped."""
        if self.in_group is not None:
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


def _reject_unsupported(ctx: _Context) -> None:
    """What numpy refuses for temporal input, we refuse as well."""
    policy = ctx.policy
    is_datetime = ctx.a_dtype.kind == "M"
    if (is_datetime and policy.rejects_datetime) or (not is_datetime and policy.rejects_timedelta):
        raise TypeError(
            TEMPORAL_FUNCTION_REFUSED.format(
                func=policy.funcname,
                dtype=ctx.a_dtype.name,
                base=policy.base,
                kind="datetime64" if is_datetime else "timedelta64",
            )
        )


def _answers_no_temporal_value(policy: _Policy) -> str | None:
    """``position`` or ``count`` for the functions that answer where or how
    many - an answer no date and no duration can name.  ``None`` for the
    functions whose answer is a value of the input.  The flags are not named
    here: a fill of them has to be a boolean and says so itself.
    """
    if policy.base in TEMPORAL_POSITION_FUNCS:
        return "position"
    if policy.base in TEMPORAL_COUNT_FUNCS:
        return "count"
    return None


def _refuse_temporal_fill(policy: _Policy, fill_value: Any, answer: str) -> TypeError:
    """The complaint about a temporal fill of a position or a count.

    Such an answer is int64 and holds no temporal value, so the fill fits
    neither into it nor as its dtype.  Of the two answers that are left - write
    the tick of the duration into the number, or bend the answer into the dtype
    of the fill - silently swallowing a fill the caller has named by hand is
    the worse one.
    """
    what = "date" if fill_value.dtype.kind == "M" else "duration"
    return TypeError(
        FILL_TEMPORAL_NAMES_NO_ANSWER.format(func=policy.funcname, answer=answer, fill=fill_value, what=what)
    )


def _native_fill_value(ctx: _Context) -> Any:
    """The fill value of a native kernel: a number/bool/object for positions,
    counts, flags and collected values, the fill tick as a value of the unit
    otherwise."""
    policy = ctx.policy
    base = policy.base
    answer = _answers_no_temporal_value(policy)
    if answer is not None and is_temporal_scalar(ctx.fill_value):
        raise _refuse_temporal_fill(policy, ctx.fill_value, answer)
    if base in TEMPORAL_COUNT_FUNCS | TEMPORAL_POSITION_FUNCS:
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.int64))
    if base in ("allnan", "anynan"):
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(np.bool_))
    if base == "array":
        return resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(object))
    # a value of the input: the tick of the fill, as a value of the unit
    return np.asarray(ctx.fill_tick, dtype=np.int64).view(ctx.a_dtype)[()]


def _swap_nat_rows(ctx: _Context) -> None:
    """Swap NaT rows of the nan-argreductions for the extreme tick the
    reduction skips (they keep every row).  Groups holding nothing but NaT
    keep the fill value like their float counterpart."""
    nat = np.isnat(ctx.values)
    skip = np.iinfo(np.int64).max if ctx.policy.base == "argmin" else NAT_TICK + 1
    ctx.values = np.where(nat, np.int64(skip), ctx.values.view(np.int64)).view(ctx.a_dtype)
    # groups holding nothing but NaT keep the fill value, like a float group
    # holding nothing but nans
    only_nat = _groups_holding(ctx.group_idx, ctx.in_groups(nat), ctx.size)
    labels = ctx.grouped(ctx.group_idx)
    counts = np.bincount(labels, minlength=ctx.size)
    only_nat &= counts == np.bincount(labels, weights=ctx.grouped(nat), minlength=ctx.size)
    ctx.empty_groups = only_nat


def _drop_nat_rows(ctx: _Context) -> None:
    """Drop the NaT rows the nan-variants and topk leave out.  Done here so
    the kernels - public entry points handed a NaT of their own - need no
    wrapper preparation."""
    nat = np.isnat(ctx.values)
    if not nat.any():
        return
    good = ~nat
    ctx.values = ctx.values[good]
    ctx.group_idx = ctx.group_idx[good]
    if ctx.in_group is not None:
        ctx.in_group = ctx.in_group[good]


def _flag_result(ctx: _Context) -> tuple[AResult, AFillValue]:
    """The answer of the question functions: the truth of a temporal value is
    its tick being non-zero - the zero duration and the epoch are the false
    values, and a NaT is true like the nan of floats and like numpy reads it
    (the nan forms have dropped its rows by now); the missing-value flags are
    the plain any and all of the NaT mask."""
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
    # the missing-value flags are the plain any and all of the NaT mask
    ret = ctx.call(
        policy.flag_op,
        np.isnat(ctx.values),
        resolve_fill_value("all", ctx.fill_value, np.dtype(np.bool_)),
        **ctx.kwargs,
    )
    return ret, ctx.fill_value


def _nan_patches(ctx: _Context) -> None:
    """Gather the patches the NaT of the values puts on the kernel answers."""
    policy = ctx.policy
    patches = ctx.patches
    if policy.patch not in ("arg", "poison", "sort", "running", "skip_running"):
        return
    nat = np.isnat(ctx.values)
    if not nat.any():
        return
    if policy.patch == "arg":
        # a group holding a NaT has no extreme to name: it takes the fill
        # value, like a group without any item
        ctx.empty_groups = _groups_holding(ctx.group_idx, ctx.in_groups(nat), ctx.size)
        return
    if policy.patch == "poison":
        patches.nat_groups = _groups_holding(ctx.group_idx, ctx.in_groups(nat), ctx.size)
        return
    if policy.patch == "sort":
        # the largest tick stands in for the NaT through the sort; the
        # answer turns it back into NaT
        ctx.ticks = np.where(nat, np.iinfo(np.int64).max, ctx.ticks)
        patches.sort_nat = ctx.in_groups(nat)
        return
    if policy.patch == "skip_running":
        # the NaT stands in as the tick no other tick loses to, the smallest
        # one for the maximum (which it is), the largest for the minimum
        if policy.base == "cummin":
            ctx.ticks = np.where(nat, np.iinfo(np.int64).max, ctx.ticks)
        # the rows before the first value of their group have no extreme yet
        if ctx.in_group is None:
            patches.leading_nat = ~_per_group_running_mask(ctx.group_idx, ~nat)
        else:
            patches.leading_nat = np.zeros_like(nat)
            patches.leading_nat[ctx.in_group] = ~_per_group_running_mask(ctx.grouped(ctx.group_idx), ctx.grouped(~nat))
        return
    if ctx.in_group is None:
        patches.running_nat = _per_group_running_mask(ctx.group_idx, nat)
    else:
        # ranked within the rows of a group - a skipped row has no rank
        patches.running_nat = np.zeros_like(nat)
        patches.running_nat[ctx.in_group] = _per_group_running_mask(ctx.grouped(ctx.group_idx), ctx.grouped(nat))


class _TickAnswer(NamedTuple):
    """What the engine computed itself for a function, ahead of its kernel.

    ``answer``       the answer of the groups - None where the kernel of the
                     operation answers the function
    ``is_final``     the answer is what the caller gets: the float mean, which
                     is no tick and takes no patch
    ``is_temporal``  the answer is a value of the input's kind, in ticks that
                     are viewed back into its unit
    """

    answer: npt.NDArray[Any] | None
    is_final: bool
    is_temporal: bool


def _mean_result(ctx: _Context) -> _TickAnswer:
    """The mean - as a float, or as a tick.

    The tick mean of the backend measures the deviations from the first
    value of each group, so the sum of ticks stays exact and the answer is
    a tick again; the plain kernel poisons the group of a NaT on its own,
    the nan one leaves NaT out.  The float answer is the exact mean of the
    limb sums (``numpy_groupies.exact``) and final: it is not viewed back
    into the dtype of the input, and its absent groups hold a nan.
    """
    policy = ctx.policy
    fill_tick = ctx.fill_tick
    if ctx.user_dtype is not None and ctx.user_dtype.kind == "f":
        # the limb sums of numpy take the rows of a group alone
        mean_idx, mean_ticks = ctx.grouped(ctx.group_idx), ctx.grouped(ctx.ticks)
        nat_groups_for_float = None
        if policy.funcname.startswith("nan"):
            # the NaT rows have no tick to average
            good = ctx.in_groups(ctx.ticks != NAT_TICK)
            mean_idx, mean_ticks = ctx.group_idx[good], ctx.ticks[good]
        else:
            # a single NaT poisons its group
            nat = ctx.in_groups(np.isnat(ctx.values))
            if nat.any():
                nat_groups_for_float = _groups_holding(ctx.group_idx, nat, ctx.size)
        # the missing answer of a float is the nan - the tick of the NaT is the
        # missing answer of a tick, and as a float it is a number like another
        float_fill = np.nan if _is_missing_answer(ctx.fill_value) else fill_tick
        computed = cast(
            "npt.NDArray[Any]",
            exact_integer_group_mean(mean_idx, mean_ticks, ctx.size, float_fill, ctx.user_dtype),
        )
        if nat_groups_for_float is not None:
            computed = cast("npt.NDArray[Any]", np.asarray(computed))
            computed[nat_groups_for_float] = np.nan
        return _TickAnswer(computed, is_final=True, is_temporal=False)

    if policy.tick_op is None:
        raise missing_impl_error(policy.funcname)
    try:
        computed = cast(
            "npt.NDArray[Any]",
            ctx.call(policy.tick_op, ctx.ticks, fill_tick, dtype=np.dtype(np.int64), **ctx.kwargs),
        )
    except OverflowError:
        # The values of a group span one end of the int64 range to the other:
        # the sum of deviations leaves the range, and the kernel refuses
        # rather than wrapping around silently; the limb sums hold it exact.
        if policy.funcname.startswith("nan"):
            # the nan kernel never sums the NaT ticks, so the limb sums take
            # the values it would have averaged
            good = ctx.in_groups(ctx.ticks != NAT_TICK)
            computed = cast(
                "npt.NDArray[Any]",
                exact_integer_group_mean(ctx.group_idx[good], ctx.ticks[good], ctx.size, fill_tick, np.dtype(np.int64)),
            )
        else:
            # a NaT may be what broke the span of the deviations - the
            # poison comes back through the patch
            nat = ctx.in_groups(np.isnat(ctx.values))
            if nat.any():
                ctx.patches.nat_groups = _groups_holding(ctx.group_idx, nat, ctx.size)
            computed = cast(
                "npt.NDArray[Any]",
                exact_integer_group_mean(
                    ctx.grouped(ctx.group_idx), ctx.grouped(ctx.ticks), ctx.size, fill_tick, np.dtype(np.int64)
                ),
            )
    return _TickAnswer(computed, is_final=False, is_temporal=True)


def _median_result(ctx: _Context) -> _TickAnswer:
    """The middle of the ticks of every group, by the operation of the backend
    on the ticks: the compiled kernel, or the exact median of the numpy
    backend (plain answers NaT-poisoned groups through the patch, nan leaves
    the NaT tick out on its own)."""
    policy = ctx.policy
    if policy.tick_op is None:
        raise missing_impl_error(policy.funcname)
    computed = cast(
        "npt.NDArray[Any]",
        ctx.call(policy.tick_op, ctx.ticks, ctx.fill_tick, dtype=np.dtype(np.int64), **ctx.kwargs),
    )
    return _TickAnswer(computed, is_final=False, is_temporal=True)


def _quantile_result(ctx: _Context) -> _TickAnswer:
    """The quantile of the ticks of every group, interpolating with the
    method the caller names (as in ``np.quantile``)."""
    policy = ctx.policy
    if policy.tick_op is None:
        raise missing_impl_error(policy.funcname)
    fraction = ctx.kwargs.get("q", 50.0 if policy.base == "percentile" else 0.5)
    if policy.base == "percentile":
        fraction = fraction / 100.0
    method = ctx.kwargs.get("method", "linear")
    computed = ctx.call(
        policy.tick_op,
        ctx.ticks,
        ctx.fill_tick,
        dtype=np.dtype(np.int64),
        q=fraction,
        method=method,
    )
    return _TickAnswer(cast("npt.NDArray[Any]", computed), is_final=False, is_temporal=True)


def _ticks_result(ctx: _Context) -> _TickAnswer:
    """The answer the engine computes itself - mean, median, quantiles - where
    the ticks make the arithmetic exact; no answer for every other function,
    whose kernel answers it."""
    policy = ctx.policy
    if policy.base == "mean":
        return _mean_result(ctx)
    if policy.base == "median":
        return _median_result(ctx)
    if policy.base in ("quantile", "percentile"):
        return _quantile_result(ctx)
    # every other function is answered by the kernel of its operation
    return _TickAnswer(None, is_final=False, is_temporal=policy.value_result)


def _array_result(ctx: _Context) -> tuple[AResult, AFillValue]:
    """The values of every group, back in the dtype they came in."""
    policy = ctx.policy
    empty = resolve_fill_value(policy.funcname, ctx.fill_value, np.dtype(object))
    ret = ctx.call(policy.op, ctx.ticks, empty, **ctx.kwargs)
    groups = ret if isinstance(ret, np.ndarray) else np.asarray(ret, dtype=object)
    # one array per group - filled in one by one, since np.array would stack
    # groups of one length into a matrix.  The ticks of a group are viewed
    # back into the dtype of the input; the fill of a group without values is
    # the caller's object, handed out as it is, as for numbers
    answer = np.empty(len(groups), dtype=object)
    for index, one in enumerate(groups):
        answer[index] = one.view(ctx.a_dtype) if isinstance(one, np.ndarray) and one.ndim == 1 else one
    return cast("AResult", answer), ctx.fill_value


def _kernel_result(ctx: _Context, computed: npt.NDArray[Any] | None, value_result: bool) -> AResult:
    """The kernel answer.  Value results are answered in ticks with a tick
    fill; positions, counts and flags keep their own dtypes and fill values."""
    policy = ctx.policy
    if computed is not None:
        return computed
    if value_result:
        if policy.funcname in VALUES_DTYPE_FUNCTIONS:
            # the sort and the topk answer in the dtype of the ticks and take
            # none (``check_temporal_fill`` has held the fill tick to them)
            return ctx.call(policy.op, ctx.ticks, ctx.fill_tick, **ctx.kwargs)
        return ctx.call(policy.op, ctx.ticks, ctx.fill_tick, dtype=np.dtype(np.int64), **ctx.kwargs)
    answer = _answers_no_temporal_value(policy)
    if answer is not None and is_temporal_scalar(ctx.fill_value):
        raise _refuse_temporal_fill(policy, ctx.fill_value, answer)
    # the flags are answered before the kernel is asked (``_flag_result``)
    # (the answer is of the integers whatever the fill: a bool fill is the
    # integer it is, and turns no position into a bool)
    out_dtype = ctx.user_dtype if ctx.user_dtype is not None else np.dtype(np.intp)
    return ctx.call(
        policy.op,
        ctx.ticks,
        resolve_fill_value(policy.funcname, ctx.fill_value, out_dtype),
        dtype=out_dtype,
        **ctx.kwargs,
    )


def _patch_result(ctx: _Context, ret: AResult) -> AResult:
    """Repair the kernel answer by the NaT patches: running NaT, the fill of the
    rows before the first value of a running extreme of the nan forms, the sort's
    sentinel back to NaT, poisoned groups to NaT, the groups without an
    extreme to name to their fill value."""
    patches = ctx.patches
    if patches.running_nat is not None:
        ret = np.asarray(ret)
        ret[patches.running_nat] = NAT_TICK
    if patches.leading_nat is not None:
        # the running extreme starts at the fill value, as for numbers
        ret = np.asarray(ret)
        ret[patches.leading_nat] = ctx.fill_tick
    if patches.sort_nat is not None:
        ret = np.asarray(ret)
        _restore_sorted_nat(ret, ctx.group_idx, patches.sort_nat, ctx.size, bool(ctx.kwargs.get("reverse", False)))
    if patches.nat_groups is not None:
        ret = np.asarray(ret)
        ret[patches.nat_groups] = NAT_TICK
    if ctx.empty_groups is not None:
        # groups without an extreme to name - holding a NaT for the plain arg
        # reductions, nothing but NaT for the nan ones - keep their fill value
        ret = np.asarray(ret)
        empty_fill = resolve_fill_value(ctx.policy.funcname, ctx.fill_value, np.dtype(np.int64))
        ret[ctx.empty_groups] = cast("int | np.integer | np.bool_", empty_fill if empty_fill is not None else -1)
    return ret


def _view_result(ret: AResult, a_dtype: np.dtype, user_dtype: np.dtype | None) -> AResult:
    """Turn the kernel answer back into a temporal one: the unit of the
    input is the unit of the answer - unless the caller asks for another
    unit (then the ticks are rescaled) or for the ticks themselves."""
    ret = np.asarray(ret)
    if user_dtype is not None:
        if user_dtype == np.dtype(np.int64):
            return ret  # the ticks the caller asked for
        if user_dtype.kind in TEMPORAL_KINDS:
            # rescale from the unit of the input to the one asked for
            return ret.view(a_dtype).astype(user_dtype)
        return ret.view(np.int64).astype(user_dtype)
    return ret.view(a_dtype)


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
    """The answer of a temporal aggregation, and the fill it used - for an
    answer of values of the input, the fill as the answer holds it.

    What numpy refuses, we refuse; plain reductions hand NaT on to their
    group and nan variants leave it out; mean, median and quantiles compute
    on the int64 ticks, where the arithmetic is exact; the answer is
    temporal, in the unit of the input.  The policy is resolved when the
    operation is built.
    """
    # what a negative label does is the business of the engine: it asks the
    # operations of the backend to skip its rows, and numpy about the others
    kwargs = dict(kwargs)
    skip_negative_idx = bool(kwargs.pop("skip_negative_idx", False))
    if policy.value_result:
        # (the fill of a 0-d array is the scalar it holds, on every path)
        fill_value = unwrap_scalar_fill(fill_value)
    values = np.asarray(a)
    if values.ndim == 0:
        # a single date or duration stands for a column of it where a single
        # number does: for the sum and the count, in every backend alike
        check_scalar_input(policy.funcname)
        values = np.full(len(group_idx), values)
    ctx = _Context(
        policy=policy,
        group_idx=group_idx,
        values=values,
        a_dtype=values.dtype,
        size=size,
        fill_value=fill_value,
        user_dtype=np.dtype(dtype) if dtype is not None else None,
        kwargs=kwargs,
        order=order,
    )
    if skip_negative_idx:
        in_group = np.asarray(group_idx) >= 0
        if not in_group.all():
            ctx.in_group = in_group
    _reject_unsupported(ctx)
    if policy.value_result:
        # a fill that names no value of the input is refused before any stage
        # reads it - in the words of the package and not of the stage
        check_temporal_fill(fill_value, ctx.a_dtype)

    # a plain integer names a tick, so the ticks answer it; a date or a
    # duration is answered by the kernel that takes temporal values as they
    # are (numpy counts a timedelta64 among the integers, so ask for the
    # temporal scalars first).  Both paths owe the caller the fill of the
    # groups they never touched - the numba kernels by fill_differs, which
    # compares a temporal fill by its tick.
    # a position or a count is no value of the input: its fill names no tick
    # and its dtype no unit, so the kernel that takes the values as they are
    # answers it whatever the fill and the dtype
    answers_no_value = _answers_no_temporal_value(policy) is not None
    if policy.is_native and (answers_no_value or (ctx.user_dtype is None and not is_tick_number(fill_value))):
        # the kernel takes temporal values as they are: it finds NaT, its
        # position and the empty groups on its own, in one pass
        fill = _native_fill_value(ctx)
        ret = ctx.call(policy.op, ctx.values, fill, ctx.user_dtype, **kwargs)
        return ret, fill_value

    if policy.swaps_nat:
        _swap_nat_rows(ctx)
    elif policy.drops_nat:
        _drop_nat_rows(ctx)
    # the ticks as they are now - the nan variants dropped their NaT rows
    ctx.ticks = ctx.values.view(np.int64)

    if policy.flag is not None:
        return _flag_result(ctx)

    _nan_patches(ctx)

    computed = _ticks_result(ctx)

    if policy.is_array:
        return _array_result(ctx)

    ret = _kernel_result(ctx, computed.answer, computed.is_temporal)

    if computed.answer is not None and computed.is_final:
        # the float mean is a float and not a tick - the final answer
        return ret, fill_value

    ret = _patch_result(ctx, ret)

    if computed.is_temporal:
        # the tick of the fill, cast as every tick of the answer: what a row of
        # a skipped label holds, which the numpy backend restores after the
        # call (``inputs.restore_skipped_rows``) - the NaT tick of a sort asked
        # for its ticks, and not the zero of an int64
        fill_tick = np.asarray(ctx.fill_tick, dtype=np.int64)
        # (a scalar of the answer's dtype - a date or a duration among them)
        answered_fill = cast("AFillValue", _view_result(fill_tick, ctx.a_dtype, ctx.user_dtype)[()])
        return _view_result(ret, ctx.a_dtype, ctx.user_dtype), answered_fill
    return ret, fill_value
