"""The temporal side of the kernels: which of them take datetime64 and
timedelta64 values, the fill value of a temporal answer, and the kernels on the
int64 ticks behind the functions whose numeric kernel is not exact on them.

The policy of the package for temporal values is in ``numpy_groupies.temporal``
- what numpy refuses, the kernels refuse as well, and the sets below are read
from there.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numba as nb
import numpy as np

from numpy_groupies.dtypes import TEMPORAL_KINDS
from numpy_groupies.exact import cut_towards_zero
from numpy_groupies.functions import func_extras
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.checks import (
    INT64_MAX,
    describe_fill_type,
    resolve_fill_type,
    resolve_fill_type_kind,
    resolve_numpy_dtype,
)
from numpy_groupies.temporal import (
    NAT_TICK,
    TEMPORAL_DATETIME_REJECTED,
    TEMPORAL_TIMEDELTA_REJECTED,
    check_temporal_fill,
    resolve_temporal_fill_tick,
    unwrap_scalar_fill,
)
from numpy_groupies.typing import AResult
from numpy_groupies.validation import (
    FILL_CALENDAR_UNIT_NOT_COMPILED,
    FILL_NOT_A_TEMPORAL_VALUE,
    KIND_WORDS,
    LossyConversionError,
    OutOfRangeError,
    fill_unit_refusal,
    tick_range_refusal,
)

if TYPE_CHECKING:
    from numpy_groupies.npg_numba.kernel.build import KernelHandle, KernelPair

# the temporal dtypes a kernel does not take.  What numpy refuses for both
# kinds - the arithmetic of the squared moments has no temporal unit - the
# kernels refuse as well.  Beyond that the sort of numba makes no move when a
# NaT is in the values (its comparison leaves the NaT incomparable, and the
# algorithm hands the input back - numba/numba#10981), and the truthiness of
# a temporal value is not a compiled operation: ``aggregate()`` answers these
# three on the int64 ticks.  The other kernels run on temporal values directly
# - compiled comparisons order them (NaT as the smallest tick) and
# ``val != val`` detects NaT like a nan.
_KERNEL_ONLY_REFUSED = frozenset({"sort", "all", "any"})
_TEMPORAL_KERNEL_REFUSED = TEMPORAL_TIMEDELTA_REJECTED | _KERNEL_ONLY_REFUSED
# what numpy refuses for a datetime64 alone: a date has no unit to accumulate
# and no middle of two to average
_TEMPORAL_DATETIME_REFUSED = TEMPORAL_DATETIME_REJECTED - TEMPORAL_TIMEDELTA_REJECTED


def _temporal_refusal(stub_name: str, a_dtype: np.dtype) -> str:
    """The complaint of a kernel that does not take temporal values."""
    base = stub_name.removeprefix("nan")
    if a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED:
        return (
            f"the {stub_name} kernel takes no {a_dtype.name} values - numpy refuses {base} "
            f"of datetime64 values as well, and so does aggregate()"
        )
    return (
        f"the {stub_name} kernel takes no {a_dtype.name} values - aggregate() aggregates "
        f"temporal input on its int64 ticks"
    )


def temporal_gate(stub_name: str, a_dtype: np.dtype) -> None:
    """Refuse the temporal dtypes a kernel cannot take, by its name."""
    base = stub_name.removeprefix("nan")
    if base in _TEMPORAL_KERNEL_REFUSED or (a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED):
        raise TypeError(_temporal_refusal(stub_name, a_dtype))


def tick_fill(fill_value: Any, a_dtype: np.dtype, default_is_nat: bool) -> int:
    """The tick of the fill value of a temporal column, for its tick kernel.

    Nothing given and a nan are the default of the kernel - the NaT of the
    unit, or its zero where the kernel fills with zero - a plain integer is a
    tick of that unit, and a date or a duration of the column's own kind is
    read in that unit: ``np.int64()`` of it reads its value and forgets its
    unit, and of a date even answers its seconds since the epoch.  What names
    no value of the column - a fraction of a tick, a value of the other kind,
    a tick beyond int64 - is refused as ``aggregate()`` refuses it
    (``temporal.check_temporal_fill``): the tick stub answers a temporal
    column without ever reaching the python prologue that asks it for the
    other kernels.
    """
    fill_value = unwrap_scalar_fill(fill_value)
    check_temporal_fill(fill_value, a_dtype)
    return resolve_temporal_fill_tick(fill_value, a_dtype, default_is_nat)


def temporal_fill_scalar(fill_value: Any, out_dtype: np.dtype, default_is_nat: bool) -> np.datetime64 | np.timedelta64:
    """The fill value of a temporal output, as the scalar of its dtype: the
    tick of ``tick_fill`` - a nan is the default of the kernel, as it is the
    default of the function for ``aggregate()`` (#300)."""
    # a plain integer names the tick of the unit, as it does for aggregate() -
    # the value plus the ticks since the NaT would make the zero of the unit
    # the end of time and answer it with a NaT
    scalar: np.datetime64 | np.timedelta64 = np.int64(tick_fill(fill_value, out_dtype, default_is_nat)).view(out_dtype)
    return scalar


# the integer answer of the tick mean and of the middle of two ticks: the
# compiled twin of the cut of an exact quotient towards zero, the one the limb
# sums and the numpy backend take (``exact.cut_towards_zero``) - numba cannot
# call a python function, but it can compile one
cut_towards_zero_c: Callable[[int, bool], int] = njit_stable(cut_towards_zero, name="cut_towards_zero")


# ---------------------------------------------------------------------------
# the fill of an answer of dates or durations in compiled code
#
# The rule of ``temporal.check_temporal_fill`` and the reading of
# ``temporal.resolve_temporal_fill_tick``, asked of the type of the fill by the
# typing function of a kernel: a date or a duration of the kind of the values
# is read in their unit where it holds it exactly, and refused at run time
# where it does not (#335); an integer names a tick of it, a nan is the
# default of the kernel and any other float - a fraction of a tick - is
# refused at run time (#297, #300); every other type is refused while it still
# is one.

# the units of the calendar: a date of them is no fixed number of days
_CALENDAR_UNITS = ("Y", "M")


def resolve_unit_ratio(fill_type: Any, out_dtype: np.dtype) -> tuple[int, int]:
    """The factor and the divisor that read a tick of the unit of the fill as
    the ticks of the unit of the answer - where the division leaves no rest:
    numpy's cast of the one unit into the other floors.  A generic unit names
    the tick of the values, as a plain integer does.  A date in years or months and a date in a shorter
    unit are no multiple of each other: refused."""
    fill_dtype = cast("np.dtype", resolve_numpy_dtype(fill_type))
    fill_unit, fill_count = np.datetime_data(fill_dtype)
    unit, count = np.datetime_data(out_dtype)
    if fill_unit == "generic":
        return 1, 1
    fill_span = np.asarray(fill_count).astype(f"m8[{fill_unit}]")
    span = np.asarray(count).astype(f"m8[{unit}]")
    is_calendar_mix = (fill_unit in _CALENDAR_UNITS) != (unit in _CALENDAR_UNITS)
    if is_calendar_mix and out_dtype.kind == "M":
        raise TypeError(FILL_CALENDAR_UNIT_NOT_COMPILED.format(fill=fill_type, fill_dtype=fill_dtype, dtype=out_dtype))
    # the unit both spans are a whole number of: a duration of years or
    # months is the fixed number of seconds numpy counts it as
    fixed = [one.dtype for one in (fill_span, span) if np.datetime_data(one.dtype)[0] not in _CALENDAR_UNITS]
    if is_calendar_mix:
        fixed.append(np.dtype("m8[s]"))
    common = np.promote_types(*fixed) if len(fixed) == 2 else np.dtype("m8[M]")
    multiply = int(fill_span.astype(common).astype(np.int64))
    divide = int(span.astype(common).astype(np.int64))
    shared = math.gcd(multiply, divide)
    return multiply // shared, divide // shared


def plan_temporal_fill(
    fill_type: Any, out_dtype: np.dtype, default_is_nat: bool
) -> tuple[int, int, int, str, str, str]:
    """The plan of ``fit_temporal_tick`` for a fill of the type
    ``fill_type``: the tick of the default of the kernel, the ratio of the
    units, and the words of the refusals at run time - with the type of the
    fill where ``aggregate()`` names its value, a scalar of numpy that
    compiled code cannot write as numpy does."""
    fill_type = resolve_fill_type(fill_type)
    kind = resolve_fill_type_kind(fill_type)
    words = {
        "fill": fill_type,
        "fill_word": describe_fill_type(fill_type),
        "value_word": KIND_WORDS[out_dtype.kind],
        "dtype": out_dtype.name,
    }
    multiply, divide = 1, 1
    if kind == out_dtype.kind:
        multiply, divide = resolve_unit_ratio(fill_type, out_dtype)
    elif kind not in ("b", "i", "u", "f"):
        raise TypeError(FILL_NOT_A_TEMPORAL_VALUE.format(**words))
    # (a tick beyond int64 - an unsigned fill, a fill read in a finer unit -
    # and a fill the unit of the values holds no whole number of ticks of,
    # refused as temporal.check_temporal_fill refuses them)
    beyond = str(tick_range_refusal(fill_type))
    inexact = str(fill_unit_refusal(fill_type, out_dtype))
    default_tick = resolve_temporal_fill_tick(None, out_dtype, default_is_nat)
    return default_tick, multiply, divide, FILL_NOT_A_TEMPORAL_VALUE.format(**words), beyond, inexact


def fit_temporal_tick(fill_value: Any, plan: tuple[int, int, int, str, str, str]) -> int:
    """The tick of the fill of an answer of dates or durations, with the plan
    of ``plan_temporal_fill``.  The function itself is never called - jitted
    code reaches the implementation of the overload below.
    """
    raise NotImplementedError("the overload of fit_temporal_tick provides the implementation")


@register_overload(fit_temporal_tick)
def _fit_temporal_tick_overload(fill_value: Any, plan: Any) -> Callable[..., int]:
    fill_type = resolve_fill_type(fill_value)
    if isinstance(fill_type, nb.types.Float):
        # a nan is the missing answer, any other float a fraction of a tick
        # (``np.int64()`` of the one is undefined, of the other a cut)
        def _fit_float(fill_value: Any, plan: Any) -> Any:
            if fill_value != fill_value:
                return np.int64(plan[0])
            raise TypeError(plan[3])

        return _fit_float
    if isinstance(fill_type, (nb.types.NPDatetime, nb.types.NPTimedelta)):

        def _fit_temporal(fill_value: Any, plan: Any) -> Any:
            tick = np.int64(fill_value)
            if tick == NAT_TICK:
                return tick
            # read in the unit of the values: beyond int64 out of range,
            # with a rest cut - both refused
            limit = INT64_MAX // plan[1]
            if tick > limit or tick < -limit:
                raise OutOfRangeError(plan[4])
            scaled = tick * plan[1]
            if scaled % plan[2] != 0:
                raise LossyConversionError(plan[5])
            return scaled // plan[2]

        return _fit_temporal
    if resolve_fill_type_kind(fill_type) == "u":

        def _fit_unsigned(fill_value: Any, plan: Any) -> Any:
            if fill_value > np.uint64(INT64_MAX):
                raise OutOfRangeError(plan[4])
            return np.int64(fill_value)

        return _fit_unsigned

    def _fit_integer(fill_value: Any, plan: Any) -> Any:
        return np.int64(fill_value)

    return _fit_integer


def _type_view_tick(typingctx: Any, tick: Any, like: Any) -> Any:
    """A tick as the value of the temporal type of ``like``: numba keeps a date
    and a duration as the int64 of their tick, and compiled code has no
    constructor of either of a number."""
    if not isinstance(like, (nb.types.NPDatetime, nb.types.NPTimedelta)):
        return None

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        return args[0]

    return like(nb.types.int64, like), codegen


# (compiled code calls the intrinsic with the two arguments after the context)
_view_tick = cast("Callable[[int, Any], Any]", nb.extending.intrinsic(_type_view_tick))


@njit_stable
def fit_temporal_fill(fill_value: Any, plan: tuple[Any, ...]) -> Any:
    """The fill of an answer of dates or durations, as a value of its dtype:
    ``plan`` is the one of ``fit_temporal_tick`` with the default fill of the
    answer behind it, whose type the tick takes."""
    return _view_tick(fit_temporal_tick(fill_value, plan), plan[6])


def is_temporal_type(a: Any) -> bool:
    """Whether the values of a call are temporal ones, read from the numpy dtype
    behind the numba type the overload's typing function sees."""
    a_dtype = resolve_numpy_dtype(getattr(a, "dtype", None))
    return a_dtype is not None and a_dtype.kind in TEMPORAL_KINDS


# ---------------------------------------------------------------------------
# the kernel of a function on the int64 ticks of temporal values
#
# For the functions whose numeric kernel is not exact on the ticks - the mean,
# the median, the quantile - the stub hands the ticks to the tick kernel and
# views its answer back into the unit of the input, and ``aggregate()``
# reaches the same kernel through the handle of the function.  The tick kernel
# stays behind the two: no function of the package.


class TickKernel(NamedTuple):
    """The kernel of a function on the int64 ticks of temporal values, named
    where the kernel of the function is built.

    ``pair``   the tick kernel: its ``nan`` form leaves a group's NaT out, the
               ``plain`` one takes the group over with it
    ``scale``  the factor on the quantile the function is asked for - the
               percentile argues in percent and is answered by the kernel of
               the quantile
    """

    pair: KernelPair
    scale: float = 1.0


def tick_handle(tick: TickKernel | None, nans: bool) -> KernelHandle | None:
    """The handle of the tick kernel behind one variant of a function."""
    if tick is None:
        return None
    return tick.pair.nan if nans else tick.pair.plain


def tick_call(name: str, tick: TickKernel | None, nans: bool) -> Callable[..., Any] | None:
    """The call the stub of a function hands the ticks of a temporal input to:
    the arguments of the function first, as in its stub."""
    handle = tick_handle(tick, nans)
    if tick is None or handle is None:
        return None
    call_name = f"{'nan' if nans else ''}tick_{name.removeprefix('nan')}_call"
    if func_extras(handle.name):
        return make_quantile_tick_call(call_name, handle, tick.scale)
    return make_tick_call(call_name, handle)


def tick_python_call(tick: TickKernel | None, nans: bool) -> Callable[..., Any] | None:
    """The call the stub of a function hands the ticks to when it is called
    from python: the arguments of ``tick_call``, answered by the call of the
    drivers of the tick kernel - the parallel one where that pays."""
    handle = tick_handle(tick, nans)
    if tick is None or handle is None:
        return None
    call = handle.call
    scale = tick.scale
    ticks_dtype = np.dtype(np.int64)

    if func_extras(handle.name):

        def call_quantile(
            group_idx: Any, ticks: Any, q: float, method: str, size: int, fill: int, skip_negative_idx: bool
        ) -> AResult | list[AResult]:
            return call(group_idx, ticks, size, ticks_dtype, ticks_dtype, fill, (q * scale, method), skip_negative_idx)

        return call_quantile

    def call_plain(
        group_idx: Any, ticks: Any, size: int, fill: int, skip_negative_idx: bool
    ) -> AResult | list[AResult]:
        return call(group_idx, ticks, size, ticks_dtype, ticks_dtype, fill, (), skip_negative_idx)

    return call_plain


def make_tick_call(name: str, handle: KernelHandle) -> Callable[..., Any]:
    """The call of a tick kernel that takes no argument of its own.

    The driver is bound in the closure - a global would be a name the compiler
    cannot type.  The call is the one of jitted code and so the sequential
    one: a compiled function that calls a parallel one cannot be cached on
    disk.  A python call takes ``tick_python_call``.
    """
    driver = handle.driver

    @njit_stable(name=name)
    def call(group_idx: Any, ticks: Any, size: int, fill: int, skip_negative_idx: bool) -> AResult | list[AResult]:
        return driver(group_idx, ticks, size, np.dtype(np.int64), np.dtype(np.int64), fill, skip_negative_idx)

    return call


def make_quantile_tick_call(name: str, handle: KernelHandle, scale: float = 1.0) -> Callable[..., Any]:
    """The call of a tick kernel that takes a quantile.

    ``scale`` is the factor the quantile is multiplied with first (the
    percentile argues in percent); the method passes through - the tick
    kernel holds the five numpy methods like the numeric one does.
    """
    driver = handle.driver

    @njit_stable(name=name)
    def call(
        group_idx: Any, ticks: Any, q: float, method: str, size: int, fill: int, skip_negative_idx: bool
    ) -> AResult | list[AResult]:
        return driver(
            group_idx, ticks, size, np.dtype(np.int64), np.dtype(np.int64), fill, skip_negative_idx, q * scale, method
        )

    return call
