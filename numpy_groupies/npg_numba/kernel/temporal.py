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
    _ATTOSECONDS_PER_UNIT,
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
    FILL_UNIT_RATIO_NOT_COMPILED,
    KERNEL_TEMPORAL_ON_TICKS,
    KERNEL_TEMPORAL_REFUSED,
    KIND_WORDS,
    TEMPORAL_KINDS,
    LossyConversionError,
    OutOfRangeError,
    fill_unit_refusal,
    tick_range_refusal,
)

if TYPE_CHECKING:
    from numpy_groupies.npg_numba.kernel.build import KernelHandle, KernelPair

# refused by the kernels: what numpy refuses for both kinds, the sort (numba's
# sort does not move with a NaT in the values, numba/numba#10981) and all/any
# (the truthiness of a temporal value is not compiled); ``aggregate()``
# answers these on the ticks
_KERNEL_ONLY_REFUSED = frozenset({"sort", "all", "any"})
_TEMPORAL_KERNEL_REFUSED = TEMPORAL_TIMEDELTA_REJECTED | _KERNEL_ONLY_REFUSED
# what numpy refuses for a datetime64 alone: a date has no unit to accumulate
# and no middle of two to average
_TEMPORAL_DATETIME_REFUSED = TEMPORAL_DATETIME_REJECTED - TEMPORAL_TIMEDELTA_REJECTED


def _temporal_refusal(stub_name: str, a_dtype: np.dtype) -> str:
    """The complaint of a kernel that does not take temporal values."""
    base = stub_name.removeprefix("nan")
    if a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED:
        return KERNEL_TEMPORAL_REFUSED.format(func=stub_name, dtype=a_dtype.name, base=base)
    return KERNEL_TEMPORAL_ON_TICKS.format(func=stub_name, dtype=a_dtype.name)


def temporal_gate(stub_name: str, a_dtype: np.dtype) -> None:
    """Refuse the temporal dtypes a kernel cannot take, by its name."""
    base = stub_name.removeprefix("nan")
    if base in _TEMPORAL_KERNEL_REFUSED or (a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED):
        raise TypeError(_temporal_refusal(stub_name, a_dtype))


def tick_fill(fill_value: Any, a_dtype: np.dtype, default_is_nat: bool) -> int:
    """The tick of the fill of a temporal column, for its tick kernel: None
    and a nan are the kernel's default, an integer a tick of the unit, a value
    of the column's kind is read in its unit; anything else is refused as
    ``temporal.check_temporal_fill`` refuses it.
    """
    fill_value = unwrap_scalar_fill(fill_value)
    check_temporal_fill(fill_value, a_dtype)
    return resolve_temporal_fill_tick(fill_value, a_dtype, default_is_nat)


def temporal_fill_scalar(fill_value: Any, out_dtype: np.dtype, default_is_nat: bool) -> np.datetime64 | np.timedelta64:
    """The fill of a temporal output as the scalar of its dtype: the tick of
    ``tick_fill`` (a nan is the default)."""
    scalar: np.datetime64 | np.timedelta64 = np.int64(tick_fill(fill_value, out_dtype, default_is_nat)).view(out_dtype)
    return scalar


# ``exact.cut_towards_zero`` compiled, for the tick mean and the middle of two
# ticks
cut_towards_zero_c: Callable[[int, bool], int] = njit_stable(cut_towards_zero, name="cut_towards_zero")


# ---------------------------------------------------------------------------
# the fill of an answer of dates or durations in compiled code: the rule of
# ``temporal.check_temporal_fill`` asked of the type of the fill.  A value of
# the kind of the values is read in their unit where it holds it exactly,
# an integer is a tick, a nan the default, another float refused at run
# time; every other type is refused at compile time.

# the units of the calendar: a date of them is no fixed number of days
_CALENDAR_UNITS = ("Y", "M")


def resolve_unit_ratio(fill_type: Any, out_dtype: np.dtype) -> tuple[int, int]:
    """The factor and the divisor that read a tick of the unit of the fill as
    ticks of the unit of the answer, where the division leaves no rest.  A
    generic unit is a tick of the values; a date in years or months against
    a date in a shorter unit is refused, and so is a pair of units whose
    ratio in lowest terms is beyond int64 (a year against attoseconds)."""
    fill_dtype = cast("np.dtype", resolve_numpy_dtype(fill_type))
    fill_unit, fill_count = np.datetime_data(fill_dtype)
    unit, count = np.datetime_data(out_dtype)
    if "generic" in (fill_unit, unit):
        return 1, 1
    words = {"fill": fill_type, "fill_dtype": fill_dtype, "dtype": out_dtype}
    is_calendar_mix = (fill_unit in _CALENDAR_UNITS) != (unit in _CALENDAR_UNITS)
    if is_calendar_mix and out_dtype.kind == "M":
        raise TypeError(FILL_CALENDAR_UNIT_NOT_COMPILED.format(**words))
    # the ratio of the attoseconds of a tick of each, not numpy's common unit,
    # which overflows for 26 pairs of each kind (a day against picoseconds); a duration of
    # years or months is the fixed span numpy counts it as
    multiply = fill_count * _ATTOSECONDS_PER_UNIT[fill_unit]
    divide = count * _ATTOSECONDS_PER_UNIT[unit]
    shared = math.gcd(multiply, divide)
    multiply, divide = multiply // shared, divide // shared
    if multiply > INT64_MAX or divide > INT64_MAX:
        raise TypeError(FILL_UNIT_RATIO_NOT_COMPILED.format(**words))
    return multiply, divide


def plan_temporal_fill(
    fill_type: Any, out_dtype: np.dtype, default_is_nat: bool
) -> tuple[int, int, int, str, str, str]:
    """The plan of ``fit_temporal_tick`` for ``fill_type``: the default tick,
    the ratio of the units, and the words of the refusals at run time, with
    the type where ``aggregate()`` names the value."""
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
    of ``plan_temporal_fill``.  Implemented by the overload below.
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
            # with a rest cut - both refused.  The ratio is in lowest terms,
            # so the tick divides before it multiplies and overflows nowhere
            # its result does not
            whole = tick // plan[2]
            limit = INT64_MAX // plan[1]
            if whole > limit or whole < -limit:
                raise OutOfRangeError(plan[4])
            if tick % plan[2] != 0:
                raise LossyConversionError(plan[5])
            return whole * plan[1]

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
    """A tick as a value of the temporal type of ``like`` (compiled code has
    no constructor of a date of a number)."""
    if not isinstance(like, (nb.types.NPDatetime, nb.types.NPTimedelta)):
        return None

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        return args[0]

    return like(nb.types.int64, like), codegen


# (compiled code calls the intrinsic with the two arguments after the context)
_view_tick = cast("Callable[[int, Any], Any]", nb.extending.intrinsic(_type_view_tick))


@njit_stable
def fit_temporal_fill(fill_value: Any, plan: tuple[Any, ...]) -> Any:
    """The fill of an answer of dates or durations as a value of its dtype;
    ``plan`` is the one of ``fit_temporal_tick`` plus the default fill."""
    return _view_tick(fit_temporal_tick(fill_value, plan), plan[6])


def is_temporal_type(a: Any) -> bool:
    """Whether the numba array type of the values is a temporal one."""
    a_dtype = resolve_numpy_dtype(getattr(a, "dtype", None))
    return a_dtype is not None and a_dtype.kind in TEMPORAL_KINDS


# ---------------------------------------------------------------------------
# the kernel on the int64 ticks, for the functions whose numeric kernel is not
# exact on them (mean, median, quantile): the stub and ``aggregate()`` hand it
# the ticks and view the answer back into the unit


class TickKernel(NamedTuple):
    """The kernel of a function on the int64 ticks of temporal values.

    ``pair``    the tick kernel: its ``nan`` form leaves a NaT out, the
                ``plain`` one answers NaT for its group
    ``divisor`` the argument divided by it is the quantile (100 for the
                percentile, which takes percent)
    """

    pair: KernelPair
    divisor: float = 1.0


def tick_handle(tick: TickKernel | None, nans: bool) -> KernelHandle | None:
    """The handle of the tick kernel behind one variant of a function."""
    if tick is None:
        return None
    return tick.pair.nan if nans else tick.pair.plain


def tick_call(name: str, tick: TickKernel | None, nans: bool) -> Callable[..., Any] | None:
    """The jitted call the stub hands the ticks of a temporal input to."""
    handle = tick_handle(tick, nans)
    if tick is None or handle is None:
        return None
    call_name = f"{'nan' if nans else ''}tick_{name.removeprefix('nan')}_call"
    if func_extras(handle.name):
        return make_quantile_tick_call(call_name, handle, tick.divisor)
    return make_tick_call(call_name, handle)


def tick_python_call(tick: TickKernel | None, nans: bool) -> Callable[..., Any] | None:
    """The python call of ``tick_call``, through the call of the drivers of
    the tick kernel (the parallel one where that pays)."""
    handle = tick_handle(tick, nans)
    if tick is None or handle is None:
        return None
    call = handle.call
    divisor = tick.divisor
    ticks_dtype = np.dtype(np.int64)

    if func_extras(handle.name):

        def call_quantile(
            group_idx: Any, ticks: Any, q: float, method: str, size: int, fill: int, skip_negative_idx: bool
        ) -> AResult | list[AResult]:
            return call(
                group_idx, ticks, size, ticks_dtype, ticks_dtype, fill, (q / divisor, method), skip_negative_idx
            )

        return call_quantile

    def call_plain(
        group_idx: Any, ticks: Any, size: int, fill: int, skip_negative_idx: bool
    ) -> AResult | list[AResult]:
        return call(group_idx, ticks, size, ticks_dtype, ticks_dtype, fill, (), skip_negative_idx)

    return call_plain


def make_tick_call(name: str, handle: KernelHandle) -> Callable[..., Any]:
    """The jitted call of a tick kernel without an argument of its own: the
    sequential driver, bound in the closure."""
    driver = handle.driver

    @njit_stable(name=name)
    def call(group_idx: Any, ticks: Any, size: int, fill: int, skip_negative_idx: bool) -> AResult | list[AResult]:
        return driver(group_idx, ticks, size, np.dtype(np.int64), np.dtype(np.int64), fill, skip_negative_idx)

    return call


def make_quantile_tick_call(name: str, handle: KernelHandle, divisor: float = 1.0) -> Callable[..., Any]:
    """The jitted call of a tick kernel that takes a quantile, divided by
    ``divisor`` first; the method passes through."""
    driver = handle.driver

    @njit_stable(name=name)
    def call(
        group_idx: Any, ticks: Any, q: float, method: str, size: int, fill: int, skip_negative_idx: bool
    ) -> AResult | list[AResult]:
        return driver(
            group_idx, ticks, size, np.dtype(np.int64), np.dtype(np.int64), fill, skip_negative_idx, q / divisor, method
        )

    return call
