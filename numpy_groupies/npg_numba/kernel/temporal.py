"""The temporal side of the kernels: which of them take datetime64 and
timedelta64 values, the fill value of a temporal answer, and the kernels on the
int64 ticks behind the functions whose numeric kernel is not exact on them.

The policy of the package for temporal values is in ``numpy_groupies.temporal``
- what numpy refuses, the kernels refuse as well, and the sets below are read
from there.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numba as nb
import numpy as np

from numpy_groupies.dtypes import TEMPORAL_KINDS
from numpy_groupies.exact import cut_towards_zero
from numpy_groupies.functions import func_extras
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.checks import numpy_dtype
from numpy_groupies.temporal import (
    TEMPORAL_DATETIME_REJECTED,
    TEMPORAL_TIMEDELTA_REJECTED,
    check_temporal_fill,
    resolve_temporal_fill_tick,
    unwrap_scalar_fill,
)
from numpy_groupies.typing import AResult
from numpy_groupies.validation import DEFAULT_FILL_VALUE, FILL_NOT_CONVERTIBLE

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


def _refuse_default_marker(fill_value: Any, a_dtype: np.dtype) -> None:
    """Refuse ``DEFAULT_FILL_VALUE`` as the fill of a bare kernel, as the
    kernels of numbers refuse it: the default of a kernel is spelled ``None``,
    and the marker of ``aggregate()`` would read as the NaT here, where the
    sum of durations fills with the zero."""
    if fill_value is DEFAULT_FILL_VALUE:
        raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=a_dtype.type.__name__))


def tick_fill(fill_value: Any, a_dtype: np.dtype) -> int:
    """The tick of the fill value of a temporal column, for its tick kernel.

    Nothing given and a nan are the NaT of the unit, a plain integer is a tick
    of that unit, and a date or a duration of the column's own kind is read in
    that unit: ``np.int64()`` of it reads its value and forgets its unit, and of
    a date even answers its seconds since the epoch.  What names no value of
    the column - a fraction of a tick, a value of the other kind - is refused
    as ``aggregate()`` refuses it (``temporal.check_temporal_fill``): the tick
    stub answers a temporal column without ever reaching the python prologue
    that asks it for the other kernels.
    """
    fill_value = unwrap_scalar_fill(fill_value)
    _refuse_default_marker(fill_value, a_dtype)
    check_temporal_fill(fill_value, a_dtype)
    return resolve_temporal_fill_tick(fill_value, a_dtype, True)


def temporal_fill_scalar(fill_value: Any, out_dtype: np.dtype) -> np.datetime64 | np.timedelta64:
    """The fill value of a temporal output, as the scalar of its dtype: a nan
    (and the averaging functions' default) is the unit's NaT, an integer the
    tick it names, and a temporal value is read in the unit - a fill that
    names no value of the output is refused as ``aggregate()`` refuses it."""
    fill_value = unwrap_scalar_fill(fill_value)
    _refuse_default_marker(fill_value, out_dtype)
    check_temporal_fill(fill_value, out_dtype)
    # a plain integer names the tick of the unit, as it does for aggregate() -
    # the value plus the ticks since the NaT would make the zero of the unit
    # the end of time and answer it with a NaT
    tick = resolve_temporal_fill_tick(fill_value, out_dtype, True)
    scalar: np.datetime64 | np.timedelta64 = np.int64(tick).view(out_dtype)
    return scalar


# the integer answer of the tick mean and of the middle of two ticks: the
# compiled twin of the cut of an exact quotient towards zero, the one the limb
# sums and the numpy backend take (``exact.cut_towards_zero``) - numba cannot
# call a python function, but it can compile one
cut_towards_zero_c: Callable[[int, bool], int] = njit_stable(cut_towards_zero, name="cut_towards_zero")


# the two temporal types of numba, by the kind letter they answer with
_TEMPORAL_FILL_KINDS: dict[type, str] = {nb.types.NPDatetime: "M", nb.types.NPTimedelta: "m"}


def temporal_fill_kind(fill_type: Any) -> str | None:
    """The kind of a temporal fill value, of its numba type alone."""
    for temporal_type, kind in _TEMPORAL_FILL_KINDS.items():
        if isinstance(fill_type, temporal_type):
            return kind
    return None


def is_temporal_type(a: Any) -> bool:
    """Whether the values of a call are temporal ones, read from the numpy dtype
    behind the numba type the overload's typing function sees."""
    a_dtype = numpy_dtype(getattr(a, "dtype", None))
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
        return make_tick_call_q(call_name, handle, tick.scale)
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


def make_tick_call_q(name: str, handle: KernelHandle, scale: float = 1.0) -> Callable[..., Any]:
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
