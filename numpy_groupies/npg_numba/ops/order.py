"""The order statistics: ``median``, ``quantile`` and ``percentile`` select the
value at a rank from the block of every group (O(n) on average) instead of
sorting it.

The answers have the dtype of the input - a number of the values' dtype, an
integer tick - and where the stubs of numpy know no element type (the element
is ``Any`` there, and ``typing.cast`` is not compiled in nopython mode) the
few places that read such an element state the type of the local instead.
"""

import functools
from collections.abc import Callable
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.grouped.drivers import ScratchFactory, block_scratch, group_driver_factories, no_scratch
from numpy_groupies.npg_numba.grouped.select import (
    holds_nat_tick,
    select_value,
    valid_nan,
    valid_nan_scan_factory,
    valid_plain,
)
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.rules import rule_float, rule_int64
from numpy_groupies.npg_numba.kernel.temporal import TickKernel
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.temporal import NAT_TICK

# the two neighbours of a median or a quantile are of one dtype - constrained,
# so that a branch on the type of the one tells the type of the other as well
_Neighbour = TypeVar("_Neighbour", np.int64, np.uint64, np.integer, np.floating, np.complexfloating)


def _words(value: int | np.integer) -> tuple[np.int64, np.int64]:
    """The high and the low 32 bits of a 64-bit integer, as int64 - the value
    is ``high * 2**32 + low`` for a signed and an unsigned one alike."""
    return np.int64(value >> 32), np.int64(value & 0xFFFFFFFF)


def _difference_of_words(lower: int | np.integer, upper: int | np.integer) -> float:
    """``upper - lower`` of two 64-bit integers, rounded to a float once: the
    difference may leave int64 (the ends of int64 lie 2**64 - 1 apart), and
    a float of each of the two rounds twice before the subtraction.  The
    difference of the high words times 2**32 and the one of the low words
    are both exact floats, so their sum rounds once - the float the numpy
    backend takes of the exact difference of two python integers."""
    lower_high, lower_low = _words(lower)
    upper_high, upper_low = _words(upper)
    return np.float64(upper_high - lower_high) * 4294967296.0 + np.float64(upper_low - lower_low)


def _middle_of_words(lower: int | np.integer, upper: int | np.integer) -> float:
    """``(lower + upper) / 2`` of two 64-bit integers, rounded to a float once:
    the sum may leave the range of the integers - the halves of the sums of
    the words are exact floats, their sum rounds once."""
    lower_high, lower_low = _words(lower)
    upper_high, upper_low = _words(upper)
    return np.float64(lower_high + upper_high) * 2147483648.0 + np.float64(lower_low + upper_low) * 0.5


_words = njit_stable(_words)
_difference_of_words = njit_stable(_difference_of_words)
_middle_of_words = njit_stable(_middle_of_words)


def _interpolate(lower: _Neighbour, upper: _Neighbour, gamma: float) -> np.number:
    """The value a fraction ``gamma`` of the way from ``lower`` to ``upper``,
    the two neighbours of the position of a median or a quantile - the rule
    of ``numpy_groupies.interpolation``, compiled.
    """
    if isinstance(lower, np.int64) or isinstance(lower, np.uint64):  # noqa: SIM101 - the two calls numba resolves
        # the 64-bit integers, as exact as the python integers of the numpy
        # backend: the middle and the difference of the two rounded once
        # (a type the compiler knows, so the other dtypes do not see this)
        if gamma == 0.5:
            middle: np.number = np.float64(_middle_of_words(lower, upper))
            return middle
        difference = _difference_of_words(lower, upper)
        if gamma < 0.5:
            grown: np.number = lower * 1.0 + difference * gamma
            return grown
        shrunk: np.number = upper * 1.0 - difference * (1 - gamma)
        return shrunk
    # numpy's own ``_lerp`` branches: below a half the answer grows from the
    # lower value, from a half on it shrinks from the upper one.  The 1.0
    # promotes the narrower integers to float64, like np.quantile promotes -
    # the subtraction in their own dtype overflows (int8 100 - (-100)), in
    # float64 it is exact
    diff = upper * 1.0 - lower * 1.0
    if not np.isfinite(diff):
        # two floats further apart than the largest float, or an infinite
        # one: the difference overflows, the weighted sum of the two does not
        # - and it is the infinite one where one is
        weighted: np.number = lower * (1.0 - gamma) + upper * gamma
        return weighted
    if gamma < 0.5:
        # the quantile, interpolated from the lower neighbour
        interpolated: np.number = lower * 1.0 + diff * gamma
        return interpolated
    # the quantile, interpolated from the upper one
    extrapolated: np.number = upper - diff * (1 - gamma)
    return extrapolated


_interpolate = njit_stable(_interpolate, name="interpolate")


@functools.lru_cache(maxsize=2)
def _middle_factory(ticks: bool) -> Callable[..., np.number | int]:
    """the middle value(s) of the block at ``a_sorted[begin:begin+m]``.

    No sorting: the wanted element is selected in place, the median does not
    care about the order the selection leaves.

    An even group takes the mean of the two middles, and the two flavours
    differ in it: the numbers take the middle the quantile takes
    (``_interpolate``, a float - summing in their own dtype overflows, int64
    2**62 + 2**62, and adds bool as a logical or), the ticks keep an exact
    int64 mean, rounded half to even (``_tick_pair_average``), where a pair
    around the epoch carries more bits than the 53 of a float64 mantissa.
    The flag is a constant of the closure, so the branch that does not
    belong to the call is not even typed.
    """

    @njit_stable(name=f"{'tick_' if ticks else ''}median_middle")
    def middle(a_sorted: npt.NDArray[np.number], begin: int, m: int) -> np.number | int:
        k = m // 2
        upper = select_value(a_sorted, begin, begin + m, begin + k)
        if m % 2 == 1:
            return upper
        # the lower middle is the largest of the left half, which the
        # selection left in place
        lower = a_sorted[begin]
        for i in range(begin + 1, begin + k):
            if is_less(lower, a_sorted[i]):
                lower = a_sorted[i]
        if ticks:
            # the ticks are integers - the exact mean of two of them is one
            return _tick_pair_average(int(lower), int(upper))
        # the middle of the two middles, as the quantile takes it - exact for
        # the 64-bit integers, no overflow at the ends of the floats
        average: np.number = _interpolate(lower, upper, 0.5)
        return average

    return middle


def _tick_pair_average(lower: int, upper: int) -> int:
    """The exact mean of two ticks, rounded half to even - a tick; the middle
    of two numbers is a float, taken of their words (``_middle_of_words``).

    No plain sum: two ticks of one end of the int64 range sum past it, the
    wraparound would answer a tick of no value of the group.  From the bits
    instead - ``a & b`` are the shared bits (in the mean once), ``a ^ b`` the
    differing ones (halved, and the shift of a negative number floors like
    the mean asks) - so ``q = (a & b) + ((a ^ b) >> 1)`` is
    ``floor((a + b) / 2)`` over the whole int64 range.  An odd sum leaves a
    half, and half to even takes the even neighbour: the low bit of ``a ^ b``
    is the sum's parity, the low bit of ``q`` the floor's - when both are
    set, the floor is odd and the neighbour above is taken.  Measured against
    a python ``Fraction`` over the corners of int64 and the ties
    (test_temporal, the bare kernel of the tick median).
    """
    q = (lower & upper) + ((lower ^ upper) >> 1)
    if (lower ^ upper) & 1 and q & 1:
        q += 1
    return q


_tick_pair_average = njit_stable(_tick_pair_average, name="tick_pair_average")


@functools.lru_cache(maxsize=4)
def _median_group_factory(ticks: bool, nans: bool) -> Callable[..., None]:
    """the median of one group of the placed values.

    One body with two closure flags - the flavours (numbers/ticks) and the
    variants (plain/nan) - compiled into the four combinations, the branches
    that do not belong to the call not even typed.  The flavours differ in
    the middle of the block and in the missing value, the variants in what a
    missing value does to the group.  The signature is the one of every
    group function of ``_group_drivers``: ``buf`` is the scratch of the nan
    variant, and the median has no argument of its own to find in ``extra``.
    """
    middle = _middle_factory(ticks)
    valid_nan = valid_nan_scan_factory(ticks)

    @njit_stable(name=f"{'nan' if nans else ''}{'tick_' if ticks else ''}median_group")
    def group(
        g: int,
        a_sorted: npt.NDArray[np.number],
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        out: npt.NDArray[np.number],
        fill_value: float,
        buf: npt.NDArray[np.number],
        extra: ExtraSlot,
    ) -> None:
        if counts[g] == 0:
            return  # untouched group, keeps the fill value
        if nans:
            # the nan variant: the missing values are left out, a group of
            # nothing but them keeps the fill value
            m = valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = middle(buf, 0, m)
        elif ticks:
            # the plain variant of the ticks: a NaT tick takes the group over,
            # the answer of such a group is the NaT of the unit
            if holds_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = middle(a_sorted, starts[g], counts[g])
        else:
            # the plain variant of the numbers: a nan poisons the group - the
            # poison is shaped like the output (a plain nan in a complex
            # column would leave its imaginary part at zero), so the cell's
            # fill value of the output dtype is multiplied by nan
            m = valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = out[g] * np.nan
            else:
                out[g] = middle(a_sorted, starts[g], m)

    return group


def _quantile_at(a_sorted: npt.NDArray[np.number], begin: int, m: int, q: float, method: str) -> np.number:
    """the quantile q of the block at ``a_sorted[begin:begin+m]``.

    The virtual index q * (m - 1) names the position between two of the
    values, the two around it are interpolated the way numpy does.  All five
    methods of numpy run here - the branch on the method happens once per
    group, and a group costs far more than the branch.
    """
    pos = q * (m - 1)
    if method == "lower":
        return select_value(a_sorted, begin, begin + m, begin + int(np.floor(pos)))
    if method == "higher":
        return select_value(a_sorted, begin, begin + m, begin + min(int(np.ceil(pos)), m - 1))
    if method == "nearest":
        # numpy rounds the position to the nearest element, halves to even
        return select_value(a_sorted, begin, begin + m, begin + min(int(np.round(pos)), m - 1))
    lower_index = int(np.floor(pos))
    upper_index = min(int(np.ceil(pos)), m - 1)
    upper = select_value(a_sorted, begin, begin + m, begin + upper_index)
    if lower_index == upper_index:
        # the quantile is one of the values of the group
        return upper
    # the value below: the largest of the elements the selection left in
    # front of the one it picked - the ones below it
    lower = a_sorted[begin]
    for i in range(begin + 1, begin + lower_index + 1):
        if is_less(lower, a_sorted[i]):
            lower = a_sorted[i]
    # the value between the two, the rule of every backend
    between: np.number = _interpolate(lower, upper, 0.5 if method == "midpoint" else pos - lower_index)
    return between


_quantile_at = njit_stable(_quantile_at, name="quantile_quantile_at")


def _stepped_tick(tick: int, step: float, direction: int) -> int:
    """The tick a step away from a tick, the step truncated towards zero like
    numpy's duration times float.  The step may reach 2**64 (two ticks of a
    nanosecond unit centuries apart), which no int64 holds: it is taken in
    strides of 2**62 then, four at most - every tick on the way lies between
    the two ticks, and so does the answer, and a stride off a float that large
    is exact."""
    stride = 4611686018427387904.0
    while step >= stride:
        tick = tick + direction * 4611686018427387904
        step = step - stride
    return tick + direction * int(step)


_stepped_tick = njit_stable(_stepped_tick)


def _quantile_at_ticks(a_sorted: npt.NDArray[np.int64], begin: int, m: int, q: float, method: str) -> int:
    """The quantile q of the ticks of the block at ``a_sorted[begin:begin+m]``.

    numpy's own rule for a temporal value: the difference of the two ticks
    around the position is a duration, its product with the fraction of the
    way is truncated towards zero, the answer a tick again - below a half it
    grows from the lower neighbour, from a half on it shrinks from the upper
    one.  The product is taken in float64, like numpy takes it (the
    difference of the two ticks leaves the exactly-representable float64
    window early, and numpy rounds there).  ``lower``, ``higher``,
    ``nearest`` (halves to even) and ``midpoint`` name the neighbours in
    numpy's way.
    """
    pos = q * (m - 1)
    if method == "lower":
        return int(select_value(a_sorted, begin, begin + m, begin + int(np.floor(pos))))
    if method == "higher":
        return int(select_value(a_sorted, begin, begin + m, begin + min(int(np.ceil(pos)), m - 1)))
    if method == "nearest":
        return int(select_value(a_sorted, begin, begin + m, begin + min(int(np.round(pos)), m - 1)))
    lower_index = int(np.floor(pos))
    upper_index = int(np.ceil(pos))
    upper = int(select_value(a_sorted, begin, begin + m, begin + upper_index))
    if lower_index == upper_index:
        # the quantile is one of the ticks of the group
        return upper
    # the tick below: the largest of the elements the selection left in
    # front of the one it picked
    lower = int(a_sorted[begin])
    for i in range(begin + 1, begin + lower_index + 1):
        lower = max(lower, int(a_sorted[i]))
    # the difference of the ticks, rounded to a float once: the ticks may lie
    # further apart than int64 reaches
    difference = _difference_of_words(lower, upper)
    gamma = 0.5 if method == "midpoint" else pos - lower_index
    if gamma < 0.5:
        return _stepped_tick(lower, difference * np.float64(gamma), 1)
    return _stepped_tick(upper, difference * np.float64(1 - gamma), -1)


_quantile_at_ticks = njit_stable(_quantile_at_ticks, name="tick_quantile_at")


@functools.lru_cache(maxsize=4)
def _quantile_group_factory(nans: bool, scale: float) -> Callable[..., None]:
    """the quantile of one group of the placed values, the nan values of the
    group left out by the nan variant.

    ``scale`` is the unit of the argument: the percentile takes it in percent
    and scales it down before it reaches the selection.
    """
    unit = "percentile" if scale != 1.0 else "quantile"

    @njit_stable(name=f"{'nan' if nans else ''}{unit}_group")
    def group(
        g: int,
        a_sorted: npt.NDArray[np.number],
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        out: npt.NDArray[np.number],
        fill_value: float,
        buf: npt.NDArray[np.number],
        extra: tuple[float, str],
    ) -> None:
        if counts[g] == 0:
            return  # untouched group, keeps the fill value
        q, method = extra
        if nans:
            m = valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = _quantile_at(buf, 0, m, q * scale, method)
        else:
            m = valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = out[g] * np.nan
            else:
                out[g] = _quantile_at(a_sorted, starts[g], m, q * scale, method)

    return group


def _tick_quantile_group_factory(nans: bool) -> Callable[..., None]:
    """The quantile of one group of the ticks, the way numpy computes it.

    The plain variant takes the group over like the plain variant of the
    numbers takes the group of a nan over; the nan variant leaves the NaT
    tick out, as every nan variant leaves the nan out.
    """
    valid_nan = valid_nan_scan_factory(True)

    @njit_stable(name=f"{'nan' if nans else ''}tick_quantile_group")
    def group(
        g: int,
        a_sorted: npt.NDArray[np.int64],
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        out: npt.NDArray[np.int64],
        fill_value: int,
        buf: npt.NDArray[np.int64],
        extra: tuple[float, str],
    ) -> None:
        if counts[g] == 0:
            return  # untouched group, keeps the fill value
        q, method = extra
        if nans:
            m = valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = _quantile_at_ticks(buf, 0, m, q, method)
        else:
            # plain ticks: a NaT tick takes the group over, the answer of
            # such a group is the NaT of the unit
            if holds_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = _quantile_at_ticks(a_sorted, starts[g], counts[g], q, method)

    return group


# the cost per value of the sequential selection (see ``grouped.drivers``):
# 7 to 8 ns over groups of 500 values and more, more over smaller ones - the
# cheaper end, so a small call stays sequential rather too long than too short
NS_PER_VALUE_SELECT = 8.0


def _selection_scratch_factory(nans: bool) -> ScratchFactory:
    """the scratch of the selections: the nan variant filters the missing
    values out into a buffer of its own, the plain one needs none"""
    return block_scratch if nans else no_scratch


_tick_median_driver_factory, _tick_median_mt_driver_factory = group_driver_factories(
    "tick_median", lambda nans: _median_group_factory(True, nans), _selection_scratch_factory, NS_PER_VALUE_SELECT
)
_median_driver_factory, _median_mt_driver_factory = group_driver_factories(
    "median", lambda nans: _median_group_factory(False, nans), _selection_scratch_factory, NS_PER_VALUE_SELECT
)
_tick_quantile_driver_factory, _tick_quantile_mt_driver_factory = group_driver_factories(
    "tick_quantile", _tick_quantile_group_factory, _selection_scratch_factory, NS_PER_VALUE_SELECT
)
_quantile_driver_factory, _quantile_mt_driver_factory = group_driver_factories(
    "quantile", lambda nans: _quantile_group_factory(nans, 1.0), _selection_scratch_factory, NS_PER_VALUE_SELECT
)
# the percentile takes its argument in percent
_percentile_driver_factory, _percentile_mt_driver_factory = group_driver_factories(
    "percentile", lambda nans: _quantile_group_factory(nans, 0.01), _selection_scratch_factory, NS_PER_VALUE_SELECT
)


tick_median_k = build_custom_kernel(
    "tick_median",
    # the numeric median's driver and parallel passes with the tick bodies:
    # the exact int64 middle, and the NaT tick as the missing value - the
    # answer stays on the tick grid
    driver_factory=_tick_median_driver_factory,
    mt_driver_factory=_tick_median_mt_driver_factory,
    rule=rule_int64,
    fill_default=0,
    doc="Median of the ticks of every group, the exact middle of the ticks - the tick of a NaT poisons its group, and the nan form leaves it out",
)


median_k = build_custom_kernel(
    "median",
    driver_factory=_median_driver_factory,
    mt_driver_factory=_median_mt_driver_factory,
    rule=rule_float,
    fill_default=np.nan,
    doc="Median of the values of every group",
    # the median of the temporal input is the median of the ticks
    tick=TickKernel(tick_median_k),
)


tick_quantile_k = build_custom_kernel(
    "tick_quantile",
    # the median's counting sort and selection, with numpy's rule of the
    # interpolation on the ticks - the branch on the method happens once per
    # group
    driver_factory=_tick_quantile_driver_factory,
    mt_driver_factory=_tick_quantile_mt_driver_factory,
    rule=rule_int64,
    fill_default=0,
    doc="Quantile of the ticks of every group, the way numpy computes it - the tick of a NaT poisons its group, and the nan form leaves it out",
)


quantile_k = build_custom_kernel(
    "quantile",
    driver_factory=_quantile_driver_factory,
    mt_driver_factory=_quantile_mt_driver_factory,
    rule=rule_float,
    fill_default=np.nan,
    doc="Quantile of the values of every group",
    # the quantile of the temporal input is the quantile of the ticks
    tick=TickKernel(tick_quantile_k),
)


percentile_k = build_custom_kernel(
    "percentile",
    # the driver and the parallel passes of the quantile, with the argument
    # scaled down: the percentile is the quantile in percent
    driver_factory=_percentile_driver_factory,
    mt_driver_factory=_percentile_mt_driver_factory,
    rule=rule_float,
    fill_default=np.nan,
    doc="Percentile of the values of every group - the quantile in percent",
    # the percentile of the temporal input is the percentile of the ticks
    # the percentile is the quantile in percent: the same kernel of the ticks
    tick=TickKernel(tick_quantile_k, scale=0.01),
)


# the kernels of the module by the name of their function: the table the
# backend is put together from
KERNELS = {
    "median": median_k,
    "quantile": quantile_k,
    "percentile": percentile_k,
}
