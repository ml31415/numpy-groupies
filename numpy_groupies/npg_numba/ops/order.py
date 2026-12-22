"""``median``, ``quantile`` and ``percentile``: the value at a rank is
selected from the block of every group (O(n) on average), not sorted.
The result is float64 for integer and boolean input and keeps the dtype of
inexact input and of durations; the tick kernels return int64 ticks.
"""

import functools
import math
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.grouped.drivers import ScratchFactory, block_scratch, group_driver_factories, no_scratch
from numpy_groupies.npg_numba.grouped.select import (
    count_valid_nan_factory,
    count_valid_plain,
    has_nat_tick,
    select_value,
)
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.build import (
    build_custom_kernel,
)
from numpy_groupies.npg_numba.kernel.rules import rule_float, rule_int64
from numpy_groupies.npg_numba.kernel.temporal import TickKernel, cut_towards_zero_c
from numpy_groupies.npg_numba.ordering import is_less
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.validation import INTERPOLATION_FRACTION_OUT_OF_RANGE

# the two neighbours of an interpolation are of one type; constrained so the
# 64-bit integer branch of _interpolate types both
_Neighbour = TypeVar("_Neighbour", np.bool_, np.int64, np.uint64, np.integer, np.floating, np.complexfloating)


@njit_stable
def _words(value: int | np.integer) -> tuple[np.int64, np.int64]:
    """The high and the low 32 bits of a 64-bit integer, as int64 - the value
    is ``high * 2**32 + low`` for a signed and an unsigned one alike."""
    return np.int64(value >> 32), np.int64(value & 0xFFFFFFFF)


@njit_stable
def _difference_of_words(lower: int | np.integer, upper: int | np.integer) -> float:
    """``upper - lower`` of two 64-bit integers rounded once to float64 (a
    float of each end rounds twice, and the difference may leave int64); both
    word differences are exact floats."""
    lower_high, lower_low = _words(lower)
    upper_high, upper_low = _words(upper)
    return np.float64(upper_high - lower_high) * 4294967296.0 + np.float64(upper_low - lower_low)


@njit_stable
def _middle_of_words(lower: int | np.integer, upper: int | np.integer) -> float:
    """``(lower + upper) / 2`` of two 64-bit integers rounded once (the sum may leave int64)."""
    lower_high, lower_low = _words(lower)
    upper_high, upper_low = _words(upper)
    return np.float64(lower_high + upper_high) * 2147483648.0 + np.float64(lower_low + upper_low) * 0.5


@njit_stable(name="interpolate")
def _interpolate(lower: _Neighbour, upper: _Neighbour, gamma: float) -> np.number:
    """The value a fraction ``gamma`` of the way from ``lower`` to ``upper``;
    complex neighbours part by part (C99 Annex G, mixed-mode arithmetic), so
    that a nan or an infinity stays in its part."""
    if isinstance(lower, np.complex64) or isinstance(lower, complex):  # noqa: SIM101 - complex64 is no complex to numba
        between: np.number = np.complex128(
            complex(_interpolate_real(lower.real, upper.real, gamma), _interpolate_real(lower.imag, upper.imag, gamma))
        )
        return between
    return _interpolate_real(lower, upper, gamma)


@njit_stable(name="interpolate_real")
def _interpolate_real(lower: _Neighbour, upper: _Neighbour, gamma: float) -> np.number:
    """The value a fraction ``gamma`` of the way from the real ``lower`` to
    ``upper`` - ``numpy_groupies.interpolation`` compiled."""
    if isinstance(lower, np.int64) or isinstance(lower, np.uint64):  # noqa: SIM101 - the two calls numba resolves
        # 64-bit integers: exact like the python integers of the numpy implementation
        if gamma == 0.5:
            middle: np.number = np.float64(_middle_of_words(lower, upper))
            return middle
        diff: float | np.number = _difference_of_words(lower, upper)
    else:
        # * 1.0 promotes narrow integers to float64 (int8 100 - (-100) overflows)
        diff = upper * 1.0 - lower * 1.0
        if not np.isfinite(diff):
            # a difference that overflows: the weighted sum does not
            weighted: np.number = lower * (1.0 - gamma) + upper * gamma
            return weighted
    # numpy's _lerp: grow from lower below 0.5, shrink from upper after
    if gamma < 0.5:
        interpolated: np.number = lower * 1.0 + diff * gamma
        return interpolated
    extrapolated: np.number = upper * 1.0 - diff * (1 - gamma)
    return extrapolated


@njit_stable
def _largest_ahead(a_sorted: npt.NDArray[Any], begin: int, count: int) -> Any:
    """The largest of ``a_sorted[begin:begin+count]``: the neighbour below the
    value a selection placed at ``begin + count``."""
    lower = a_sorted[begin]
    for i in range(begin + 1, begin + count):
        if is_less(lower, a_sorted[i]):
            lower = a_sorted[i]
    return lower


@njit_stable
def _rank_positions(q: float, m: int, method: str) -> tuple[int, int, float]:
    """The positions of the two neighbours of the quantile ``q`` of ``m``
    values and the fraction between them, by numpy's ``method``: the virtual
    index ``q * (m - 1)`` rounded down and up (``lower``, ``higher``: both the
    same one; ``nearest``: halves to even), the fraction 0.5 for ``midpoint``.
    """
    pos = q * (m - 1)
    if method == "lower":
        lower_index = int(np.floor(pos))
        return lower_index, lower_index, 0.0
    if method == "higher":
        upper_index = min(int(np.ceil(pos)), m - 1)
        return upper_index, upper_index, 0.0
    if method == "nearest":
        nearest_index = min(int(np.round(pos)), m - 1)
        return nearest_index, nearest_index, 0.0
    lower_index = int(np.floor(pos))
    upper_index = min(int(np.ceil(pos)), m - 1)
    return lower_index, upper_index, 0.5 if method == "midpoint" else pos - lower_index


@functools.lru_cache(maxsize=2)
def _middle_factory(ticks: bool) -> Callable[..., np.number | int]:
    """The middle value of ``a_sorted[begin:begin+m]``, selected in place.

    An even block averages its two middles: numbers through ``_interpolate``
    (a float: summing in the dtype overflows), ticks through
    ``_tick_pair_average`` (exact int64, cut towards zero).  ``ticks`` is a
    closure constant, so the other branch is not typed.
    """

    @njit_stable(name=f"{'tick_' if ticks else ''}median_middle")
    def middle(a_sorted: npt.NDArray[np.number], begin: int, m: int) -> np.number | int:
        k = m // 2
        upper = select_value(a_sorted, begin, begin + m, begin + k)
        if m % 2 == 1:
            return upper
        lower = _largest_ahead(a_sorted, begin, k)
        if ticks:
            return _tick_pair_average(int(lower), int(upper))
        average: np.number = _interpolate(lower, upper, 0.5)
        return average

    return middle


@njit_stable(name="tick_pair_average")
def _tick_pair_average(lower: int, upper: int) -> int:
    """The mean of two ticks cut towards zero, exact over the whole int64 range.

    ``(a & b) + ((a ^ b) >> 1)`` is ``floor((a + b) / 2)`` without the
    overflow of ``a + b``; an odd sum (low bit of ``a ^ b``) is cut back
    towards zero.
    """
    q = (lower & upper) + ((lower ^ upper) >> 1)
    cut: int = cut_towards_zero_c(q, (lower ^ upper) & 1 != 0)
    return cut


@functools.lru_cache(maxsize=4)
def _median_reduce_group_factory(ticks: bool, nans: bool) -> Callable[..., None]:
    """The median of one group of the placed values; ``ticks`` (int64 ticks,
    NaT as missing value) and ``nans`` (leave missing values out) are closure
    flags."""
    middle = _middle_factory(ticks)
    count_valid_nan = count_valid_nan_factory(ticks)

    @njit_stable(name=f"{'nan' if nans else ''}{'tick_' if ticks else ''}median_reduce_group")
    def reduce_group(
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
            m = count_valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = middle(buf, 0, m)
        elif ticks:
            if has_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = middle(a_sorted, starts[g], counts[g])
        else:
            # a nan poisons the group: a nan of the kind of the values, so
            # that real values in a complex dtype answer nan+0j
            m = count_valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = a_sorted[starts[g]] * np.nan
            else:
                out[g] = middle(a_sorted, starts[g], m)

    return reduce_group


@njit_stable(name="quantile_at")
def _quantile_at(a_sorted: npt.NDArray[np.number], begin: int, m: int, q: float, method: str) -> np.number:
    """The quantile ``q`` of ``a_sorted[begin:begin+m]``, interpolated between
    its neighbours as numpy does (all five methods)."""
    lower_index, upper_index, gamma = _rank_positions(q, m, method)
    upper = select_value(a_sorted, begin, begin + m, begin + upper_index)
    if lower_index == upper_index:
        return upper
    lower = _largest_ahead(a_sorted, begin, upper_index)
    between: np.number = _interpolate(lower, upper, gamma)
    return between


# 2**63 as a uint64: the offset of ``_bias_tick``
_SIGN_BIT = np.uint64(9223372036854775808)


@njit_stable(name="bias_tick")
def _bias_tick(tick: int) -> np.uint64:
    """``tick + 2**63`` as a uint64 (order-preserving; the distance of two is
    exact).  Built from two halves: a cast of a negative int64 is refused by numpy."""
    if tick >= 0:
        return np.uint64(tick) + _SIGN_BIT
    # (tick + 2**63 - 1 + 1: the first sum is -1 at the least, the second 0)
    return np.uint64(tick + 9223372036854775807 + 1)


@njit_stable(name="unbias_tick")
def _unbias_tick(biased: np.uint64) -> int:
    """The inverse of ``_bias_tick``; taken one short and one added, since
    2**63 does not fit int64."""
    if biased >= _SIGN_BIT:
        return int(np.int64(biased - _SIGN_BIT))
    return -int(np.int64(_SIGN_BIT - biased - np.uint64(1))) - 1


@njit_stable(name="multiply_words")
def _multiply_words(a: np.uint64, b: np.uint64) -> tuple[np.uint64, np.uint64]:
    """The 128-bit product of two uint64 as (high, low), from the products of
    their 32-bit words; the shifts drop high bits on purpose."""
    word = np.uint64(32)
    mask = np.uint64(0xFFFFFFFF)
    a_high, a_low = a >> word, a & mask
    b_high, b_low = b >> word, b & mask
    low_low = a_low * b_low
    high_low = a_high * b_low
    low_high = a_low * b_high
    middle = (low_low >> word) + (high_low & mask) + (low_high & mask)
    low = (low_low & mask) | (middle << word)
    high = a_high * b_high + (high_low >> word) + (low_high >> word) + (middle >> word)
    return high, low


@njit_stable(name="interpolate_ticks")
def _interpolate_ticks(lower: int, upper: int, gamma: float) -> int:
    """``lower + (upper - lower) * gamma`` exactly, the fraction of a tick cut
    towards zero (the result of ``exact.interpolate_ticks``, in 64-bit words).

    ``gamma`` outside [0, 1] or nan: ``ValueError``.  0, 1 and 0.5 answer the
    ends and ``_tick_pair_average``; else ``gamma = mantissa * 2**-shift`` and
    the product with the exact uint64 distance is held in two words.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(INTERPOLATION_FRACTION_OUT_OF_RANGE)
    if gamma == 0.0:
        return lower
    if gamma == 1.0:
        return upper
    if gamma == 0.5:
        return _tick_pair_average(lower, upper)
    # 0 < gamma < 1: mantissa below 2**53, shift at least 53
    fraction, exponent = math.frexp(gamma)
    mantissa = np.uint64(fraction * 9007199254740992.0)
    shift = 53 - exponent
    biased_lower, biased_upper = _bias_tick(lower), _bias_tick(upper)
    descending = biased_upper < biased_lower
    distance = biased_lower - biased_upper if descending else biased_upper - biased_lower
    high, low = _multiply_words(distance, mantissa)
    zero = np.uint64(0)
    one = np.uint64(1)
    if shift >= 128:
        whole = zero
        has_remainder = (high | low) != zero
    elif shift >= 64:
        cut = np.uint64(shift - 64)
        whole = high >> cut
        has_remainder = low != zero or (high & ((one << cut) - one)) != zero
    else:
        cut = np.uint64(shift)
        whole = (low >> cut) | (high << (np.uint64(64) - cut))
        has_remainder = (low & ((one << cut) - one)) != zero
    if descending:
        # down from lower: the floor is one further down where a fraction is left
        floor = _unbias_tick(biased_lower - whole - (one if has_remainder else zero))
    else:
        floor = _unbias_tick(biased_lower + whole)
    interpolated: int = cut_towards_zero_c(floor, has_remainder)
    return interpolated


@njit_stable(name="tick_quantile_at")
def _quantile_at_ticks(a_sorted: npt.NDArray[np.int64], begin: int, m: int, q: float, method: str) -> int:
    """The quantile of the ticks: the exact value between the two ticks
    around the position, cut towards zero, so the quantile at 0.5 is the
    median.  Deviates from numpy's (numpy/numpy#33692).
    """
    lower_index, upper_index, gamma = _rank_positions(q, m, method)
    upper = int(select_value(a_sorted, begin, begin + m, begin + upper_index))
    if lower_index == upper_index:
        return upper
    lower = int(_largest_ahead(a_sorted, begin, upper_index))
    return _interpolate_ticks(lower, upper, gamma)


@functools.lru_cache(maxsize=4)
def _quantile_reduce_group_factory(nans: bool, scale: float) -> Callable[..., None]:
    """The quantile of one group; ``scale`` turns the argument into a
    quantile (0.01 for the percentile)."""
    unit = "percentile" if scale != 1.0 else "quantile"
    count_valid_nan = count_valid_nan_factory(False)

    @njit_stable(name=f"{'nan' if nans else ''}{unit}_reduce_group")
    def reduce_group(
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
            m = count_valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = _quantile_at(buf, 0, m, q * scale, method)
        else:
            # a nan of the kind of the values poisons the group, as in the median
            m = count_valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = a_sorted[starts[g]] * np.nan
            else:
                out[g] = _quantile_at(a_sorted, starts[g], m, q * scale, method)

    return reduce_group


@functools.lru_cache(maxsize=2)
def _tick_quantile_reduce_group_factory(nans: bool) -> Callable[..., None]:
    """The quantile of one group of ticks; plain: a NaT tick poisons the
    group; nan: NaT left out."""
    count_valid_nan = count_valid_nan_factory(True)

    @njit_stable(name=f"{'nan' if nans else ''}tick_quantile_reduce_group")
    def reduce_group(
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
            m = count_valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = _quantile_at_ticks(buf, 0, m, q, method)
        else:
            if has_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = _quantile_at_ticks(a_sorted, starts[g], counts[g], q, method)

    return reduce_group


# ns per value of the sequential selection: 7-8 ns over groups of 500 and more,
# more over smaller ones; a low figure keeps small calls sequential
NS_PER_VALUE_SELECT = 8.0


def _selection_scratch_factory(nans: bool) -> ScratchFactory:
    """A buffer for the nan variant (it filters missing values into it), none for the plain one."""
    return block_scratch if nans else no_scratch


_tick_median_driver_factory, _tick_median_mt_driver_factory = group_driver_factories(
    "tick_median",
    lambda nans: _median_reduce_group_factory(True, nans),
    _selection_scratch_factory,
    NS_PER_VALUE_SELECT,
)
_median_driver_factory, _median_mt_driver_factory = group_driver_factories(
    "median", lambda nans: _median_reduce_group_factory(False, nans), _selection_scratch_factory, NS_PER_VALUE_SELECT
)
_tick_quantile_driver_factory, _tick_quantile_mt_driver_factory = group_driver_factories(
    "tick_quantile", _tick_quantile_reduce_group_factory, _selection_scratch_factory, NS_PER_VALUE_SELECT
)
_quantile_driver_factory, _quantile_mt_driver_factory = group_driver_factories(
    "quantile", lambda nans: _quantile_reduce_group_factory(nans, 1.0), _selection_scratch_factory, NS_PER_VALUE_SELECT
)
# the percentile takes its argument in percent
_percentile_driver_factory, _percentile_mt_driver_factory = group_driver_factories(
    "percentile",
    lambda nans: _quantile_reduce_group_factory(nans, 0.01),
    _selection_scratch_factory,
    NS_PER_VALUE_SELECT,
)


tick_median_k = build_custom_kernel(
    "tick_median",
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
    # the temporal input runs the kernel of the ticks
    tick=TickKernel(tick_median_k),
)


tick_quantile_k = build_custom_kernel(
    "tick_quantile",
    driver_factory=_tick_quantile_driver_factory,
    mt_driver_factory=_tick_quantile_mt_driver_factory,
    rule=rule_int64,
    fill_default=0,
    doc="Quantile of the ticks of every group, the exact value cut towards zero - the tick of a NaT poisons its group, and the nan form leaves it out",
)


quantile_k = build_custom_kernel(
    "quantile",
    driver_factory=_quantile_driver_factory,
    mt_driver_factory=_quantile_mt_driver_factory,
    rule=rule_float,
    fill_default=np.nan,
    doc="Quantile of the values of every group",
    tick=TickKernel(tick_quantile_k),
)


percentile_k = build_custom_kernel(
    "percentile",
    driver_factory=_percentile_driver_factory,
    mt_driver_factory=_percentile_mt_driver_factory,
    rule=rule_float,
    fill_default=np.nan,
    doc="Percentile of the values of every group - the quantile in percent",
    tick=TickKernel(tick_quantile_k, scale=0.01),
)


KERNELS = {
    "median": median_k,
    "quantile": quantile_k,
    "percentile": percentile_k,
}
