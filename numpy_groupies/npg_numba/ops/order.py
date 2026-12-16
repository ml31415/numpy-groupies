"""The order statistics: ``median``, ``quantile`` and ``percentile`` select the
value at a rank from the block of every group (O(n) on average) instead of
sorting it.

The answers have the dtype of the input - a number of the values' dtype, an
integer tick - and where the stubs of numpy know no element type (the element
is ``Any`` there, and ``typing.cast`` is not compiled in nopython mode) the
few places that read such an element state the type of the local instead.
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

# the two neighbours of a median or a quantile are of one dtype, a type of the
# values that reach the selections: constrained, the interpolation is checked
# once per type, and where the branch on the 64-bit integers narrows the
# lower one, the upper one is an integer of the same constraint
_Neighbour = TypeVar("_Neighbour", np.bool_, np.int64, np.uint64, np.integer, np.floating, np.complexfloating)


@njit_stable
def _words(value: int | np.integer) -> tuple[np.int64, np.int64]:
    """The high and the low 32 bits of a 64-bit integer, as int64 - the value
    is ``high * 2**32 + low`` for a signed and an unsigned one alike."""
    return np.int64(value >> 32), np.int64(value & 0xFFFFFFFF)


@njit_stable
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


@njit_stable
def _middle_of_words(lower: int | np.integer, upper: int | np.integer) -> float:
    """``(lower + upper) / 2`` of two 64-bit integers, rounded to a float once:
    the sum may leave the range of the integers - the halves of the sums of
    the words are exact floats, their sum rounds once."""
    lower_high, lower_low = _words(lower)
    upper_high, upper_low = _words(upper)
    return np.float64(lower_high + upper_high) * 2147483648.0 + np.float64(lower_low + upper_low) * 0.5


@njit_stable(name="interpolate")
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
        diff: float | np.number = _difference_of_words(lower, upper)
    else:
        # the 1.0 promotes the narrower integers to float64, like np.quantile
        # promotes - the subtraction in their own dtype overflows (int8
        # 100 - (-100)), in float64 it is exact
        diff = upper * 1.0 - lower * 1.0
        if not np.isfinite(diff):
            # two floats further apart than the largest float, or an infinite
            # one: the difference overflows, the weighted sum of the two does
            # not - and it is the infinite one where one is
            weighted: np.number = lower * (1.0 - gamma) + upper * gamma
            return weighted
    # numpy's own ``_lerp`` branches: below a half the answer grows from the
    # lower value, from a half on it shrinks from the upper one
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
    """the middle value(s) of the block at ``a_sorted[begin:begin+m]``.

    No sorting: the wanted element is selected in place, the median does not
    care about the order the selection leaves.

    An even group takes the mean of the two middles, and the two flavours
    differ in it: the numbers take the middle the quantile takes
    (``_interpolate``, a float - summing in their own dtype overflows, int64
    2**62 + 2**62, and adds bool as a logical or), the ticks keep an exact
    int64 mean, cut towards zero (``_tick_pair_average``), where a pair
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
        lower = _largest_ahead(a_sorted, begin, k)
        if ticks:
            # the ticks are integers - the exact mean of two of them is one
            return _tick_pair_average(int(lower), int(upper))
        # the middle of the two middles, as the quantile takes it - exact for
        # the 64-bit integers, no overflow at the ends of the floats
        average: np.number = _interpolate(lower, upper, 0.5)
        return average

    return middle


@njit_stable(name="tick_pair_average")
def _tick_pair_average(lower: int, upper: int) -> int:
    """The exact mean of two ticks, cut towards zero like numpy's median of
    durations - a tick; the middle of two numbers is a float, taken of their
    words (``_middle_of_words``).

    No plain sum: two ticks of one end of the int64 range sum past it, the
    wraparound would answer a tick of no value of the group.  From the bits
    instead - ``a & b`` are the shared bits (in the mean once), ``a ^ b`` the
    differing ones (halved, and the shift of a negative number floors like
    the mean asks) - so ``q = (a & b) + ((a ^ b) >> 1)`` is
    ``floor((a + b) / 2)`` over the whole int64 range, in either order of the
    two (the bits do not tell them apart).  An odd sum leaves a
    half (the low bit of ``a ^ b`` is the sum's parity), which the cut takes
    back towards zero (``exact.cut_towards_zero``).  Measured against a python
    ``Fraction`` over the corners of int64 and the halves (test_temporal, the
    bare kernel of the tick median).
    """
    q = (lower & upper) + ((lower ^ upper) >> 1)
    cut: int = cut_towards_zero_c(q, (lower ^ upper) & 1 != 0)
    return cut


@functools.lru_cache(maxsize=4)
def _median_reduce_group_factory(ticks: bool, nans: bool) -> Callable[..., None]:
    """the median of one group of the placed values.

    One body with two closure flags - the flavours (numbers/ticks) and the
    variants (plain/nan) - compiled into the four combinations, the branches
    that do not belong to the call not even typed.  The flavours differ in
    the middle of the block and in the missing value, the variants in what a
    missing value does to the group.  The signature is the one of every
    ``reduce_group`` of ``_group_drivers``: ``buf`` is the scratch of the nan
    variant, and the median has no argument of its own to find in ``extra``.
    """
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
            # the nan variant: the missing values are left out, a group of
            # nothing but them keeps the fill value
            m = count_valid_nan(g, a_sorted, counts, starts, buf)
            if m == 0:
                out[g] = fill_value
            else:
                out[g] = middle(buf, 0, m)
        elif ticks:
            # the plain variant of the ticks: a NaT tick takes the group over,
            # the answer of such a group is the NaT of the unit
            if has_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = middle(a_sorted, starts[g], counts[g])
        else:
            # the plain variant of the numbers: a nan poisons the group - the
            # poison is shaped like the output (a plain nan in a complex
            # column would leave its imaginary part at zero), so the cell's
            # fill value of the output dtype is multiplied by nan
            m = count_valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = out[g] * np.nan
            else:
                out[g] = middle(a_sorted, starts[g], m)

    return reduce_group


@njit_stable(name="quantile_at")
def _quantile_at(a_sorted: npt.NDArray[np.number], begin: int, m: int, q: float, method: str) -> np.number:
    """the quantile q of the block at ``a_sorted[begin:begin+m]``.

    The virtual index q * (m - 1) names the position between two of the
    values, the two around it are interpolated the way numpy does.  All five
    methods of numpy run here - the branch on the method happens once per
    group, and a group costs far more than the branch.
    """
    lower_index, upper_index, gamma = _rank_positions(q, m, method)
    upper = select_value(a_sorted, begin, begin + m, begin + upper_index)
    if lower_index == upper_index:
        # the quantile is one of the values of the group
        return upper
    # the value below: the largest of the elements the selection left in
    # front of the one it picked - the ones below it
    lower = _largest_ahead(a_sorted, begin, upper_index)
    # the value between the two, the rule of every backend
    between: np.number = _interpolate(lower, upper, gamma)
    return between


# the sign bit of an int64, as the uint64 it is: the offset that takes the ticks
# into the order of the uint64 (``_bias_tick``)
_SIGN_BIT = np.uint64(9223372036854775808)


@njit_stable(name="bias_tick")
def _bias_tick(tick: int) -> np.uint64:
    """The tick as a uint64 of the same order: ``tick + 2**63``, which takes
    the smallest tick to zero and the largest to 2**64 - 1, so the difference
    of two of them is their exact distance.  Spelled out in two halves, each
    inside the range of its own arithmetic - not as a cast of the int64,
    which keeps the bits in compiled code and is refused by numpy for a
    negative number, and whose order is not the one of the ticks."""
    if tick >= 0:
        return np.uint64(tick) + _SIGN_BIT
    # (tick + 2**63 - 1 + 1: the first sum is -1 at the least, the second 0)
    return np.uint64(tick + 9223372036854775807 + 1)


@njit_stable(name="unbias_tick")
def _unbias_tick(biased: np.uint64) -> int:
    """The tick a uint64 of ``_bias_tick`` stands for, ``biased - 2**63`` -
    below the sign bit the distance to it is 1 to 2**63, one more than an
    int64 holds at the far end, so it is taken one short and the one added
    after."""
    if biased >= _SIGN_BIT:
        return int(np.int64(biased - _SIGN_BIT))
    return -int(np.int64(_SIGN_BIT - biased - np.uint64(1))) - 1


@njit_stable(name="multiply_words")
def _multiply_words(a: np.uint64, b: np.uint64) -> tuple[np.uint64, np.uint64]:
    """The 128-bit product of two uint64 - any two, every bit a digit - as
    its high and its low 64 bits: from the four products of their 32-bit
    words, each exact in a uint64, and the carries of the middle words (their
    sum stays below 3 * 2**32, the high word below 2**64 as the product does).
    The shifts out of the low word drop their high bits on purpose."""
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
    """The tick a fraction ``gamma`` of the way from ``lower`` to ``upper``,
    the exact ``lower + (upper - lower) * gamma`` with its fraction of a tick
    cut towards zero - the compiled twin of ``exact.interpolate_ticks``.

    Exact for every pair of int64 ticks, in either order, and every float
    ``gamma`` in [0, 1]; a ``gamma`` outside, or a nan, is refused with the
    ``ValueError`` of the python twin.  The ends answer the two ticks, the
    middle the one of the median, bit for bit (``_tick_pair_average``).  In
    between the float is ``mantissa * 2**-shift`` with a mantissa of 53 bits,
    the distance of the two ticks is exact as a uint64 (up to 2**64 - 1), so
    their product is an integer of at most 117 bits, held in two words, and
    the shift splits it into the whole ticks and whether a fraction is left.
    The whole ticks lie between the two neighbours, so the tick they lead to
    is one again.  No step casts a signed tick into the unsigned words or
    wraps around: the arithmetic answers the same on numpy's scalars of fixed
    width where nothing is compiled (``NUMBA_DISABLE_JIT=1``).
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(INTERPOLATION_FRACTION_OUT_OF_RANGE)
    if gamma == 0.0:
        return lower
    if gamma == 1.0:
        return upper
    if gamma == 0.5:
        return _tick_pair_average(lower, upper)
    # a gamma strictly between 0 and 1 has a fraction in [0.5, 1) and an
    # exponent of zero or less: the mantissa is an integer below 2**53, exact
    # in a float, and the shift 53 at least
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
        # down from the lower tick: the floor lies one further down where a
        # fraction is left - and not below the upper tick
        floor = _unbias_tick(biased_lower - whole - (one if has_remainder else zero))
    else:
        floor = _unbias_tick(biased_lower + whole)
    interpolated: int = cut_towards_zero_c(floor, has_remainder)
    return interpolated


@njit_stable(name="tick_quantile_at")
def _quantile_at_ticks(a_sorted: npt.NDArray[np.int64], begin: int, m: int, q: float, method: str) -> int:
    """The quantile q of the ticks of the block at ``a_sorted[begin:begin+m]``.

    The rule of the mean and the median of temporal values: the exact value
    between the two ticks around the position, its fraction of a tick cut
    towards zero (``_interpolate_ticks``), so the quantile at a half is the
    median.  numpy's own quantile of durations anchors at the upper tick from
    a half on and truncates a float product there (numpy/numpy#33692); the
    package does not follow it.  ``lower``, ``higher``, ``nearest`` (halves to
    even) and ``midpoint`` name the neighbours in numpy's way.
    """
    lower_index, upper_index, gamma = _rank_positions(q, m, method)
    upper = int(select_value(a_sorted, begin, begin + m, begin + upper_index))
    if lower_index == upper_index:
        # the quantile is one of the ticks of the group
        return upper
    # the tick below: the largest of the elements the selection left in
    # front of the one it picked
    lower = int(_largest_ahead(a_sorted, begin, upper_index))
    return _interpolate_ticks(lower, upper, gamma)


@functools.lru_cache(maxsize=4)
def _quantile_reduce_group_factory(nans: bool, scale: float) -> Callable[..., None]:
    """the quantile of one group of the placed values, the nan values of the
    group left out by the nan variant.

    ``scale`` is the unit of the argument: the percentile takes it in percent
    and scales it down before it reaches the selection.
    """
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
            m = count_valid_plain(g, a_sorted, counts, starts)
            if m == 0:
                out[g] = out[g] * np.nan
            else:
                out[g] = _quantile_at(a_sorted, starts[g], m, q * scale, method)

    return reduce_group


@functools.lru_cache(maxsize=2)
def _tick_quantile_reduce_group_factory(nans: bool) -> Callable[..., None]:
    """The quantile of one group of the ticks, the exact value cut towards
    zero (``_interpolate_ticks``).

    The plain variant takes the group over like the plain variant of the
    numbers takes the group of a nan over; the nan variant leaves the NaT
    tick out, as every nan variant leaves the nan out.
    """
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
            # plain ticks: a NaT tick takes the group over, the answer of
            # such a group is the NaT of the unit
            if has_nat_tick(a_sorted, starts[g], counts[g]):
                out[g] = NAT_TICK
            else:
                out[g] = _quantile_at_ticks(a_sorted, starts[g], counts[g], q, method)

    return reduce_group


# the cost per value of the sequential selection (see ``grouped.drivers``):
# 7 to 8 ns over groups of 500 values and more, more over smaller ones - the
# cheaper end, so a small call stays sequential rather too long than too short
NS_PER_VALUE_SELECT = 8.0


def _selection_scratch_factory(nans: bool) -> ScratchFactory:
    """the scratch of the selections: the nan variant filters the missing
    values out into a buffer of its own, the plain one needs none"""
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
    # the numeric median's drivers with the tick bodies: the exact int64
    # middle, and the NaT tick as the missing value - the answer stays on the
    # tick grid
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
    doc="Quantile of the ticks of every group, the exact value cut towards zero - the tick of a NaT poisons its group, and the nan form leaves it out",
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
    # the drivers of the quantile, with the argument scaled down: the
    # percentile is the quantile in percent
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
