"""The moments of integers and flags from the exact sum of every group: the
drivers of skew and kurt for them, in two passes over the values.

Pass 1 counts the values of every group and sums them exactly.  Between the
passes every group gets ``S = n * q + r``, ``q`` the floor of its mean and
``0 <= r < n``.  Pass 2 forms ``t = n * x - S = n * (x - q) - r`` of every
value exactly, rounds it to float64 once and adds up ``t**2`` and ``t**k``,
each sum with the rounding errors of its additions beside it (Knuth's
two-sum).  ``t`` is ``n`` times the deviation of the value from the mean: the
moments are ratios of the sums in which the scale cancels, so no value is
divided.

64-bit values are read as their order bits (``order_bits``): uint64 as they
are, int64 with the sign bit flipped, so that one unsigned arithmetic serves
both - their sums of two words, the floor of their mean and the distance of
two of them are exact uint64.  Values of 32 bits or fewer add up in one word.

``t`` is formed in int64 where the span of the values of the call times the
largest count of a group lets it, else in int64 for a value within the bounds
its group holds and in two words beyond them.

The state of a group is one row of eight words, 64 bytes: every value reads
and writes one row per pass.  The parallel driver counts and sums the chunks
into tallies of their own and folds them exactly, centres the groups once, and
adds the power sums of the chunks in chunk order: the last bits differ from
the sequential result, as for floats.  Its state of a chunk is two arrays of
four words, the tallies and the sums, each zeroed by the thread that writes
it, and pass 2 reads the centre where the fold left it: no thread writes a
line another thread reads in the same pass.  A line handed from one thread
to another costs where the two run on distant cores.
"""

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.functions import ExtraSlot
from numpy_groupies.npg_numba.hints import align_function_and_loops, unlikely
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.npg_numba.kernel.build import _FAULT_NEGATIVE, _FAULT_TOO_LARGE, IntegerDrivers, _raise_fault
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import read_itemsize, resolve_max_groups
from numpy_groupies.npg_numba.mt import MachineLimits, mt_thread_plan
from numpy_groupies.npg_numba.words import (
    _bits_of_int64,
    _int64_of_bits,
    bias_int64,
    divide_words_in_halves,
    round_scaled_distance,
)
from numpy_groupies.validation import INT64_MAX, check_size_fits_memory, count_groups

_ALL_BITS = np.uint64(2**64 - 1)
_ZERO = np.uint64(0)
_ONE = np.uint64(1)

# the words of the row of a group: pass 1 counts its values into ``_N`` and
# sums them into ``_LOW`` and ``_HIGH``, the centre turns the sum into the
# floor of the mean ``_Q`` (in order bits) and the remainder ``_R``, and pass
# 2 adds the sums of ``t**2`` and ``t**k`` and the errors of their additions,
# as float64, from the word ``_SUMS`` on
_N, _LOW, _HIGH = 0, 1, 2
_Q, _R = 1, 2
_SUMS = 3
_ROW_WORDS = 8
# the order of the four sums
_SQUARES, _POWERS, _SQUARES_ERROR, _POWERS_ERROR = 0, 1, 2, 3
# the words of a group in the tallies and in the sums of a chunk of the
# parallel driver: the words of its row up to ``_R``, and its four sums
_CHUNK_WORDS = 4
# the columns of the bounds of a group: the order bits of its values whose ``t`` int64 holds
_LOWEST, _HIGHEST = 0, 1
# the rows of a call whose sums of values of 32 bits or fewer int64 holds
_NARROW_ROWS = 2**31
# the bytes of a word of the state
_WORD_BYTES = 8


# no body of its own: numba compiles the implementation of its overload for the
# argument types
def is_narrow(a: npt.NDArray[np.integer]) -> bool:
    """Whether the values are flags or integers of 32 bits or fewer: their
    sums of fewer than 2**31 values stay within int64, and so does every ``t``."""
    raise NotImplementedError


@register_overload(is_narrow)
def _is_narrow_overload(a: npt.NDArray[np.integer]) -> Callable[..., bool]:
    # the type of the array in the typing of the overload - the checker knows
    # no attribute of a numba type
    a_type: Any = a
    values_type: Any = a_type.dtype
    narrow = not isinstance(a_type.dtype, nb.types.Integer) or values_type.bitwidth <= 32

    def _impl(a: npt.NDArray[np.integer]) -> bool:
        return narrow

    return _impl


def order_bits(val: float) -> np.uint64:
    """An integer or a flag as a uint64 in the same order, whose difference
    to another is their exact difference modulo 2**64: a uint64 as it is,
    any other value as its int64 with the sign bit flipped."""
    raise NotImplementedError


@register_overload(order_bits)
def _order_bits_overload(val: float) -> Callable[..., np.uint64]:
    if val == nb.types.uint64:

        def _impl_uint64(val: float) -> np.uint64:
            return np.uint64(val)

        return _impl_uint64

    def _impl_signed(val: float) -> np.uint64:
        return bias_int64(int(val))

    return _impl_signed


def _tally_pass_factory(narrow: bool) -> Callable[..., Any]:
    """Pass 1: the count and the exact sum of every group into its row, with
    the faults of the labels as the loop of ``build_kernel`` returns them.
    Values of 32 bits or fewer add up in the low word, as int64 bits; the
    others in two words, as order bits, and their smallest and largest order
    bits are tracked: they decide how pass 2 forms ``t``."""

    def tally_pass(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        rows: npt.NDArray[np.uint64],
        n_groups: int,
        skip_negative_idx: bool,
    ) -> tuple[int, np.uint64, np.uint64]:
        align_function_and_loops()
        fault = 0
        smallest = _ALL_BITS
        largest = _ZERO
        for i in range(group_idx.shape[0]):
            ri = group_idx[i]
            if skip_negative_idx:
                if ri < 0:
                    continue
            elif unlikely(ri < 0):
                fault |= _FAULT_NEGATIVE
                continue
            if unlikely(ri >= n_groups):
                fault |= _FAULT_TOO_LARGE
                continue
            rows[ri, _N] += _ONE
            if narrow:
                # (a sum of int64 bits wraps as the int64 sum does)
                rows[ri, _LOW] += _bits_of_int64(int(a[i]))
            else:
                bits = order_bits(a[i])
                smallest = min(smallest, bits)
                largest = max(largest, bits)
                low = rows[ri, _LOW] + bits
                rows[ri, _LOW] = low
                # the carry, without a branch: half the additions of order
                # bits of int64 carry
                rows[ri, _HIGH] += np.uint64(low < bits)
        return fault, smallest, largest

    return njit_stable(tally_pass, name=f"exact_moments_{'narrow' if narrow else 'wide'}_tally_pass")


_narrow_tally_pass = _tally_pass_factory(True)
_wide_tally_pass = _tally_pass_factory(False)


@njit_stable(name="exact_moments_fold_tallies")
def _fold_tallies(rows: npt.NDArray[np.uint64], other: npt.NDArray[np.uint64], narrow: bool) -> None:
    """Add the counts and the sums of the rows of another chunk; exact, so the
    order of the chunks changes no bit.  A narrow sum is one word of int64
    bits, which carries into no other."""
    for g in range(rows.shape[0]):
        rows[g, _N] += other[g, _N]
        low = rows[g, _LOW] + other[g, _LOW]
        rows[g, _LOW] = low
        if not narrow:
            rows[g, _HIGH] += other[g, _HIGH] + np.uint64(low < other[g, _LOW])


@njit_stable(name="exact_moments_centre_groups")
def _centre_groups(rows: npt.NDArray[np.uint64], narrow: bool) -> int:
    """Between the passes: the floor of the mean (in order bits) and the
    remainder of every group in place of its sum; returns the largest count
    of a group."""
    max_count = 0
    for g in range(rows.shape[0]):
        n = int(np.int64(rows[g, _N]))
        if n == 0:
            continue
        max_count = max(max_count, n)
        if narrow:
            total = _int64_of_bits(rows[g, _LOW])
            floor = total // n
            rows[g, _Q] = bias_int64(floor)
            rows[g, _R] = np.uint64(total - floor * n)
        else:
            floor_bits, remainder = divide_words_in_halves(rows[g, _HIGH], rows[g, _LOW], rows[g, _N])
            rows[g, _Q] = floor_bits
            rows[g, _R] = remainder
    return max_count


@njit_stable
def is_span_within_int64(smallest: np.uint64, largest: np.uint64, max_count: int) -> bool:
    """Whether int64 holds every ``t = n * (x - q) - r`` of the call, of the
    order bits of its smallest and its largest value: ``|x - q|`` is at most
    their distance, ``n`` at most ``max_count``."""
    if max_count == 0:
        return True
    return bool(largest - smallest <= np.uint64((INT64_MAX - max_count) // max_count))


@njit_stable(name="exact_moments_bound_groups")
def _bound_groups(rows: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """For the checked pass 2: the order bits of the values of every group
    whose ``t`` int64 holds, ``n * |x - q| <= 2**63 - 1 - r``."""
    bounds = np.zeros((rows.shape[0], 2), np.uint64)
    for g in range(rows.shape[0]):
        n = np.int64(rows[g, _N])
        if n > 0:
            q = rows[g, _Q]
            limit = np.uint64((INT64_MAX - np.int64(rows[g, _R])) // n)
            bounds[g, _LOWEST] = q - limit if q >= limit else _ZERO
            bounds[g, _HIGHEST] = q + limit if q <= _ALL_BITS - limit else _ALL_BITS
    return bounds


@njit_stable
def fitting_deviation(bits: np.uint64, rows: npt.NDArray[np.uint64], ri: int) -> float:
    """``t = n * x - S`` of a value given by its order bits, whose ``t`` int64
    holds, rounded once to float64: the difference of the order bits wraps
    into the int64 of ``x - q``."""
    distance = _int64_of_bits(bits - rows[ri, _Q])
    return np.float64(distance * np.int64(rows[ri, _N]) - np.int64(rows[ri, _R]))


@njit_stable
def checked_deviation(bits: np.uint64, rows: npt.NDArray[np.uint64], bounds: npt.NDArray[np.uint64], ri: int) -> float:
    """``t = n * x - S`` of a value given by its order bits, rounded once to
    float64: in int64 within the bounds of its group, in two words beyond them."""
    if unlikely(bits < bounds[ri, _LOWEST] or bits > bounds[ri, _HIGHEST]):
        q = rows[ri, _Q]
        n = int(np.int64(rows[ri, _N]))
        r = int(np.int64(rows[ri, _R]))
        if bits >= q:
            return round_scaled_distance(False, bits - q, n, r)
        return round_scaled_distance(True, q - bits, n, r)
    return fitting_deviation(bits, rows, ri)


@njit_stable
def two_sum(total: float, x: float) -> tuple[float, float]:
    """``total + x`` rounded, and the error of that rounding exactly
    (Knuth's two-sum: no branch, whatever the magnitudes)."""
    rounded = total + x
    x_part = rounded - total
    return rounded, (total - (rounded - x_part)) + (x - x_part)


def _power_pass_factory(order: int, checked: bool, at: int) -> Callable[..., None]:
    """Pass 2: the sums of ``t**2`` and ``t**order`` of every group, each
    with the errors of its additions, into the words of ``sums`` from ``at``
    on: ``_SUMS`` in the rows of the sequential driver, 0 in the sums of a
    chunk.  The faults were raised after pass 1: a negative label left is a
    skipped row."""

    def power_pass(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        centres: npt.NDArray[np.uint64],
        sums: npt.NDArray[np.float64],
        bounds: npt.NDArray[np.uint64],
    ) -> None:
        align_function_and_loops()
        for i in range(group_idx.shape[0]):
            ri = group_idx[i]
            if ri < 0:
                continue
            bits = order_bits(a[i])
            if checked:
                t = checked_deviation(bits, centres, bounds, ri)
            else:
                t = fitting_deviation(bits, centres, ri)
            square = t * t
            power = square * t if order == 3 else square * square
            squares, squares_error = two_sum(sums[ri, at + _SQUARES], square)
            powers, powers_error = two_sum(sums[ri, at + _POWERS], power)
            sums[ri, at + _SQUARES] = squares
            sums[ri, at + _SQUARES_ERROR] += squares_error
            sums[ri, at + _POWERS] = powers
            sums[ri, at + _POWERS_ERROR] += powers_error

    kind = "checked" if checked else "fitting"
    return njit_stable(power_pass, name=f"exact_moments_power_pass_{order}_{kind}_at_{at}")


@njit_stable(name="exact_moments_fold_power_sums")
def _fold_power_sums(sums: npt.NDArray[np.float64], other: npt.NDArray[np.float64]) -> None:
    """Add the power sums of another chunk, with their errors."""
    for g in range(sums.shape[0]):
        squares, squares_error = two_sum(sums[g, _SQUARES], other[g, _SQUARES])
        powers, powers_error = two_sum(sums[g, _POWERS], other[g, _POWERS])
        sums[g, _SQUARES] = squares
        sums[g, _SQUARES_ERROR] += squares_error + other[g, _SQUARES_ERROR]
        sums[g, _POWERS] = powers
        sums[g, _POWERS_ERROR] += powers_error + other[g, _POWERS_ERROR]


def _integer_state_bytes(layout: StateLayout) -> int:
    """The bytes of the state per group: its row, or its tallies and sums in a chunk."""
    return _ROW_WORDS * _WORD_BYTES


def build_integer_drivers(name: str, order: int, finish: Callable[..., float]) -> IntegerDrivers:
    """The sequential and the parallel driver of the moment ``name`` of
    integers and flags, of both variants: ``finish(n, squares, powers,
    fill_value)``, compiled, is the moment of a group of ``n`` values from the
    sums of ``t**2`` and ``t**order``."""
    fitting_pass = _power_pass_factory(order, False, _SUMS)
    checked_pass = _power_pass_factory(order, True, _SUMS)
    fitting_chunk_pass = _power_pass_factory(order, False, 0)
    checked_chunk_pass = _power_pass_factory(order, True, 0)

    @njit_stable(name=f"{name}_integer_power_pass")
    def power_pass(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        rows: npt.NDArray[np.uint64],
        bounds: npt.NDArray[np.uint64],
        is_fitting: bool,
    ) -> None:
        """Pass 2 of the sequential driver, the fitting or the checked one:
        the sums share the row with the words of the group."""
        if is_fitting:
            fitting_pass(group_idx, a, rows, rows.view(np.float64), bounds)
        else:
            checked_pass(group_idx, a, rows, rows.view(np.float64), bounds)

    @njit_stable(name=f"{name}_integer_chunk_power_pass")
    def chunk_power_pass(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        centres: npt.NDArray[np.uint64],
        sums: npt.NDArray[np.float64],
        bounds: npt.NDArray[np.uint64],
        is_fitting: bool,
    ) -> None:
        """Pass 2 of a chunk of the parallel driver, the fitting or the checked one."""
        if is_fitting:
            fitting_chunk_pass(group_idx, a, centres, sums, bounds)
        else:
            checked_chunk_pass(group_idx, a, centres, sums, bounds)

    @njit_stable(name=f"{name}_integer_finish_pass")
    def finish_pass(
        centres: npt.NDArray[np.uint64], sums: npt.NDArray[np.float64], at: int, out_dtype: np.dtype, fill_value: float
    ) -> npt.NDArray[np.floating]:
        """The result array: the moment of every group from its sums and their
        errors, from the word ``at`` of ``sums`` on, the fill for a group
        without a value."""
        out = np.empty(centres.shape[0], out_dtype)
        for g in range(centres.shape[0]):
            squares = sums[g, at + _SQUARES] + sums[g, at + _SQUARES_ERROR]
            powers = sums[g, at + _POWERS] + sums[g, at + _POWERS_ERROR]
            out[g] = finish(np.int64(centres[g, _N]), squares, powers, fill_value)
        return out

    def driver(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot = 0,
    ) -> npt.NDArray[np.floating]:
        n_groups = resolve_max_groups(group_idx, n_groups_requested, read_itemsize(out_dtype))
        rows = np.zeros((n_groups, _ROW_WORDS), np.uint64)
        narrow = is_narrow(a) and group_idx.shape[0] < _NARROW_ROWS
        if narrow:
            fault, smallest, largest = _narrow_tally_pass(group_idx, a, rows, n_groups, skip_negative_idx)
        else:
            fault, smallest, largest = _wide_tally_pass(group_idx, a, rows, n_groups, skip_negative_idx)
        _raise_fault(fault, n_groups, skip_negative_idx)
        max_count = _centre_groups(rows, narrow)
        is_fitting = narrow or is_span_within_int64(smallest, largest, max_count)
        bounds = _bound_groups(rows) if not is_fitting else np.zeros((0, 2), np.uint64)
        power_pass(group_idx, a, rows, bounds, is_fitting)
        return finish_pass(rows, rows.view(np.float64), _SUMS, out_dtype, fill_value)

    driver_c = njit_stable(driver, name=f"{name}_integer_driver")

    def mt_driver(
        n_threads: int,
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.integer],
        n_groups_requested: int,
        out_dtype: np.dtype,
        aux_dtype: np.dtype,
        fill_value: float,
        skip_negative_idx: bool,
        extra: ExtraSlot,
        machine: MachineLimits,
        state_bytes: int,
    ) -> npt.NDArray[np.floating]:
        # (as the parallel driver of ``build_kernel``: ``count_groups``
        # inlined, the sequential driver where the plan keeps one thread)
        if n_groups_requested >= 0:
            check_size_fits_memory(group_idx, n_groups_requested, read_itemsize(out_dtype))
        n_groups = n_groups_requested if n_groups_requested >= 0 else count_groups(group_idx, read_itemsize(out_dtype))
        n_values = len(group_idx)
        threads = mt_thread_plan(n_groups, n_threads, n_values, state_bytes, machine)
        if threads < 2:
            return driver_c(group_idx, a, n_groups, out_dtype, aux_dtype, fill_value, skip_negative_idx)
        n_chunks = threads
        chunk = (n_values + n_chunks - 1) // n_chunks
        faults = np.zeros(n_chunks, np.int64)
        smallest_of = np.full(n_chunks, _ALL_BITS)
        largest_of = np.zeros(n_chunks, np.uint64)
        tallies_of = [np.empty((n_groups, _CHUNK_WORDS), np.uint64) for _ in range(n_chunks)]
        sums_of = [np.empty((n_groups, _CHUNK_WORDS), np.float64) for _ in range(n_chunks)]
        narrow = is_narrow(a) and n_values < _NARROW_ROWS
        for c in nb.prange(n_chunks):
            tallies_of[c][:] = 0
            start = c * chunk
            stop = min(start + chunk, n_values)
            if stop > start:
                if narrow:
                    faults[c], smallest_of[c], largest_of[c] = _narrow_tally_pass(
                        group_idx[start:stop], a[start:stop], tallies_of[c], n_groups, skip_negative_idx
                    )
                else:
                    faults[c], smallest_of[c], largest_of[c] = _wide_tally_pass(
                        group_idx[start:stop], a[start:stop], tallies_of[c], n_groups, skip_negative_idx
                    )
        tallies = tallies_of[0]
        for c in range(1, n_chunks):
            _fold_tallies(tallies, tallies_of[c], narrow)
        fault = faults[0]
        for c in range(1, n_chunks):
            fault |= faults[c]
        _raise_fault(fault, n_groups, skip_negative_idx)
        max_count = _centre_groups(tallies, narrow)
        is_fitting = narrow or is_span_within_int64(smallest_of.min(), largest_of.max(), max_count)
        bounds = _bound_groups(tallies) if not is_fitting else np.zeros((0, 2), np.uint64)
        # every chunk reads the centres where the fold left them and adds into
        # sums of its own
        for c in nb.prange(n_chunks):
            sums_of[c][:] = 0.0
            start = c * chunk
            stop = min(start + chunk, n_values)
            if stop > start:
                chunk_power_pass(group_idx[start:stop], a[start:stop], tallies, sums_of[c], bounds, is_fitting)
        for c in range(1, n_chunks):
            _fold_power_sums(sums_of[0], sums_of[c])
        return finish_pass(tallies, sums_of[0], 0, out_dtype, fill_value)

    mt_driver_c = njit_stable(mt_driver, name=f"{name}_integer_mt_driver", parallel=True)
    return IntegerDrivers(driver_c, mt_driver_c, _integer_state_bytes)
