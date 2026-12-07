"""The dtype rules of the kernels: the dtype of the result and of the accumulation
for the type of the values, resolved at compile time.
"""

from typing import Any, cast

import numba as nb
import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def complex_less(x: Any, y: Any) -> bool:
    """The ordering every reduction kernel of this package compares with.

    Plain ``<`` for real values; complexes lexicographically (the real part
    first, the imaginary one on a tie), compared per part with ordinary float
    comparisons rather than a total order - so a nan in either part is
    incomparable, and ``1+nanj < 2+1j`` is False.

    A jitted function with an ``isinstance`` branch rather than an overload -
    measured, the call is not what the group loop costs (1.1ms vs 1.3ms with an
    inlined overload).  The test names what numba can name: the python class
    ``complex`` is complex128 there, so ``np.complex64`` has to be spelled out
    as well, and the abstract ``np.complexfloating`` cannot be named at all -
    numba types the classes of an ``isinstance`` tuple as constants, and numpy
    refuses that one as a dtype, which would take the whole reduction down.

    Disk cached like its callers - numba cannot resolve an uncached callee from
    cached caller code at all (the loaded module dies on a NULL ``descr`` in
    ``NRT_adapt_ndarray_to_python``).  It is therefore not inlined, which the
    kernels account for by resolving the comparison into a local variable
    before the select expression instead of calling inside it.
    """
    if isinstance(x, (complex, np.complex64)) and isinstance(y, (complex, np.complex64)):
        if x.real < y.real:
            return not (np.isnan(x.imag) or np.isnan(y.imag))
        if x.real == y.real:
            # numba's compare is already a bool, only numpy's stub answers
            # np.bool_ - the call is a no-op in compiled code
            return bool(x.imag < y.imag)
        return False
    if isinstance(x, (complex, np.complex64)) or isinstance(y, (complex, np.complex64)):
        raise TypeError("can not compare float with complex")
    less: bool = x < y
    return less


# ---------------------------------------------------------------------------
# compile-time dtype rules - run inside the overload builders on numba types,
# returning the (out_dtype, aux_dtype) pair of np.dtypes


def _as_np_dtype(a_type: nb.types.Type) -> np.dtype:
    """The np.dtype of the numba array type an overload builder sees."""
    # only the numba type of the value array is handed in - the type lattice
    # has no named ancestor of ArrayCTypes that carries dtype
    array_type = cast("nb.types.ArrayCTypes", a_type)
    return nb.np.numpy_support.as_dtype(array_type.dtype)


def rule_same(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """min/max/first/last: the input dtype passes through."""
    dt = _as_np_dtype(a_type)
    return dt, dt


def rule_sum(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """sum and the running sums: narrow integers widen to the int64/uint64 of
    their own sign.  The njit-kernel approximation - the python-level
    ``aggregate()`` keeps the value-count-dependent overflow guesses of the
    ladder, which cannot be resolved at compile time."""
    dt = _as_np_dtype(a_type)
    if dt == np.dtype(np.uint64):
        return dt, dt
    if dt.kind == "u":
        return np.dtype(np.uint64), np.dtype(np.uint64)
    if dt.kind in "ib":
        return np.dtype(np.int64), np.dtype(np.int64)
    return dt, dt


def rule_widen_int(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """prod and cumprod: integers widen to the accumulator of their own sign
    (int64 for signed and bool, uint64 for unsigned, whose uint64 stays),
    everything else passes through - matching the python-level rules."""
    dt = _as_np_dtype(a_type)
    if dt.kind == "u":
        return np.dtype(np.uint64), np.dtype(np.uint64)
    if dt.kind in "ib":
        return np.dtype(np.int64), np.dtype(np.int64)
    return dt, dt


def rule_float(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """mean/median/trapezoid: inexact input and the durations keep their dtype
    (a timedelta64 mean is a timedelta64, like numpy's mean), otherwise
    everything widens to float64."""
    dt = _as_np_dtype(a_type)
    out = dt if dt.kind in "fcm" else np.dtype(np.float64)
    return out, out


def rule_real_float(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """var/std: real float passes through, complex input yields the real
    counterpart (complex64 -> float32), integers/bools widen to float64.
    The auxiliary dtype is the deviation-sum accumulator, which stays complex
    for complex input and widens like the running mean."""
    dt = _as_np_dtype(a_type)
    if dt.kind == "f":
        out = dt
    elif dt.kind == "c":
        out = np.dtype(dt.char.lower())
    else:
        out = np.dtype(np.float64)
    return out, np.result_type(dt, np.float64)


def rule_sumofsquares(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """sumofsquares: like var/std, but integers widen to the exact integral
    accumulator (int64 for signed and bool, uint64 for unsigned, whose squares
    leave the signed range)."""
    dt = _as_np_dtype(a_type)
    if dt.kind == "f":
        out = dt
    elif dt.kind == "c":
        out = np.dtype(dt.char.lower())
    elif dt.kind == "u":
        out = np.dtype(np.uint64)
    else:
        out = np.dtype(np.int64)
    return out, out


def rule_bool(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    out = np.dtype(np.bool_)
    return out, out


def rule_object(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    """array: the result is a sequence per group, carried as an object-dtype
    collection of the sequences themselves - not numbers."""
    out = np.dtype(object)
    return out, out


def rule_int64(a_type: nb.types.Type) -> tuple[np.dtype, np.dtype]:
    out = np.dtype(np.int64)
    return out, out
