"""The ordering of the values in the kernels: plain ``<``, and the ones numba
has none or only a slow one for - the complex values and the strings."""

from collections.abc import Callable
from typing import Any

import numba as nb
import numpy as np
import numpy.typing as npt
from llvmlite import ir as llvm_ir
from numba.core import cgutils

from numpy_groupies.npg_numba.jit import intrinsic_stable, njit_stable, register_overload
from numpy_groupies.validation import COMPLEX_NOT_COMPARABLE, is_string_dtype

# numba's own comparisons of two strings of numpy (``<``, ``==``) copy the
# whole string for every code point they read, and ``==`` turns both sides
# into strings of numba first - a test of a string against itself took time in
# the square of its width.  ``is_less`` compares strings by their code points
# instead, and the loops that order strings ask ``is_missing`` instead of
# ``v != v``.  (The select form of min and max keeps ``v != v``: the inlined
# call made it a tenth slower on floats; the strings of min, max, argmin and
# argmax have a scan of their own, which compares them where the arrays hold
# them: ``is_less_at``.)


def _store_code_points_definition(typingctx: Any, value: Any) -> tuple[Any, Callable[..., Any]]:
    """The typing and the code of ``_store_code_points``."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        slot = cgutils.alloca_once_value(builder, args[0])
        return builder.bitcast(slot, llvm_ir.IntType(32).as_pointer())

    return nb.types.CPointer(nb.types.uint32)(value), codegen


# the code points of a string of numpy, stored once on the stack of the caller:
# a pointer to them, valid while the caller runs
_store_code_points = intrinsic_stable(_store_code_points_definition)


def _point_at_code_points_definition(typingctx: Any, arr: Any, index: Any) -> tuple[Any, Callable[..., Any]]:
    """The typing and the code of ``_point_at_code_points``."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        arr_type, index_type = signature.args
        array = context.make_array(arr_type)(context, builder, args[0])
        position = context.cast(builder, args[1], index_type, nb.types.intp)
        item = cgutils.get_item_pointer(context, builder, arr_type, array, [position])
        return builder.bitcast(item, llvm_ir.IntType(32).as_pointer())

    return nb.types.CPointer(nb.types.uint32)(arr, index), codegen


# the code points of the string ``arr[index]`` where the array holds them: a
# pointer, no copy
_point_at_code_points = intrinsic_stable(_point_at_code_points_definition)


# the bytes of one code point of a string of numpy
_CODE_POINT_BYTES = np.dtype("U1").itemsize


def count_code_points(arr: npt.NDArray[np.str_]) -> int:
    """The number of code points every string of the array holds, the ``n`` of its dtype ``Un``.  Compiled
    code takes the overload below, which reads it from the type of the array when the caller is compiled."""
    return int(arr.dtype.itemsize // _CODE_POINT_BYTES)


@register_overload(count_code_points, inline="always")
def _count_code_points_overload(arr: Any) -> Callable[..., int]:
    width = arr.dtype.count

    def _count_code_points(arr: Any) -> int:
        return int(width)

    return _count_code_points


@njit_stable
def is_less_at(x: npt.NDArray[np.str_], i: int, y: npt.NDArray[np.str_], j: int) -> bool:
    """Whether the string ``x[i] < y[j]``, compared by their code points
    where the arrays hold them: a string read out of an array is loaded
    whole, code point by code point.  Both arrays hold strings of one width
    (the values are widened to the one of the result before a kernel runs);
    the nuls that pad a string to it are the smallest code point."""
    points_x = _point_at_code_points(x, i)
    points_y = _point_at_code_points(y, j)
    # (the width is read from the array when the scan runs: with it known when the scan is compiled, strings of
    # 30 to 64 code points that differ early took twice as long)
    for c in range(x.itemsize // _CODE_POINT_BYTES):
        if points_x[c] != points_y[c]:
            return bool(points_x[c] < points_y[c])
    return False


def is_missing(v: Any) -> bool:
    """Whether ``v`` is a missing value - a nan or a NaT, which is not equal to
    itself; a string never is one.  Compiled code takes the overload below."""
    missing: bool = v != v
    return missing


@register_overload(is_missing, inline="always")
def _is_missing_overload(v: Any) -> Callable[..., bool]:
    if isinstance(v, nb.types.UnicodeCharSeq):

        def _is_missing_string(v: Any) -> bool:
            return False

        return _is_missing_string

    def _is_missing_value(v: Any) -> bool:
        missing: bool = v != v
        return missing

    return _is_missing_value


def holds_strings(arr: Any) -> bool:
    """Whether the array holds strings.  Compiled code takes the overload
    below, which decides it when the caller is compiled."""
    return is_string_dtype(arr.dtype)


@register_overload(holds_strings, inline="always")
def _holds_strings_overload(arr: Any) -> Callable[..., bool]:
    is_string = isinstance(arr.dtype, nb.types.UnicodeCharSeq)

    def _holds_strings(arr: Any) -> bool:
        return is_string

    return _holds_strings


def is_less(x: Any, y: Any) -> bool:
    """Whether ``x < y`` in the ordering of the kernels: plain ``<`` for real
    values; complex values lexicographically (the real part, then the
    imaginary one on a tie), per part with float comparisons, so a nan in
    either part is incomparable (``1+nanj < 2+1j`` is False); strings by
    their code points, as numpy orders them.  A real against a complex value
    is a TypeError.

    Compiled code takes the overload below.  ``np.complex64`` is named beside
    ``complex`` (complex128 in numba); ``np.complexfloating`` cannot be named
    in compiled code.
    """
    if isinstance(x, (complex, np.complex64)) and isinstance(y, (complex, np.complex64)):
        if x.real < y.real:
            return not (np.isnan(x.imag) or np.isnan(y.imag))
        if x.real == y.real:
            # (a no-op in compiled code, for numpy's stub)
            return bool(x.imag < y.imag)
        return False
    if isinstance(x, (complex, np.complex64)) or isinstance(y, (complex, np.complex64)):
        raise TypeError(COMPLEX_NOT_COMPARABLE)
    less: bool = x < y
    return less


# ``is_less`` of the values that are not strings of one width, compiled from
# its body: disk cached like its callers and so not inlined - the kernels bind
# its result to a local before a select expression
_is_less_value = njit_stable(is_less, name="is_less_value")


def _is_string_comparison(expr: Any, caller_info: Any, callee_info: Any) -> bool:
    """Whether numba inlines ``is_less`` where it is called: for strings,
    which a call takes by value - every code point of both copied for every
    comparison.  The comparison of numbers stays the call it is."""
    return isinstance(callee_info.signature.args[0], nb.types.UnicodeCharSeq)


@register_overload(is_less, inline=_is_string_comparison)
def _is_less_overload(x: Any, y: Any) -> Callable[..., bool]:
    # (the kernels compare strings of the dtype of the values only - the one
    # of their answer is the same - and leave other widths to numba's ``<``)
    if isinstance(x, nb.types.UnicodeCharSeq) and x == y:
        width = x.count

        def _is_less_string(x: Any, y: Any) -> bool:
            # the nuls that pad a string to the width are the smallest code
            # point: the padded strings compare as numpy compares the strings
            points_x = _store_code_points(x)
            points_y = _store_code_points(y)
            for c in range(width):
                if points_x[c] != points_y[c]:
                    return bool(points_x[c] < points_y[c])
            return False

        return _is_less_string

    def _is_less_call(x: Any, y: Any) -> bool:
        less: bool = _is_less_value(x, y)
        return less

    return _is_less_call
