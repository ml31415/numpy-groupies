"""The width the kernels add values up in (``widen``), and their products and
quotients, chosen by the types of the two operands when a kernel is compiled:
real with real plainly, a complex number with a real one part by part (C99
Annex G, mixed-mode arithmetic), so that a nan or an infinity stays in its
part, and two complex numbers by numpy's formulas.  numba's own arithmetic
turns the real operand into a complex number first."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def widen(x: Any) -> Any:
    """The number in the width a sum is added up in (``dtypes.resolve_sum_dtype``): a float32 as a float64, a
    complex64 as a complex128, any other as it is."""
    if isinstance(x, np.float32):
        return np.float64(x)
    if isinstance(x, np.complex64):
        return np.complex128(x)
    return x


@njit_stable
def multiply(x: Any, y: Any) -> Any:
    """``x * y``.  Two complex numbers by numpy's plain formula
    ``(ac - bd) + (ad + bc)j`` in the precision of ``x``, on every Python
    version: numba uses CPython's ``_Py_c_prod``, whose infinity recovery
    differs from 3.14 on and whose branches are six times slower."""
    if isinstance(y, (complex, np.complex64)):
        if isinstance(x, np.complex64):
            z: np.complexfloating = np.complex64(y)
        elif isinstance(x, complex):
            z = np.complex128(y)
        else:
            return complex(x * y.real, x * y.imag)
        return complex(x.real * z.real - x.imag * z.imag, x.real * z.imag + x.imag * z.real)
    if isinstance(x, (complex, np.complex64)):
        return complex(x.real * y, x.imag * y)
    return x * y


@njit_stable
def divide(x: Any, y: Any) -> Any:
    """``x / y``; two complex numbers by numba's complex division."""
    if isinstance(x, (complex, np.complex64)) and not isinstance(y, (complex, np.complex64)):
        return complex(x.real / y, x.imag / y)
    return x / y
