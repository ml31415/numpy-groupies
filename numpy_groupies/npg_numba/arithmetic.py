"""The arithmetic of the values in the kernels where numba's own is not the
package's - the product of complex values, and a complex number divided or
scaled by a real one."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def multiply(x: Any, y: Any) -> Any:
    """The product of an accumulator ``x`` and a value ``y`` as numpy's
    multiply answers it: for complex values the plain formula
    ``(ac - bd) + (ad + bc)j`` in the precision of the accumulator, on every
    Python version.  numba uses CPython's ``_Py_c_prod``, whose
    infinity recovery differs from 3.14 on and whose branches are six times
    slower.  A complex accumulator casts ``y`` to its dtype first; a real one
    multiplies as it is.
    """
    if isinstance(x, np.complex64):
        z: np.complexfloating = np.complex64(y)
    elif isinstance(x, complex):
        z = np.complex128(y)
    else:
        return x * y
    return complex(x.real * z.real - x.imag * z.imag, x.real * z.imag + x.imag * z.real)


@njit_stable
def divide_by_parts(x: Any, divisor: Any) -> Any:
    """``x / divisor`` for a real ``divisor``: a complex ``x`` is divided part
    by part (C99 Annex G, mixed-mode arithmetic), so that a nan or an infinity
    stays in its part - numba turns the divisor into a complex number first,
    and its complex division carries a nan into the other part."""
    if isinstance(x, np.complex64) or isinstance(x, complex):  # noqa: SIM101 - complex64 is no complex to numba
        return complex(x.real / divisor, x.imag / divisor)
    return x / divisor


@njit_stable
def scale_by_parts(x: Any, factor: Any) -> Any:
    """``x * factor`` for a real ``factor``: a complex ``x`` is scaled part by
    part, as in ``divide_by_parts``."""
    if isinstance(x, np.complex64) or isinstance(x, complex):  # noqa: SIM101 - complex64 is no complex to numba
        return complex(x.real * factor, x.imag * factor)
    return x * factor
