"""The arithmetic of the values in the kernels where numba's own is not
numpy's - the product of complex values."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def multiply_c(x: Any, y: Any) -> Any:
    """The product numpy's multiply answers, of an accumulator ``x`` and a
    value ``y``.

    numba multiplies complex values with CPython's algorithm (``_Py_c_prod``):
    from Python 3.14 on it recovers an infinity that the plain formula answers
    as ``nan+nanj`` (C99 Annex G), before 3.14 it does not, and its branches
    make the product of a kernel six times slower.  numpy multiplies with the
    plain formula ``(ac - bd) + (ad + bc)j`` on every version - the parts in
    the precision of the accumulator, so a complex64 product is the one of
    numpy as well.  A complex accumulator casts the value to its own dtype
    first, as numpy does - a real value, a bool or an integer of a call that
    asks for a complex dtype.  A real accumulator multiplies as it is.

    A jitted function with an ``isinstance`` branch like ``ordering.is_less``,
    and disk cached like its callers for the same reason; the kernels resolve
    the product into a local before a select expression.
    """
    if isinstance(x, np.complex64):
        z: np.complexfloating = np.complex64(y)
    elif isinstance(x, complex):
        z = np.complex128(y)
    else:
        return x * y
    return complex(x.real * z.real - x.imag * z.imag, x.real * z.imag + x.imag * z.real)
