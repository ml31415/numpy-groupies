"""The arithmetic of the values in the kernels where numba's own is not
numpy's - the product of complex values."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def multiply_c(x: Any, y: Any) -> Any:
    """The product numpy's multiply answers.

    numba multiplies complex values with CPython's algorithm (``_Py_c_prod``):
    from Python 3.14 on it recovers an infinity that the plain formula answers
    as ``nan+nanj`` (C99 Annex G), before 3.14 it does not, and its branches
    make the product of a kernel six times slower.  numpy multiplies with the
    plain formula ``(ac - bd) + (ad + bc)j`` on every version - the parts in
    the precision of the values, so a complex64 product is the one of numpy as
    well.  Real values multiply as they are.

    A jitted function with an ``isinstance`` branch like ``ordering.is_less``,
    and disk cached like its callers for the same reason; the kernels resolve
    the product into a local before a select expression.
    """
    if isinstance(x, (complex, np.complex64)) and isinstance(y, (complex, np.complex64)):
        return complex(x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real)
    return x * y
