"""The arithmetic of the values in the kernels where numba's own is not
numpy's - the product of complex values."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def multiply(x: Any, y: Any) -> Any:
    """The product of an accumulator ``x`` and a value ``y`` as numpy's
    multiply answers it: for complex values the plain formula
    ``(ac - bd) + (ad + bc)j`` in the precision of the accumulator, on every
    Python version (#287, #306).  numba uses CPython's ``_Py_c_prod``, whose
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
