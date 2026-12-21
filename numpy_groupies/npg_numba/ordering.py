"""The ordering of the values in the kernels: plain ``<``, and the one numba has
none for - the complex values."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable


@njit_stable
def is_less(x: Any, y: Any) -> bool:
    """Whether ``x < y`` in the ordering of the reduction kernels: plain ``<``
    for real values; complex values lexicographically (the real part, then the
    imaginary one on a tie), per part with float comparisons, so a nan in
    either part is incomparable (``1+nanj < 2+1j`` is False).  A real value
    against a complex one is the complex number of no imaginary part numpy
    promotes it to: real values computed in a complex dtype meet the running
    answer of their group.

    Disk cached like its callers and so not inlined: the kernels bind its
    result to a local before a select expression.  ``np.complex64`` is named
    beside ``complex`` (complex128 in numba); ``np.complexfloating`` cannot be
    named in compiled code.
    """
    if isinstance(x, (complex, np.complex64)) and isinstance(y, (complex, np.complex64)):
        if x.real < y.real:
            return not (np.isnan(x.imag) or np.isnan(y.imag))
        if x.real == y.real:
            # (a no-op in compiled code, for numpy's stub)
            return bool(x.imag < y.imag)
        return False
    # a real value against a complex one: the real operand is compared as it
    # is, since a flag has no parts in compiled code
    if isinstance(x, (complex, np.complex64)):
        if x.real < y:
            return not np.isnan(x.imag)
        return bool(x.real == y and x.imag < 0)
    if isinstance(y, (complex, np.complex64)):
        if x < y.real:
            return not np.isnan(y.imag)
        return bool(x == y.real and 0 < y.imag)
    less: bool = x < y
    return less
