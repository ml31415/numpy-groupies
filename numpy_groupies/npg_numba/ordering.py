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
    either part is incomparable (``1+nanj < 2+1j`` is False).

    A real value against a complex one is compared with its real part alone.
    The two meet only where real values are computed in a complex dtype asked
    for: the complex operand is then the running answer of a group, a real
    value held in that dtype, with no imaginary part.  (Before the first value
    of a group it is the fill, whose comparison the kernels do not read.)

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
    # a real value against the running answer held in a complex dtype (the
    # real operand as it is: a flag has no parts in compiled code)
    if isinstance(x, (complex, np.complex64)):
        return bool(x.real < y)
    if isinstance(y, (complex, np.complex64)):
        return bool(x < y.real)
    less: bool = x < y
    return less
