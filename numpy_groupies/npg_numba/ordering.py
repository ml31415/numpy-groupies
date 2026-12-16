"""The ordering of the values in the kernels: plain ``<``, and the one numba has
none for - the complex values."""

from typing import Any

import numpy as np

from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.validation import COMPLEX_NOT_COMPARABLE


@njit_stable
def is_less(x: Any, y: Any) -> bool:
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
        raise TypeError(COMPLEX_NOT_COMPARABLE)
    less: bool = x < y
    return less
