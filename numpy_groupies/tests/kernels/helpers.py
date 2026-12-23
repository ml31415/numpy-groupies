"""What the tests of the kernels share: the kernels of the backend, the ways to
call one, the data.
"""

from functools import cache
from importlib import import_module

import numpy as np

from numpy_groupies import npg_numba
from numpy_groupies.functions import (
    func_extras,
)
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel.stub import KERNEL_ARGUMENT_DEFAULTS

# the kernels of ``make_stub``, which is where the input checks are written - as
# many of the tests of the kernels ask them all.  ``step_count`` and ``step_indices`` are
# jitted functions with a signature of their own, ``unpack`` and ``unpack_into``
# gather a result back onto the input, ``aggregate`` is the python-level
# dispatcher of the module and ``to_labels`` and ``factorize`` label the values
# into the group labels the kernels take: none of them is such an entry point
ALL_KERNELS = [
    name
    for name in npg_numba.__all__
    if name
    not in (
        "aggregate",
        "factorize",
        "step_count",
        "step_indices",
        "to_labels",
        "unpack",
        "unpack_into",
    )
]


# the two ways to call a kernel, the words the tests that ask both parametrize
# with: from python and from jitted code
FROM_PYTHON, FROM_JITTED = "python", "jitted"


GROUP_IDX = np.array([0, 0, 1, 1, 1, 3])  # group 2 stays empty


FLOAT_A = np.array([3.0, 1.0, np.nan, 2.0, 5.0, 4.0])


INT_A = np.array([3, 1, 7, 2, 5, 4], dtype=np.int64)


BOOL_A = np.array([True, False, True, True, False, True])


def _kernel_arguments(name, kwargs):
    """The arguments of its own of the function ``name``, with their defaults where ``kwargs``
    names none; they come before the size and the fill.
    """
    extras = func_extras(name)
    if not extras:
        return ()
    return tuple(kwargs.get(arg, default) for arg, _annotation, default in extras)


def _make_jitted_caller_with_extra(kernel, extra, name):
    """A jitted caller of one kernel, with the arguments of its own as constants."""
    # the call is positional throughout: numba cannot compile a call that
    # spreads a tuple and names its arguments at the same time
    if extra is None:

        def caller(group_idx, a, size, fill_value):
            return kernel(group_idx, a, size, fill_value)

    else:
        value = extra

        def caller(group_idx, a, size, fill_value):
            return kernel(group_idx, a, *value, size, fill_value)

    caller.__qualname__ = caller.__name__ = name
    return njit_stable(caller)


@cache
def _jitted_caller(name, own):
    """The jitted caller of one kernel, built once and shared, as a dispatcher compiles on its first call."""
    stub = getattr(npg_numba, name)
    return _make_jitted_caller_with_extra(stub, own, name=f"caller_{name}_{own!r}")


def kernel_result(name, values, group_idx=GROUP_IDX, size=-1, **kwargs):
    """Call the kernel of ``name`` from jitted code (fill default via None)."""
    own = _kernel_arguments(name, kwargs)
    caller = _jitted_caller(name, own if own else None)
    return caller(group_idx, values, size, None)


def python_kernel_result(name, values, group_idx=GROUP_IDX, **kwargs):
    """Call the kernel of ``name`` from python - one argument per position.

    The other way into the very same kernel: the same signature, the same
    compiled driver, only no jitted caller around it.
    """
    return getattr(npg_numba, name)(group_idx, values, *_kernel_arguments(name, kwargs), -1, None)


def layer2_result(name, values, **kwargs):
    """The python-level aggregate of the same function and the same arguments."""
    return npg_numba.aggregate(GROUP_IDX, values, func=name, **kwargs)


# the modules of the operations of the numba backend
_OP_MODULES = (
    "reductions",
    "averaging",
    "moments",
    "cumulative",
    "argreductions",
    "order",
    "sorting",
    "distinct",
    "integration",
    "collect",
)


def all_kernel_handles():
    """``(operation name, handle)`` of every operation of the numba backend,
    plain and nan variant, the kernels of the ticks with them."""
    for module_name in _OP_MODULES:
        module = import_module(f"numpy_groupies.npg_numba.ops.{module_name}")
        for pair in vars(module).values():
            if type(pair).__name__ != "KernelPair":
                continue
            for handle in (pair.plain, pair.nan_variant):
                if handle is not None:
                    yield handle.name, handle


def driver_arguments(name):
    """The arguments of its own a driver of ``name`` is called with, at the
    defaults of its kernel, in the order of the table of the package - the
    trapezoid ``dx`` as the integer the stub hands its driver, so that a test
    compiles no signature the package does not."""
    return tuple(KERNEL_ARGUMENT_DEFAULTS.get(arg, default) for arg, _annotation, default in func_extras(name))
