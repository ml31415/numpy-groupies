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

GROUP_IDX = np.array([0, 0, 1, 1, 1, 3])  # group 2 stays empty


FLOAT_A = np.array([3.0, 1.0, np.nan, 2.0, 5.0, 4.0])


INT_A = np.array([3, 1, 7, 2, 5, 4], dtype=np.int64)


BOOL_A = np.array([True, False, True, True, False, True])


def _kernel_arguments(name, kwargs):
    """The arguments the function of ``name`` has of its own, as a tuple.

    Every kernel carries the signature of its function, so the arguments it
    has of its own come first, the size and the fill value after it.  They
    are always passed, with their default where the test does not ask for
    another one - a function with two of them (the topk) passes both.
    """
    extras = func_extras(name)
    if not extras:
        return ()
    return tuple(kwargs.get(arg, default) for arg, _annotation, default in extras)


def _make_jitted_caller_with_extra(kernel, extra, name):
    """A jitted caller of one kernel, with the argument of its own baked in.

    The kernel of a function that has an argument of its own takes it behind
    the two arrays, and the value of it is a constant of the caller - the
    kernel is called with it, not with a parameter of its own.
    """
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
    """The jitted caller of one kernel, with the argument of its own baked in.

    The caller is built once per kernel and shared: a dispatcher compiles the
    first time it is called, so a caller built per test would compile a copy
    of itself for every test that asks for it.
    """
    stub = getattr(npg_numba, name)
    return _make_jitted_caller_with_extra(stub, own, name=f"caller_{name}_{own!r}")


def kernel_result(name, values, group_idx=GROUP_IDX, size=-1, **kwargs):
    """Call the kernel of ``name`` from jitted code (fill default via None)."""
    own = _kernel_arguments(name, kwargs)
    caller = _jitted_caller(name, own if own else None)
    return caller(group_idx, values, size, None)


def python_kernel_result(name, values, **kwargs):
    """Call the kernel of ``name`` from python - one argument per position.

    The other way into the very same kernel: the same signature, the same
    compiled driver, only no jitted caller around it.
    """
    return getattr(npg_numba, name)(GROUP_IDX, values, *_kernel_arguments(name, kwargs), -1, None)


def layer2_result(name, values, **kwargs):
    """The python-level aggregate of the same function and the same arguments."""
    return npg_numba.aggregate(GROUP_IDX, values, func=name, **kwargs)


# the modules of the operations of the numba backend
_OP_MODULES = (
    "reductions",
    "averaging",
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
