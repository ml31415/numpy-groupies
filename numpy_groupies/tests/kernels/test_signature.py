"""The kernels as functions: their signature from python and from jitted code,
the dtype of their answer, and the compiled identity of their drivers.
"""

from importlib import import_module
from inspect import signature

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.functions import (
    func_extras,
)
from numpy_groupies.npg_numba.jit import njit_stable
from numpy_groupies.npg_numba.kernel import stub as kernel_stub
from numpy_groupies.npg_numba.ops import averaging, order, sorting
from numpy_groupies.tests.kernels.helpers import (
    FLOAT_A,
    GROUP_IDX,
    INT_A,
    kernel_result,
    layer2_result,
    python_kernel_result,
)


# The outward signature of a kernel is one: the python call and the jitted
# call take the same arguments under the same names.  It is the stub of the
# kernel that spells it out for python and the typing function of its overload
# that spells it out for jitted code - numba binds the arguments of a jitted
# call against the signature of that typing function - and the two have to be
# the same signature, down to the name of the argument an operation has of its
# own.  An operation without such an argument has no extra argument at all.
#
# The arguments are the same; the return is not: the stub answers with the
# result of the operation, the typing function with the implementation it
# hands numba - which numba compiles and whose answer is the one of the stub.
def test_python_and_jitted_signature_of_kernel_are_one():
    for name, typing_function in kernel_stub._TYPING_FUNCTIONS.items():
        stub = getattr(npg_numba, name, None)
        if stub is None:
            # the kernel of the ticks: no name of the package shadows it, and
            # its stub lives on the pair of its module
            base = name.removeprefix("nan")
            for module in (averaging, order, sorting):
                pair = getattr(module, base + "_k", None)
                if pair is not None:
                    stub = pair.nan.stub if name.startswith("nan") else pair.plain.stub
                    break
        assert stub is not None, name
        assert signature(stub).parameters == signature(typing_function).parameters, name


def test_kernel_carries_arguments_of_function_and_no_others():
    for name, typing_function in kernel_stub._TYPING_FUNCTIONS.items():
        extras = [extra for extra, _annotation, _default in func_extras(name)]
        expected = ["group_idx", "a", *extras, "size", "fill_value", "skip_negative_idx"]
        assert list(signature(typing_function).parameters) == expected, name


def test_kernel_argument_matches_function_argument():
    """The argument an operation has of its own is the one of the function.

    Same name, same annotation and same default - the kernel is the function
    in a compiled dress, and a caller that reads the signature of one of them
    reads the signature of the other.  The one exception is the sample
    spacing of the trapezoid, which the kernel carries as the integer 1 and
    not as the float 1.0 (see ``kernel.stub.KERNEL_ARGUMENT_DEFAULTS``).
    """
    for name, typing_function in kernel_stub._TYPING_FUNCTIONS.items():
        parameters = signature(typing_function).parameters
        for extra, annotation, default in func_extras(name):
            parameter = parameters[extra]
            assert parameter.annotation.__name__ == annotation, name
            expected = kernel_stub.KERNEL_ARGUMENT_DEFAULTS.get(extra, default)
            assert parameter.default == expected, name
            assert type(parameter.default) is type(expected), name


def test_python_call_answers_in_dtype_of_jitted_one():
    """The python call resolves the dtype as the jitted one does.

    The values are compared against the python-level aggregate() by the tests
    above; what is left to name is the dtype they arrive in, which the kernel
    takes from its own rule and not from the length-dependent one of
    ``aggregate()``.
    """
    for name in ("sum", "prod", "mean", "var", "std", "min", "first", "len", "all", "cumsum", "nunique", "median"):
        jitted = np.asarray(kernel_result(name, INT_A))
        python = np.asarray(python_kernel_result(name, INT_A))
        assert jitted.dtype == python.dtype, name


@pytest.mark.parametrize(
    "kernel_name, values, expected_dtype",
    [
        ("mean", FLOAT_A.astype(np.float32), np.float32),
        ("mean", INT_A, np.float64),
        ("var", (FLOAT_A + 1j * FLOAT_A).astype(np.complex64), np.float32),
        ("var", INT_A, np.float64),
        ("cumsum", INT_A.astype(np.int8), np.int64),
        ("min", INT_A, np.int64),
    ],
)
def test_dtype_rules(kernel_name, values, expected_dtype):
    stub = getattr(npg_numba, kernel_name)

    @njit_stable
    def caller(group_idx, a):
        return stub(group_idx, a)

    assert caller(GROUP_IDX, values).dtype == expected_dtype


def test_layer1_layer2_share_driver():
    """The python-level aggregate() and the kernels use one compiled artifact
    - spot-check that both paths return bit-identical values."""
    name, values = "var", FLOAT_A
    expected = layer2_result(name, values, ddof=1)
    result = kernel_result(name, values, ddof=1)
    assert result.dtype == expected.dtype
    assert result.tobytes() == expected.tobytes()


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


def _all_drivers():
    """``(operation name, driver)`` of every operation of the numba backend."""
    for module_name in _OP_MODULES:
        module = import_module(f"numpy_groupies.npg_numba.ops.{module_name}")
        for pair in vars(module).values():
            if type(pair).__name__ != "KernelPair":
                continue
            for handle in (pair.plain, pair.nan_variant):
                if handle is not None:
                    yield handle.name, handle.driver


def _identity(function):
    return function.__module__, function.__qualname__, function.__code__.co_firstlineno


def test_no_two_operations_share_compiled_identity():
    """Numba mangles the symbol of a compiled function from module, qualname and
    signature - two operations that share those share one symbol, and the driver
    loaded from disk then binds its building blocks to the other operation's
    environment (observed for ``last`` against ``nanlast``, both taking an int64
    and a float64 array).  Distinct qualnames are what keeps them apart.
    """
    identities = {}
    for name, driver in _all_drivers():
        identity = _identity(driver.py_func)
        assert identity not in identities, f"{name} shares its compiled identity with {identities[identity]}"
        identities[identity] = name
    # plain and nan variant of every operation, so more names than operations
    assert len(identities) > 24


def test_plain_and_nan_variant_of_one_operation_are_distinct():
    """The nan variant is a second compiled artifact of the same source block -
    the collision of ``last`` and ``nanlast`` came out of exactly that.
    """
    drivers = dict(_all_drivers())
    for name in ("last", "first", "sum", "mean"):
        assert _identity(drivers[name].py_func) != _identity(drivers[f"nan{name}"].py_func)
        assert drivers[f"nan{name}"].py_func.__qualname__ == f"nan{name}_driver"
