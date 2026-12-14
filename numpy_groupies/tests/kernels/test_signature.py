"""The kernels as functions: their signature from python and from jitted code,
the dtype of their answer, and the compiled identity of their drivers.
"""

import re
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
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.kernels.helpers import (
    FLOAT_A,
    GROUP_IDX,
    INT_A,
    kernel_result,
    layer2_result,
    python_kernel_result,
)
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE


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


def _all_handles():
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


def _all_drivers():
    """``(operation name, driver)`` of every operation of the numba backend -
    the parallel driver of an operation that has one under the name of the
    operation with " parallel" behind it."""
    for name, handle in _all_handles():
        yield name, handle.driver
        if handle.mt_driver is not None:
            yield f"{name} parallel", handle.mt_driver


# every handle of the backend by its name, plain and nan variant - the kernels
# of the ticks with them
_HANDLES = {name: handle for name, handle in _all_handles()}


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


# the arguments every driver takes in front of the arguments of the operation,
# and the ones of every parallel driver - one name for one slot everywhere
_SEQUENTIAL_PARAMETERS = ["group_idx", "a", "size_arg", "out_dtype", "aux_dtype", "fill_value", "skip_negative_idx"]
_PARALLEL_PARAMETERS = ["n_threads", *_SEQUENTIAL_PARAMETERS, "extra", "machine", "state_bytes"]


@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_drivers_follow_one_contract(name):
    """The drivers of every operation follow the contract of ``kernel.build``:
    ``{op}_driver`` with the arguments of the operation one by one behind the
    seven of every driver, ``{op}_mt_driver`` with the thread count in front
    and the arguments of the operation in one slot - no other compiled level
    around them."""
    handle = _HANDLES[name]
    assert handle.driver.py_func.__qualname__ == f"{name}_driver"
    parameters = list(signature(handle.driver.py_func).parameters)
    assert parameters[: len(_SEQUENTIAL_PARAMETERS)] == _SEQUENTIAL_PARAMETERS
    # one parameter per argument of the operation - a composed driver has the
    # one slot of its single argument, with the default of the operations
    # that have none
    own = parameters[len(_SEQUENTIAL_PARAMETERS) :]
    n_extras = len(func_extras(name))
    assert len(own) == n_extras or (own == ["extra"] and n_extras <= 1)
    if handle.mt_driver is not None:
        assert handle.mt_driver.py_func.__qualname__ == f"{name}_mt_driver"
        assert list(signature(handle.mt_driver.py_func).parameters) == _PARALLEL_PARAMETERS


def test_plain_and_nan_variant_of_one_operation_are_distinct():
    """The nan variant is a second compiled artifact of the same source block -
    the collision of ``last`` and ``nanlast`` came out of exactly that.
    """
    drivers = dict(_all_drivers())
    for name in ("last", "first", "sum", "mean"):
        assert _identity(drivers[name].py_func) != _identity(drivers[f"nan{name}"].py_func)
        assert drivers[f"nan{name}"].py_func.__qualname__ == f"nan{name}_driver"


def _driver_arguments(name):
    """The arguments of its own a sequential driver takes one by one, at their
    defaults, in the order of the table of the package."""
    return tuple(default for _arg, _annotation, default in func_extras(name))


# the ticks of the kernels of the ticks: every group mean is a whole tick, with
# and without the row a test skips - the tick mean rounds half to even where
# numpy's mean of the durations truncates
_TICKS = np.array([3, 1, 6, 2, 4, 4], dtype=np.int64)


def _values_of(name):
    """The values a driver is called with - the int64 ticks for a kernel of
    the ticks, the floats with a nan for every other one."""
    return _TICKS if "tick_" in name else FLOAT_A


def _call_sequential_driver(name, group_idx, size, skip_negative_idx):
    """The sequential driver of ``name`` called directly, with the dtypes its
    stub resolves for the values and a zero fill of the dtype of the answer."""
    handle = _HANDLES[name]
    values = _values_of(name)[: len(group_idx)]
    extra = _driver_arguments(name)
    # (the collecting function hands out the list of its groups, of the
    # object dtype of its rule)
    answer = handle.stub(GROUP_IDX, _values_of(name), *extra)
    out_dtype = answer.dtype if isinstance(answer, np.ndarray) else np.dtype(object)
    fill = out_dtype.type(0)
    return handle.driver(group_idx, values, size, out_dtype, out_dtype, fill, skip_negative_idx, *extra)


def _reference(name, group_idx, size, skip_negative_idx):
    """The answer of the reference to the call of the driver - for a kernel of
    the ticks the answer to the durations of the ticks, in ticks."""
    values = _values_of(name)[: len(group_idx)]
    kwargs = {arg: default for arg, _annotation, default in func_extras(name)}
    size = None if size < 0 else size
    if "tick_" in name:
        durations = values.view("m8[ns]")
        expected = aggregate_ref(
            group_idx,
            durations,
            func=name.replace("tick_", ""),
            size=size,
            fill_value=np.timedelta64(0, "ns"),
            skip_negative_idx=skip_negative_idx,
            **kwargs,
        )
        return expected.view(np.int64)
    return aggregate_ref(
        group_idx, values, func=name, size=size, fill_value=0, skip_negative_idx=skip_negative_idx, **kwargs
    )


def _assert_answer(name, result, expected):
    """The answer of a driver is the one of the reference - group by group for
    the collecting function, whose driver hands out the list of the groups."""
    if name == "array":
        assert len(result) == len(expected)
        for one, wanted in zip(result, expected):
            np.testing.assert_array_equal(one, wanted)
        return
    np.testing.assert_allclose(result, expected, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("size", [-1, 4, 6], ids=["scanned", "resolved", "larger"])
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_resolves_size_itself(name, size):
    """Every sequential driver takes the size the call asks for (-1: one past
    the largest index) and the number of the groups the parallel driver
    resolved already, which is handed back without a scan - the answer of the
    reference to both."""
    result = _call_sequential_driver(name, GROUP_IDX, size, False)
    _assert_answer(name, result, _reference(name, GROUP_IDX, size, False))


@pytest.mark.parametrize(
    "group_idx, size, message",
    [
        (np.array([0, -1, 1]), -1, NEGATIVE_INDICES),
        (GROUP_IDX, 2, TOO_LARGE_FOR_SIZE.format(size=2)),
    ],
    ids=["negative", "too-large"],
)
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_complains_about_indices(name, group_idx, size, message):
    """The complaint about the indices is the one of the validation module, out
    of every sequential driver as well - the parallel driver falls back to it
    with the size it resolved."""
    with pytest.raises(ValueError, match=re.escape(message)):
        _call_sequential_driver(name, group_idx, size, False)


@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_skips_negative_indices_on_request(name):
    """A negative index the call asks to skip is no complaint: its row
    belongs to no group - the answer of the reference."""
    group_idx = np.where(np.arange(len(GROUP_IDX)) == 1, -1, GROUP_IDX)
    result = _call_sequential_driver(name, group_idx, -1, True)
    _assert_answer(name, result, _reference(name, group_idx, -1, True))
