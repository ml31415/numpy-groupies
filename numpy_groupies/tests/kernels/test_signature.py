"""The kernels as functions: their signature from python and from jitted code,
the dtype of their answer, and the compiled identity of their drivers.
"""

import re
from functools import cache
from inspect import Parameter, signature

import numba as nb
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
    FROM_JITTED,
    FROM_PYTHON,
    GROUP_IDX,
    INT_A,
    all_kernel_handles,
    driver_arguments,
    kernel_result,
    layer2_result,
    python_kernel_result,
)
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE, UNTAKEN_DRIVER_FILL


def _stub_of_kernel(name):
    """The stub of the kernel ``name``, None if neither the package nor a pair of a module holds one."""
    stub = getattr(npg_numba, name, None)
    if stub is not None:
        return stub
    # the kernel of the ticks: no name of the package shadows it, and its stub
    # lives on the pair of its module
    base = name.removeprefix("nan")
    for module in (averaging, order, sorting):
        pair = getattr(module, base + "_k", None)
        if pair is not None:
            return pair.nan.stub if name.startswith("nan") else pair.plain.stub
    return None


# the stub (python) and the typing function of its overload (jitted code) take
# the same arguments under the same names; numba binds a jitted call against
# the typing function
def test_python_and_jitted_signature_of_kernel_are_one():
    for name, typing_function in kernel_stub._TYPING_FUNCTIONS.items():
        stub = _stub_of_kernel(name)
        assert stub is not None, name
        assert signature(stub).parameters == signature(typing_function).parameters, name


def test_kernel_carries_arguments_of_function_and_no_others():
    for name, typing_function in kernel_stub._TYPING_FUNCTIONS.items():
        extras = [extra for extra, _annotation, _default in func_extras(name)]
        desired = ["group_idx", "a", *extras, "size", "fill_value", "skip_negative_idx"]
        assert list(signature(typing_function).parameters) == desired, name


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
            desired = kernel_stub.KERNEL_ARGUMENT_DEFAULTS.get(extra, default)
            assert parameter.default == desired, name
            assert type(parameter.default) is type(desired), name


def test_python_call_returns_dtype_of_jitted_one():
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
    "kernel_name, values, desired_dtype",
    [
        ("mean", FLOAT_A.astype(np.float32), np.float32),
        ("mean", INT_A, np.float64),
        ("var", (FLOAT_A + 1j * FLOAT_A).astype(np.complex64), np.float32),
        ("var", INT_A, np.float64),
        ("cumsum", INT_A.astype(np.int8), np.int64),
        ("min", INT_A, np.int64),
    ],
)
def test_dtype_rules(kernel_name, values, desired_dtype):
    stub = getattr(npg_numba, kernel_name)

    @njit_stable
    def caller(group_idx, a):
        return stub(group_idx, a)

    assert caller(GROUP_IDX, values).dtype == desired_dtype


def test_layer1_layer2_share_driver():
    """The python-level aggregate() and the kernels use one compiled artifact
    - spot-check that both paths return bit-identical values."""
    name, values = "var", FLOAT_A
    desired = layer2_result(name, values, ddof=1)
    actual = kernel_result(name, values, ddof=1)
    assert actual.dtype == desired.dtype
    assert actual.tobytes() == desired.tobytes()


def _all_drivers():
    """``(operation name, driver)`` of every operation of the numba backend -
    the parallel driver of an operation that has one under the name of the
    operation with " parallel" behind it."""
    for name, handle in all_kernel_handles():
        yield name, handle.driver
        if handle.mt_driver is not None:
            yield f"{name} parallel", handle.mt_driver
        # (the drivers of integers are the ones of both variants)
        if handle.integer_drivers is not None and not handle.nans:
            yield f"{name} of integers", handle.integer_drivers.driver
            yield f"{name} of integers parallel", handle.integer_drivers.mt_driver


# every handle of the backend by its name, plain and nan variant - the kernels
# of the ticks with them
_HANDLES = dict(all_kernel_handles())


# the spellings of one fill value; labels of a dtype no other test calls a
# driver with, so that the signatures read are the ones of these calls
_FILL_SPELLINGS = [
    None,
    0,
    0.0,
    np.float64(0),
    np.float32(0),
    np.int64(0),
    np.int32(0),
    np.int8(0),
    np.uint8(0),
    True,
    np.bool_(True),
]
_UINT16_GROUP_IDX = GROUP_IDX.astype(np.uint16)


def _aggregate_with_fill(name, values, fill):
    kwargs = {} if fill is None else {"fill_value": fill}
    return npg_numba.aggregate(_UINT16_GROUP_IDX, values, func=name, **kwargs)


def _python_kernel_with_fill(name, values, fill):
    return getattr(npg_numba, name)(_UINT16_GROUP_IDX, values, fill_value=fill)


@cache
def _uncached_jitted_caller(name):
    """A jitted caller of the kernel of ``name``, not cached on disk: its
    compilation asks the driver for a signature in this process, where a
    caller loaded from the cache would bring the driver along unseen."""
    kernel = getattr(npg_numba, name)

    def caller(group_idx, a, fill_value):
        return kernel(group_idx, a, size=-1, fill_value=fill_value)

    return nb.njit(caller)


def _jitted_kernel_with_fill(name, values, fill):
    return _uncached_jitted_caller(name)(_UINT16_GROUP_IDX, values, fill)


@pytest.mark.parametrize(
    "call",
    [_aggregate_with_fill, _python_kernel_with_fill, _jitted_kernel_with_fill],
    ids=["aggregate", FROM_PYTHON, FROM_JITTED],
)
@pytest.mark.parametrize("name, values", [("sum", FLOAT_A.astype(np.float32)), ("max", INT_A.astype(np.int8))])
def test_fill_of_any_type_compiles_one_driver_per_result_dtype(name, values, call):
    """The driver takes the fill as a number of the dtype of the result,
    whatever its type: one compiled driver per result dtype, not one per type
    of the fill.  (From jitted code a float fill among integers gives float64,
    a result dtype of its own; the rows share the driver, and each reads the
    signatures of the rows before it too.)"""
    result_types = {nb.from_dtype(call(name, values, fill).dtype) for fill in _FILL_SPELLINGS}
    labels_type = nb.typeof(_UINT16_GROUP_IDX)
    signatures = [types for types in _HANDLES[name].driver.signatures if types[0] == labels_type]
    result_and_fill_types = {(types[3].dtype, types[5]) for types in signatures}
    result_types |= {result_type for result_type, _fill_type in result_and_fill_types}
    assert result_and_fill_types == {(result_type, result_type) for result_type in result_types}


@pytest.mark.parametrize(
    "call",
    [_aggregate_with_fill, _python_kernel_with_fill, _jitted_kernel_with_fill],
    ids=["aggregate", FROM_PYTHON, FROM_JITTED],
)
@pytest.mark.parametrize("name, values", [("sort", INT_A.astype(np.int16)), ("array", FLOAT_A)])
def test_driver_of_a_function_that_takes_no_fill_is_handed_one_fill(name, values, call):
    """The driver of a function that takes no fill is handed ``UNTAKEN_DRIVER_FILL`` on every path, whatever the
    dtype: one type of fill, not one per path.  (The rows share the driver, and each reads the signatures of the
    rows before it too.)"""
    call(name, values, None)
    labels_type = nb.typeof(_UINT16_GROUP_IDX)
    signatures = [types for types in _HANDLES[name].driver.signatures if types[0] == labels_type]
    assert {types[5] for types in signatures} == {nb.typeof(UNTAKEN_DRIVER_FILL)}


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
_SEQUENTIAL_PARAMETERS = [
    "group_idx",
    "a",
    "n_groups_requested",
    "out_dtype",
    "aux_dtype",
    "fill_value",
    "skip_negative_idx",
]
_PARALLEL_PARAMETERS = ["n_threads", *_SEQUENTIAL_PARAMETERS, "extra", "machine", "state_bytes"]


@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_drivers_follow_one_contract(name):
    """The drivers of every operation follow the contract of ``kernel.build``:
    ``{op}_driver`` with the arguments of the operation one by one behind the
    seven of every driver, ``{op}_mt_driver`` with the thread count in front
    and the arguments of the operation in one slot - no other compiled level
    around them."""
    handle = _HANDLES[name]
    pairs = [(handle.driver, handle.mt_driver, name)]
    if handle.integer_drivers is not None:
        # (the drivers of integers are the ones of both variants, named after the plain one)
        pairs.append(
            (
                handle.integer_drivers.driver,
                handle.integer_drivers.mt_driver,
                f"{handle.name.removeprefix('nan')}_integer",
            )
        )
    for driver, mt_driver, prefix in pairs:
        assert driver.py_func.__qualname__ == f"{prefix}_driver"
        parameters = list(signature(driver.py_func).parameters)
        assert parameters[: len(_SEQUENTIAL_PARAMETERS)] == _SEQUENTIAL_PARAMETERS
        # one parameter per argument of the operation - a composed driver has the
        # one slot of its single argument, with the default of the operations
        # that have none
        own = parameters[len(_SEQUENTIAL_PARAMETERS) :]
        n_extras = len(func_extras(name))
        assert len(own) == n_extras or (own == ["extra"] and n_extras <= 1)
        if mt_driver is not None:
            assert mt_driver.py_func.__qualname__ == f"{prefix}_mt_driver"
            parallel = signature(mt_driver.py_func).parameters
            assert list(parallel) == _PARALLEL_PARAMETERS
            # no default: an omitted argument would be a signature of its own
            assert all(parameter.default is Parameter.empty for parameter in parallel.values())


def test_plain_and_nan_variant_of_one_operation_are_distinct():
    """The nan variant is a second compiled artifact of the same source block -
    the collision of ``last`` and ``nanlast`` came out of exactly that.
    """
    drivers = dict(_all_drivers())
    for name in ("last", "first", "sum", "mean"):
        assert _identity(drivers[name].py_func) != _identity(drivers[f"nan{name}"].py_func)
        assert drivers[f"nan{name}"].py_func.__qualname__ == f"nan{name}_driver"


# the ticks of the kernels of the ticks: the mean of the group
# 1 is 14/3, cut towards zero by the tick mean as numpy's mean of the
# durations cuts it
_TICKS = np.array([3, 1, 7, 2, 5, 4], dtype=np.int64)


def _values_of(name):
    """The values a driver is called with - the int64 ticks for a kernel of
    the ticks, the floats with a nan for every other one."""
    return _TICKS if "tick_" in name else FLOAT_A


def _call_sequential_driver(name, group_idx, n_groups_requested, skip_negative_idx):
    """The sequential driver of ``name`` called directly, with the dtypes its
    stub resolves for the values and a zero fill of the dtype of the answer."""
    handle = _HANDLES[name]
    values = _values_of(name)[: len(group_idx)]
    extra = driver_arguments(name)
    # (the collecting function hands out the list of its groups, of the
    # object dtype of its rule)
    stub_result = handle.stub(GROUP_IDX, _values_of(name), *extra)
    out_dtype = stub_result.dtype if isinstance(stub_result, np.ndarray) else np.dtype(object)
    fill = out_dtype.type(0)
    return handle.driver(group_idx, values, n_groups_requested, out_dtype, out_dtype, fill, skip_negative_idx, *extra)


def _reference(name, group_idx, n_groups_requested, skip_negative_idx):
    """The answer of the reference to the call of the driver - for a kernel of
    the ticks the answer to the durations of the ticks, in ticks."""
    values = _values_of(name)[: len(group_idx)]
    kwargs = {arg: default for arg, _annotation, default in func_extras(name)}
    # the requested number of the groups is the size of the call, -1 none
    size = None if n_groups_requested < 0 else n_groups_requested
    if "tick_" in name:
        durations = values.view("m8[ns]")
        desired = aggregate_ref(
            group_idx,
            durations,
            func=name.replace("tick_", ""),
            size=size,
            fill_value=np.timedelta64(0, "ns"),
            skip_negative_idx=skip_negative_idx,
            **kwargs,
        )
        return desired.view(np.int64)
    if name in ("array", "sort"):
        # the collecting function and the sort take no fill: a group without
        # a value holds the empty sequence, a skipped row of the sort its own
        # value
        return aggregate_ref(group_idx, values, func=name, size=size, skip_negative_idx=skip_negative_idx, **kwargs)
    return aggregate_ref(
        group_idx, values, func=name, size=size, fill_value=0, skip_negative_idx=skip_negative_idx, **kwargs
    )


def _assert_matches_reference(name, actual, desired):
    """The answer of a driver is the one of the reference - group by group for
    the collecting function, whose driver hands out the list of the groups."""
    if name == "array":
        assert len(actual) == len(desired)
        for actual_group, desired_group in zip(actual, desired):
            # strict: an empty group is the empty sequence, not a scalar that
            # an empty array would broadcast against
            np.testing.assert_array_equal(
                actual_group, np.asarray(desired_group, dtype=actual_group.dtype), strict=True
            )
        return
    np.testing.assert_allclose(actual, desired, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("n_groups_requested", [-1, 4, 6], ids=["scanned", "resolved", "larger"])
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_resolves_n_groups_itself(name, n_groups_requested):
    """Every sequential driver resolves ``n_groups`` from the number of the
    groups the call asks for - -1: none, so one past the largest index - or
    from the one a parallel driver resolved already and hands on, which comes
    back without a scan: the answer of the reference to both."""
    actual = _call_sequential_driver(name, GROUP_IDX, n_groups_requested, False)
    _assert_matches_reference(name, actual, _reference(name, GROUP_IDX, n_groups_requested, False))


@pytest.mark.parametrize(
    "group_idx, n_groups_requested, message",
    [
        pytest.param(np.array([0, -1, 1]), -1, NEGATIVE_INDICES, id="negative"),
        pytest.param(GROUP_IDX, 2, TOO_LARGE_FOR_SIZE.format(size=2), id="too-large"),
    ],
)
@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_complains_about_indices(name, group_idx, n_groups_requested, message):
    """The complaint about the indices is the one of the validation module, out
    of every sequential driver as well - the parallel driver falls back to it
    with the number of the groups it resolved."""
    with pytest.raises(ValueError, match=re.escape(message)):
        _call_sequential_driver(name, group_idx, n_groups_requested, False)


@pytest.mark.parametrize("name", sorted(_HANDLES))
def test_sequential_driver_skips_negative_indices_on_request(name):
    """A negative index the call asks to skip is no complaint: its row
    belongs to no group - the answer of the reference."""
    group_idx = np.where(np.arange(len(GROUP_IDX)) == 1, -1, GROUP_IDX)
    actual = _call_sequential_driver(name, group_idx, -1, True)
    _assert_matches_reference(name, actual, _reference(name, group_idx, -1, True))
