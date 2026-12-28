"""The stub of a kernel: its signature with the arguments the operation has of
its own, as a python function and as the typing function jitted code calls.
"""

import functools
import linecache
from collections.abc import Callable
from typing import Any, cast, overload

import numba as nb
import numpy as np

from numpy_groupies.dtypes import (
    is_temporal_input,
    resolve_sum_dtype,
    widen_strings,
)
from numpy_groupies.fills import unwrap_scalar_fill
from numpy_groupies.functions import ADDING_FUNCTIONS, Extras, ExtraValue, func_extras
from numpy_groupies.npg_numba.jit import register_overload
from numpy_groupies.npg_numba.kernel.checks import (
    FLAT_INPUT,
    NUMERIC_VALUES,
    cast_fill,
    check_fill_type,
    check_input_lengths,
    check_size_type,
    plan_fill,
    resolve_array_type,
    resolve_default_driver_fill,
    resolve_default_fill,
    resolve_fill_plan,
    resolve_fill_type,
    resolve_kernel_inputs,
    resolve_numpy_dtype,
    take_fill,
)
from numpy_groupies.npg_numba.kernel.rules import rule_same
from numpy_groupies.npg_numba.kernel.temporal import (
    fit_temporal_fill,
    fit_temporal_tick,
    is_temporal_type,
    plan_temporal_fill,
    temporal_fill_scalar,
    temporal_gate,
    tick_fill,
)
from numpy_groupies.temporal import resolve_temporal_fill_tick
from numpy_groupies.typing import AFillScalar, AFillValue, AResult, AScalar
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    LENGTH_MISMATCH,
    NON_INTEGER_GROUP_IDX,
    TEMPORAL_KINDS,
    check_complex_function,
    check_fill_held,
    check_position_or_count_fill,
    check_size_is_integer,
    check_string_function,
    is_beyond_float_range,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
    resolve_fill_result,
    resolve_untaken_fill,
)

# the defaults of the own arguments of the operations, as in
# ``functions.FUNC_EXTRAS`` - except ``dx``, carried as the integer 1: a float
# in the driver slot compiles the trapezoid kernel ~3% slower
KERNEL_ARGUMENT_DEFAULTS: dict[str, ExtraValue] = {"dx": 1}

# what the python half of a kernel call hands the driver: the two checked
# arrays, the resolved dtype pair and the resolved fill value
_PythonCall = tuple[Any, Any, np.dtype, np.dtype, AFillScalar]

# what the typing function of a kernel resolves once per compiled signature:
# the dtype pair, the default fill value, and the compiled function that hands
# a fill of the caller to the driver with the plan it takes
_TypingCall = tuple[np.dtype, np.dtype, AFillScalar, Callable[..., Any], tuple[Any, ...]]

# the two halves of a kernel call; one kernel of an operation is the pair of
# the python entry point and the typing function of the overload
_PythonPrologue = Callable[[Any, Any, int, AFillScalar | None], _PythonCall]
_TypingPrologue = Callable[[Any, Any, Any], _TypingCall]
_Kernel = tuple[Callable[..., Any], Callable[..., Any]]


def _check_input_lengths(group_idx: Any, a: Any) -> None:
    """Refuse an ``a`` of another length than ``group_idx`` - the value check
    of the python call, the counterpart of ``check_input_lengths``."""
    if len(a) != len(group_idx):
        raise ValueError(LENGTH_MISMATCH)


def _kernel_checks(group_idx: Any, a: Any) -> tuple[Any, Any]:
    """The checks every call of a kernel does: the flat input, the numeric
    values and the integer labels, plus the length check."""
    group_idx, a = resolve_kernel_inputs(group_idx, a)
    _check_input_lengths(group_idx, a)
    return group_idx, a


def _check_kernel_takes_values(stub_name: str, values_dtype: np.dtype) -> None:
    """Refuse values the function of the kernel is not defined for, by their dtype alone, as ``aggregate()`` does:
    dates and durations, strings, complex values.  Asked by the python call and by the typing function."""
    if values_dtype.kind in TEMPORAL_KINDS:
        temporal_gate(stub_name, values_dtype)
    elif values_dtype.kind == "c":
        check_complex_function(stub_name)
    elif is_string_dtype(values_dtype):
        check_string_function(stub_name)


def _python_prologue(
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar,
    default_is_nat: bool,
    stub_name: str,
) -> _PythonPrologue:
    """The python half of a call of a kernel: the arrays, the dtypes and the
    fill the driver takes, by the dtype rule of the typing function and the
    fill check of ``aggregate()`` (``resolve_fill_plan``).
    """

    def resolve(group_idx: Any, a: Any, size: int, fill_value: AFillScalar | None) -> _PythonCall:
        # a fill of no dimension is the scalar it holds, as for aggregate()
        fill_value = cast("AFillScalar | None", unwrap_scalar_fill(fill_value))
        group_idx, a = resolve_kernel_inputs(group_idx, a)
        if a.dtype.kind not in "biuf":
            # (every kernel takes real numbers: asked of them, the two cost a call of 10 values 5 %)
            _check_kernel_takes_values(stub_name, a.dtype)
            # a fill that is longer than the strings widens them, as it does
            # for ``aggregate()`` - compiled code knows the type of the result
            # alone, and refuses the fill
            a = widen_strings(a, stub_name, fill_value, None)
        if fill_value is not None:
            # a kernel that takes no fill refuses one, and takes its placeholder for the default
            fill_value = cast("AFillScalar | None", resolve_untaken_fill(stub_name, fill_value))
        if fill_value is DEFAULT_FILL_VALUE:
            # the marker of aggregate()'s default asks for the kernel's own
            fill_value = None
        if fill_value is not None:
            # the kind of the fill before any conversion, as for aggregate()
            # and as the typing function asks it of its type
            check_fill_held(fill_value, resolve_fill_result(stub_name, None, a.dtype))
            check_position_or_count_fill(stub_name, fill_value)
        _check_input_lengths(group_idx, a)
        out_dtype, aux_dtype = rule(resolve_array_type(a.dtype))
        if fill_value is None:
            fill_value = resolve_default_driver_fill(stub_name, fill_default, out_dtype)
        elif out_dtype.kind in TEMPORAL_KINDS:
            fill_value = temporal_fill_scalar(fill_value, out_dtype, default_is_nat)
        else:
            # a kernel takes no dtype: the answer widens for the fill
            filled_dtype, held_fill = resolve_fill_plan(stub_name, out_dtype, fill_value, False)  # (no dtype requested)
            fill_value = cast("AFillScalar", held_fill)
            if filled_dtype != out_dtype:
                aux_dtype = np.promote_types(aux_dtype, filled_dtype)
                out_dtype = filled_dtype
        return group_idx, a, out_dtype, aux_dtype, fill_value

    return resolve


def _is_default_fill_type(fill_type: Any) -> bool:
    """Whether the type of the fill asks for the default: None, the numba type
    of a None, or an omitted argument whose value is None."""
    if fill_type is None or isinstance(fill_type, nb.types.NoneType):
        return True
    return bool(isinstance(fill_type, nb.types.Omitted) and fill_type.value is None)


def _typing_prologue(
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar,
    default_is_nat: bool,
    stub_name: str,
    tick: Callable[..., Any] | None = None,
) -> _TypingPrologue:
    """The compile-time half of a call of a kernel: the dtypes, the default
    fill and the fill plan the typing function of the overload resolves.

    What a type knows (shape, dtypes, the kind of the fill) is refused here in
    the words of the python call; the length check goes to the
    implementation (``check_input_lengths``), and what depends on the value of
    the fill to the compiled function the plan names (``plan_fill``,
    ``plan_temporal_fill``).
    """

    def prepare(group_idx: Any, a: Any, fill_value: Any) -> _TypingCall:
        # a multidimensional group_idx would be walked by row and answered
        # with a result that is quietly wrong
        if getattr(group_idx, "ndim", -1) != 1 or getattr(a, "ndim", -1) != 1:
            raise nb.TypingError(FLAT_INPUT)
        # an index numba does not know: a float one is rounded by the caller,
        # a bool one is not an index at all
        if not is_integer_dtype(resolve_numpy_dtype(getattr(group_idx, "dtype", None))):
            raise nb.TypingError(NON_INTEGER_GROUP_IDX)
        a_dtype = resolve_numpy_dtype(getattr(a, "dtype", None))
        temporal = a_dtype is not None and a_dtype.kind in TEMPORAL_KINDS
        if a_dtype is None or not (temporal or is_string_dtype(a_dtype) or is_numeric_dtype(a_dtype)):
            raise nb.TypingError(NUMERIC_VALUES)
        try:
            _check_kernel_takes_values(stub_name, a_dtype)
        except TypeError as err:
            raise nb.TypingError(str(err)) from None
        # the kind before the fit; a complaint about the fill is the exception
        # of the package (numba hands it on), with the type where the python
        # call names the value
        if not _is_default_fill_type(fill_value):
            resolve_untaken_fill(stub_name, resolve_fill_type(fill_value))
            check_fill_type(resolve_fill_type(fill_value), resolve_fill_result(stub_name, None, a_dtype))
        if temporal and tick is not None:
            # the tick kernel answers the ticks - viewed back into the unit -
            # and fills with a tick
            out_dtype, aux_dtype = rule_same(a)
            default_tick = resolve_temporal_fill_tick(None, out_dtype, default_is_nat)
            if _is_default_fill_type(fill_value):
                return out_dtype, aux_dtype, default_tick, take_fill, ()
            plan = plan_temporal_fill(fill_value, out_dtype, default_is_nat)
            return out_dtype, aux_dtype, default_tick, fit_temporal_tick, plan
        out_dtype, aux_dtype = rule(a)
        if _is_default_fill_type(fill_value):
            return out_dtype, aux_dtype, resolve_default_driver_fill(stub_name, fill_default, out_dtype), take_fill, ()
        if out_dtype.kind in TEMPORAL_KINDS:
            default_fill = resolve_default_fill(fill_default, out_dtype)
            # (the default of the answer is the value whose type the tick takes)
            temporal_plan = (*plan_temporal_fill(fill_value, out_dtype, default_is_nat), default_fill)
            return out_dtype, aux_dtype, default_fill, fit_temporal_fill, temporal_plan
        filled_dtype, fit, plan = plan_fill(fill_value, out_dtype)
        if filled_dtype != out_dtype:
            aux_dtype = np.promote_types(aux_dtype, filled_dtype)
        return filled_dtype, aux_dtype, resolve_default_driver_fill(stub_name, fill_default, filled_dtype), fit, plan

    return prepare


# numba has no float16: its values are computed in float32, those of a sum in float64 (dtypes rather than scalar types:
# a cast into a dtype skips the reading of the type)
FLOAT16 = np.dtype(np.float16)
FLOAT32 = np.dtype(np.float32)


def widen_float16(a: Any, func: str | None, fill_value: Any, dtype: Any = None) -> tuple[Any, bool]:
    """The values numba computes ``func`` on (None: a callable of the caller), and whether their result is rounded
    back to float16 (``round_float16``): float16 values widened to float32, which holds every one of them exactly,
    rounded back where no dtype was asked for and the fill of the caller, one of no dimension the scalar it holds,
    is no number beyond the range of float16 (``is_float16_fill``); any other values as they are, not rounded.
    The values of a sum that is rounded back are widened to the dtype it is added up in
    (``dtypes.resolve_sum_dtype``): the kernel hands it out in that one, and it is rounded once.
    ``array([1.5], dtype=float16)`` becomes ``(array([1.5], dtype=float32), True)``, with ``fill_value=1e5``
    ``(array([1.5], dtype=float32), False)``.
    """
    if getattr(a, "dtype", None) != FLOAT16:
        return a, False
    if isinstance(fill_value, np.ndarray):
        # (the fill of a bare kernel, read at no entry)
        fill_value = unwrap_scalar_fill(cast("AFillValue", fill_value))
    # (asked of the fill of the caller: the float32 the driver takes may round it onto the edge of the range of
    # float16)
    is_rounded_back = dtype is None and is_float16_fill(fill_value)
    width = resolve_sum_dtype(FLOAT32) if is_rounded_back and func in ADDING_FUNCTIONS else FLOAT32
    return a.astype(width), is_rounded_back


def is_float16_fill(fill_value: Any) -> bool:
    """Whether the answer of float16 values, computed in a wider dtype by the
    kernel, is rounded back to float16 where no dtype was asked for: unless
    the fill is beyond the range of float16, which widens the answer to
    float32 at least (``dtypes.widen_for_fill``)."""
    return not is_beyond_float_range(fill_value, np.float16)


@overload
def round_float16(ret: AResult) -> AResult: ...
@overload
def round_float16(ret: list[AResult]) -> list[AResult]: ...
def round_float16(ret: AResult | list[AResult]) -> AResult | list[AResult]:
    """The result of a kernel that ran on the wider floats its float16 input was
    widened to: float results are rounded back to the input dtype (every
    float16 survives the widening exactly), other kinds pass through - and the
    collecting function's list of group arrays, rounded entry by entry.  A
    result beyond the largest float16 is its infinity, no fault of the call
    to warn about."""
    if isinstance(ret, list):
        return [round_float16(one) for one in ret]
    if ret.dtype.kind != "f":
        return ret
    with np.errstate(over="ignore"):
        return cast("AResult", ret.astype(np.float16))


def _pick_driver(
    driver: Callable[..., Any],
    string_driver: Callable[..., Any] | None,
    integer_driver: Callable[..., Any] | None,
    a: Any,
) -> Callable[..., Any]:
    """The sequential driver of the values of the numba type ``a``: the one
    of strings or of integers and flags where the operation has one of its
    own (``build_kernel``, ``build_custom_kernel``)."""
    values_type = getattr(a, "dtype", None)
    if string_driver is not None and isinstance(values_type, nb.types.UnicodeCharSeq):
        return string_driver
    if integer_driver is not None and isinstance(values_type, (nb.types.Integer, nb.types.Boolean)):
        return integer_driver
    return driver


def _call_kernel_stub(
    name: str,
    call: Callable[..., AResult | list[AResult]],
    resolve: _PythonPrologue,
    group_idx: Any,
    a: Any,
    size: int,
    fill_value: AScalar | None,
    skip_negative_idx: bool,
    *extra_args: ExtraValue,
) -> AResult | list[AResult]:
    """The answer of the python call of a kernel, the own arguments of the
    operation handed to the drivers as one tuple.  A float16 input is widened
    for the driver (exactly) and the answer rounded back (``widen_float16``).
    """
    a, rounds_to_float16 = widen_float16(a, name, fill_value)
    group_idx, a, out_dtype, aux_dtype, fill = resolve(group_idx, a, size, fill_value)
    ret = call(group_idx, a, size, out_dtype, aux_dtype, fill, extra_args, skip_negative_idx)
    return round_float16(ret) if rounds_to_float16 else ret


# the stub, the typing function and its implementation, written out per
# signature: numba compares the typing function with its implementation
# argument by argument, and binds a jitted call against the own arguments of
# the operation, so they cannot be a ``*args``.  ``_kernel_builder`` fills the
# signature from ``functions.FUNC_EXTRAS`` into the one source.
_KERNEL_SOURCE = """
def build(name, driver, call, resolve, prepare, tick, tick_python, default_is_nat, string_driver, integer_driver):
    def stub(
        group_idx: Any, a: Any, {parameters}size: int = -1, fill_value: float | None = None, skip_negative_idx: bool = False
    ) -> Any:
        check_size_is_integer(size)
        if tick is not None and is_temporal_input(a):
            # the temporal input is handed to the kernel of the ticks, the
            # answer viewed back into the unit
            group_idx, a = _kernel_checks(group_idx, a)
            temporal_gate(name, a.dtype)
            ticks = a.view(np.int64)
            fill = tick_fill(fill_value, a.dtype, default_is_nat)
            return tick_python(group_idx, ticks, {names}size, fill, skip_negative_idx).view(a.dtype)
        return _call_kernel_stub(name, call, resolve, group_idx, a, size, fill_value, skip_negative_idx{arguments})

    def typing(
        group_idx: Any, a: Any, {parameters}size: int = -1, fill_value: float | None = None, skip_negative_idx: bool = False
    ) -> Any:
        check_size_type(size)
        out_dtype, aux_dtype, default_fill, fit, plan = prepare(group_idx, a, fill_value)
        if tick is not None and is_temporal_type(a):

            def _temporal_impl(
                group_idx: Any,
                a: Any,
                {parameters}size: int = -1,
                fill_value: float | None = None,
                skip_negative_idx: bool = False,
            ) -> Any:
                check_input_lengths(group_idx, a)
                ticks = a.view(np.int64)
                fill = default_fill if fill_value is None else fit(fill_value, plan)
                return tick(group_idx, ticks, {names}size, fill, skip_negative_idx).view(a.dtype)

            _temporal_impl.__qualname__ = name + "_temporal_impl"
            return _temporal_impl

        values_driver = _pick_driver(driver, string_driver, integer_driver, a)

        def _kernel_impl(
            group_idx: Any,
            a: Any,
            {parameters}size: int = -1,
            fill_value: float | None = None,
            skip_negative_idx: bool = False,
        ) -> Any:
            check_input_lengths(group_idx, a)
            if fill_value is None:
                return values_driver(group_idx, a, size, out_dtype, aux_dtype, default_fill, skip_negative_idx{arguments})
            else:
                fill = cast_fill(fit(fill_value, plan), out_dtype)
                return values_driver(group_idx, a, size, out_dtype, aux_dtype, fill, skip_negative_idx{arguments})

        _kernel_impl.__qualname__ = name + "_kernel_impl"
        return _kernel_impl

    return stub, typing
"""


@functools.cache
def _kernel_builder(extras: Extras) -> Callable[..., _Kernel]:
    """The builder of the stub and the typing function of a kernel whose
    operation takes ``extras``.  The source is registered with ``linecache``,
    so a traceback shows the line and ``njit_stable`` fingerprints the body.
    """
    parameters = "".join(
        f"{extra}: {annotation} = {KERNEL_ARGUMENT_DEFAULTS.get(extra, default)!r}, "
        for extra, annotation, default in extras
    )
    names = "".join(f"{extra}, " for extra, _annotation, _default in extras)
    # the driver takes the arguments of the operation one by one, behind the
    # fill value and whether a negative index is skipped
    arguments = "".join(f", {extra}" for extra, _annotation, _default in extras)
    source = _KERNEL_SOURCE.format(parameters=parameters, names=names, arguments=arguments)
    filename = f"<{__name__} kernel({names.rstrip(', ')})>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    # the names the source uses, and the module the functions belong to:
    # numba mangles the symbol of an implementation from its module and its
    # qualname
    names_of_source = {
        "__name__": __name__,
        "Any": Any,
        "np": np,
        "is_temporal_input": is_temporal_input,
        "_call_kernel_stub": _call_kernel_stub,
        "is_temporal_type": is_temporal_type,
        "temporal_gate": temporal_gate,
        "_kernel_checks": _kernel_checks,
        "_pick_driver": _pick_driver,
        "check_input_lengths": check_input_lengths,
        "check_size_is_integer": check_size_is_integer,
        "check_size_type": check_size_type,
        "cast_fill": cast_fill,
        "tick_fill": tick_fill,
    }
    namespace: dict[str, Any] = {}
    exec(compile(source, filename, "exec"), names_of_source, namespace)  # noqa: S102 - the source is the template above
    builder: Callable[..., _Kernel] = namespace["build"]
    return builder


# the typing functions of the kernels, by the name of their operation - the
# test suite compares their signature with the stub's
_TYPING_FUNCTIONS: dict[str, Callable[..., Any]] = {}


def make_stub(
    stub_name: str,
    driver: Callable[..., AResult | list[AResult]],
    call: Callable[..., AResult | list[AResult]],
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar,
    doc: str | None,
    tick: Callable[..., Any] | None = None,
    tick_python: Callable[..., Any] | None = None,
    string_driver: Callable[..., Any] | None = None,
    integer_driver: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """The kernel of one variant: the function named after its operation
    (``mean``, ``nanmean``) with its signature (own arguments first, ``size``
    and ``fill_value`` last).

    From python it resolves the dtypes itself (``_python_prologue``) and
    ``call`` picks the sequential or the parallel driver; from jitted code the
    ``@overload`` resolves them at compile time (``_typing_prologue``) and
    calls the sequential driver - ``string_driver`` for strings and
    ``integer_driver`` for integers and flags, where the operation has one.
    ``tick`` and ``tick_python`` are the same two ways to the kernel of the
    ticks.  ``fill_value=None`` asks for the default of the function.
    """

    # a nan fill of dates or durations is the kernel's default, as for
    # aggregate()
    default_is_nat = fill_default != fill_default
    resolve = _python_prologue(rule, fill_default, default_is_nat, stub_name)
    prepare = _typing_prologue(rule, fill_default, default_is_nat, stub_name, tick)
    stub, typing = _kernel_builder(func_extras(stub_name))(
        stub_name, driver, call, resolve, prepare, tick, tick_python, default_is_nat, string_driver, integer_driver
    )
    _TYPING_FUNCTIONS[stub_name] = typing

    stub.__name__ = stub.__qualname__ = stub_name
    stub.__module__ = __name__
    # the name of the operation in the qualname: numba mangles the symbol
    # from module and qualname
    typing.__name__ = f"_typing_{stub_name}"
    typing.__qualname__ = f"_typing_{stub_name}"
    typing.__module__ = __name__
    stub.__doc__ = (
        f"{doc or f'The {stub_name} of every group'} - the compiled kernel, "
        "callable from jitted code and from python with the same arguments."
    )

    # no cache option: the shim of an overload is compiled outside
    # ``njit_stable``, and its cache key misses the identity of the captured
    # driver (a nan form could run the code of the plain one); it compiles in
    # microseconds, the driver stays cached
    register_overload(stub)(typing)

    return stub
