"""The stub of a kernel: its signature with the arguments the operation has of
its own, as a python function and as the typing function jitted code calls.
"""

import functools
import linecache
from collections.abc import Callable
from typing import Any, cast

import numba as nb
import numpy as np

from numpy_groupies.dtypes import (
    TEMPORAL_KINDS,
    is_temporal_input,
    widen_strings,
)
from numpy_groupies.fills import (
    check_fill_kind,
    check_position_or_count_fill,
    fill_kind_refusal,
    position_or_count_refusal,
    unwrap_scalar_fill,
)
from numpy_groupies.functions import Extras, ExtraValue, func_extras
from numpy_groupies.npg_numba.jit import register_overload
from numpy_groupies.npg_numba.kernel.checks import (
    FLAT_INPUT,
    NO_FILL_REFUSAL,
    NUMERIC_VALUES,
    check_input_lengths,
    check_string_kernel,
    is_integer_fill_type,
    plan_fill,
    resolve_array_type,
    resolve_default_fill,
    resolve_fill_plan,
    resolve_fill_type,
    resolve_fill_type_kind,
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
from numpy_groupies.typing import AFillScalar, AResult, AScalar
from numpy_groupies.validation import (
    DEFAULT_FILL_VALUE,
    EMPTY_GROUP_IDX,
    LENGTH_MISMATCH,
    NON_INTEGER_GROUP_IDX,
    OBJECT_COLUMN_NOT_FOR_NUMBA,
    is_beyond_float_range,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

# ---------------------------------------------------------------------------
# the arguments an operation has of its own - the variance ``ddof``, the
# quantile ``q`` and its ``method``, the trapezoid ``dx``, the sort ``reverse``,
# the ``k`` and ``largest`` of the topk - are the ones of the table of the
# package (``numpy_groupies.functions.FUNC_EXTRAS``), named as the caller names
# them all the way from the kernel signature to the signature of the driver.

# the kernels' defaults for their own argument, as in the table
# (``numpy_groupies.functions.FUNC_EXTRAS``) - except the trapezoid ``dx``,
# carried as the integer 1: a float in the driver slot compiles the trapezoid
# kernel a few percent slower (the nan variant measured ~3% slower).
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
    """Refuse an empty ``group_idx`` and an ``a`` of another length - the two
    value checks of the python call, the twin of ``check_input_lengths``."""
    if len(group_idx) == 0:
        raise ValueError(EMPTY_GROUP_IDX)
    if len(a) != len(group_idx):
        raise ValueError(LENGTH_MISMATCH)


def _kernel_checks(group_idx: Any, a: Any) -> tuple[Any, Any]:
    """The checks every call of a kernel does: the flat input, the numeric
    values and the integer labels, plus the two value checks."""
    group_idx, a = resolve_kernel_inputs(group_idx, a)
    _check_input_lengths(group_idx, a)
    return group_idx, a


def _python_prologue(
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar,
    default_is_nat: bool,
    reject_fill: bool,
    stub_name: str,
) -> _PythonPrologue:
    """The python half of a call of a kernel: everything between the arguments
    of the signature and the arguments of the driver.  What the typing function
    answers by rule once per compiled signature, this answers by hand once per
    call - the same dtype rule, and the fill checked by the very function
    ``aggregate()`` of this backend checks it with (``resolve_fill_plan``), so
    the two cannot disagree.
    """

    def resolve(group_idx: Any, a: Any, size: int, fill_value: AFillScalar | None) -> _PythonCall:
        # a fill of no dimension is the scalar it holds, as for aggregate()
        fill_value = cast("AFillScalar | None", unwrap_scalar_fill(fill_value))
        if fill_value is DEFAULT_FILL_VALUE:
            # the marker of aggregate()'s default asks for the kernel's own
            fill_value = None
        group_idx, a = resolve_kernel_inputs(group_idx, a)
        if a.dtype.kind in TEMPORAL_KINDS:
            temporal_gate(stub_name, a.dtype)
        elif is_string_dtype(a.dtype):
            check_string_kernel(stub_name)
            # a fill that is longer than the strings widens them, as it does
            # for ``aggregate()`` - compiled code knows the type of the result
            # alone, and refuses the fill
            a = widen_strings(a, stub_name, fill_value, None)
        # the kind question of the python half, the twin of the one the typing
        # function asks: no number of the values is a date and no duration,
        # and neither is a value of the other kind - asked before any
        # conversion, which reads the one as the ticks of the other
        check_fill_kind(fill_value, a.dtype)
        # (no temporal operation stands before a kernel to refuse a date or a
        # duration as a position or a count - it is refused here)
        check_position_or_count_fill(stub_name, fill_value, refuses_temporal=True)
        if reject_fill and fill_value is not None:
            # this driver cannot place a fill value - saying so beats ignoring
            # the argument silently
            raise ValueError(NO_FILL_REFUSAL.format(name=stub_name))
        _check_input_lengths(group_idx, a)
        out_dtype, aux_dtype = rule(resolve_array_type(a.dtype))
        if fill_value is None:
            fill_value = resolve_default_fill(fill_default, out_dtype)
        elif out_dtype.kind in TEMPORAL_KINDS:
            fill_value = temporal_fill_scalar(fill_value, out_dtype, default_is_nat)
        else:
            # a kernel takes no dtype: the answer widens for the fill
            filled_dtype, held_fill = resolve_fill_plan(stub_name, out_dtype, fill_value, requested=False)
            fill_value = cast("AFillScalar", held_fill)
            if filled_dtype != out_dtype:
                aux_dtype = np.promote_types(aux_dtype, filled_dtype)
                out_dtype = filled_dtype
        return group_idx, a, out_dtype, aux_dtype, fill_value

    return resolve


def _is_default_fill_type(fill_type: Any) -> bool:
    """Whether the argument of the signature asks for the default fill value -
    the None of the default arrives as the default itself, as the numba type
    of a None the caller passed, or as an omitted argument's value."""
    if fill_type is None or isinstance(fill_type, nb.types.NoneType):
        return True
    return bool(isinstance(fill_type, nb.types.Omitted) and fill_type.value is None)


def _typing_prologue(
    rule: Callable[[nb.types.Type], tuple[np.dtype, np.dtype]],
    fill_default: AScalar,
    default_is_nat: bool,
    reject_fill: bool,
    stub_name: str,
    tick: Callable[..., Any] | None = None,
) -> _TypingPrologue:
    """The compile-time half of a call of a kernel: what the typing function of
    the overload answers before it returns the implementation.

    Shape and dtype are what a type knows, so the flat input, the numeric
    values and the integer labels are refused here; the two value checks go to
    the implementation (``check_input_lengths``).  The fill value is decided as far
    as a type reaches - by the rule the python half asks of the value, stated
    on types (``plan_fill``, ``plan_temporal_fill``): a fill of a type the
    answer does not hold is refused here, with the exception and the words of
    the python call, and what depends on the value is left to the compiled
    function the plan names, which runs once per call.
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
        if a_dtype is not None and a_dtype.kind == "O":
            # the compiled driver has no dtype for the values of an object
            # column - the complaint is the one of the package.  A call from
            # compiled code never reaches it: numba refuses the values of an
            # object array itself, before the typing of the call is asked for
            raise TypeError(OBJECT_COLUMN_NOT_FOR_NUMBA)
        temporal = a_dtype is not None and a_dtype.kind in TEMPORAL_KINDS
        if is_string_dtype(a_dtype):
            # strings are counted, ordered and handed out, by the kernels that
            # compute nothing with their values
            try:
                check_string_kernel(stub_name)
            except TypeError as err:
                raise nb.TypingError(str(err)) from None
        elif not temporal and not is_numeric_dtype(a_dtype):
            raise nb.TypingError(NUMERIC_VALUES)
        if temporal and a_dtype is not None:
            try:
                temporal_gate(stub_name, a_dtype)
            except TypeError as err:
                raise nb.TypingError(str(err)) from None
        # the kind question before the fit question: a date and a duration
        # reach this function as a type and not as a value, which is enough
        # to say that no number of the values is one of them.  A complaint
        # about the fill raised here is the exception of the package, which
        # numba hands on as it is, and not the TypingError of the compiler -
        # with the type of the fill where the python call names its value
        fill_type = resolve_fill_type(fill_value)
        fill_kind = resolve_fill_type_kind(fill_type)
        if fill_kind in ("M", "m") and (a_dtype is None or a_dtype.kind != fill_kind):
            raise fill_kind_refusal(f"fill_value {fill_type}", fill_kind, a_dtype)
        # the fill of a position and of a count is an integer, as the python
        # half asks of the value - here a type, in the same words
        refusal = position_or_count_refusal(stub_name)
        if refusal is not None and not is_integer_fill_type(fill_value):
            raise TypeError(refusal.format(func=stub_name, fill=fill_type))
        if reject_fill and not _is_default_fill_type(fill_value):
            raise nb.TypingError(NO_FILL_REFUSAL.format(name=stub_name))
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
        if reject_fill or _is_default_fill_type(fill_value):
            return out_dtype, aux_dtype, resolve_default_fill(fill_default, out_dtype), take_fill, ()
        if out_dtype.kind in TEMPORAL_KINDS:
            default_fill = resolve_default_fill(fill_default, out_dtype)
            # (the default of the answer is the value whose type the tick takes)
            temporal_plan = (*plan_temporal_fill(fill_value, out_dtype, default_is_nat), default_fill)
            return out_dtype, aux_dtype, default_fill, fit_temporal_fill, temporal_plan
        filled_dtype, fit, plan = plan_fill(fill_value, out_dtype)
        if filled_dtype != out_dtype:
            aux_dtype = np.promote_types(aux_dtype, filled_dtype)
        return filled_dtype, aux_dtype, resolve_default_fill(fill_default, filled_dtype), fit, plan

    return prepare


# the three functions of the one signature of an operation - the stub (the
# python entry point), the typing function of its overload and the
# implementation that function returns - each spelling the signature out
# rather than having it assembled: numba compares the typing function with
# the implementation it returns, argument names and annotations included, and
# the argument an operation has of its own is what a caller of the kernel
# reads the signature for.  Their bodies are shared: the stub of every kernel
# calls the driver through the helper below, and the implementation asks the
# same two questions - the two input checks and the fill value.  Only the
# signatures differ, which ``_kernel_builder`` fills into the one source.


def is_float16_fill(fill_value: Any) -> bool:
    """Whether the answer of float16 values, computed in float32 by the
    kernel, is rounded back to float16 where no dtype was asked for: unless
    the fill is beyond the range of float16, which widens the answer to
    float32 at least (``dtypes.widen_for_fill``)."""
    return not is_beyond_float_range(fill_value, np.float16)


def round_float16(ret: Any) -> AResult | list[AResult]:
    """The result of a kernel that ran on the float32 its float16 input was
    widened to: float results are rounded back to the input dtype (every
    float16 survives the widening exactly), other kinds pass through - and the
    collecting function's list of group arrays, rounded entry by entry.  A
    result beyond the largest float16 is its infinity, no fault of the call
    to warn about (#291)."""
    with np.errstate(over="ignore"):
        if isinstance(ret, np.ndarray):
            return ret.astype(np.float16) if ret.dtype.kind == "f" else ret
        return [one.astype(np.float16) if one.dtype.kind == "f" else one for one in ret]


def _call_kernel_stub(
    call: Callable[..., AResult | list[AResult]],
    resolve: _PythonPrologue,
    group_idx: Any,
    a: Any,
    size: int,
    fill_value: AScalar | None,
    skip_negative_idx: bool,
    *extra_args: ExtraValue,
) -> AResult | list[AResult]:
    """The python half of a call of a kernel: the two arrays, the size, the two
    dtypes, the fill value and what a negative index does - plus, for an
    operation that has them, the arguments of its own (the ``ddof``, the
    ``dx``, the ``reverse`` flag, the quantile and its method), handed to the
    call of the drivers as one tuple.

    A float16 input is widened to float32 ahead of the driver, an inexact
    result rounded back after it: numba has no float16, and the values survive
    the widening cast exactly.  From jitted code a float16 never reaches this
    point - the typing sees no float16 signatures - so the branch costs the
    python call one dtype comparison.
    """
    is16 = getattr(a, "dtype", None) == np.float16
    if is16:
        a = a.astype(np.float32)
    group_idx, a, out_dtype, aux_dtype, fill = resolve(group_idx, a, size, fill_value)
    ret = call(group_idx, a, size, out_dtype, aux_dtype, fill, extra_args, skip_negative_idx)
    return round_float16(ret) if is16 and is_float16_fill(fill) else ret


# The two functions of a kernel, written out per signature.  The arguments an
# operation has of its own are part of the signature - by their names, their
# annotations and their defaults - and numba binds a jitted call against the
# signature of the typing function, so the functions cannot take them as a
# ``*args``: the source is filled in from the table of the package
# (``numpy_groupies.functions.FUNC_EXTRAS``) and compiled once per signature.
# The names the source uses are handed to it by ``_kernel_builder``; what differs per
# kernel reaches the two functions through the closure of ``build``.
_KERNEL_SOURCE = """
def build(name, driver, call, resolve, prepare, tick, tick_python, default_is_nat):
    def stub(
        group_idx: Any, a: Any, {parameters}size: int = -1, fill_value: float | None = None, skip_negative_idx: bool = False
    ) -> Any:
        if tick is not None and is_temporal_input(a):
            # the temporal input is handed to the kernel of the ticks, the
            # answer viewed back into the unit
            group_idx, a = _kernel_checks(group_idx, a)
            temporal_gate(name, a.dtype)
            ticks = a.view(np.int64)
            fill = tick_fill(fill_value, a.dtype, default_is_nat)
            return tick_python(group_idx, ticks, {names}size, fill, skip_negative_idx).view(a.dtype)
        return _call_kernel_stub(call, resolve, group_idx, a, size, fill_value, skip_negative_idx{arguments})

    def typing(
        group_idx: Any, a: Any, {parameters}size: int = -1, fill_value: float | None = None, skip_negative_idx: bool = False
    ) -> Any:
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

        def _kernel_impl(
            group_idx: Any,
            a: Any,
            {parameters}size: int = -1,
            fill_value: float | None = None,
            skip_negative_idx: bool = False,
        ) -> Any:
            check_input_lengths(group_idx, a)
            if fill_value is None:
                return driver(group_idx, a, size, out_dtype, aux_dtype, default_fill, skip_negative_idx{arguments})
            else:
                fill = fit(fill_value, plan)
                return driver(group_idx, a, size, out_dtype, aux_dtype, fill, skip_negative_idx{arguments})

        _kernel_impl.__qualname__ = name + "_kernel_impl"
        return _kernel_impl

    return stub, typing
"""


@functools.cache
def _kernel_builder(extras: Extras) -> Callable[..., _Kernel]:
    """The builder of the two functions of a kernel - the python entry point
    and the typing function of the overload - for the operations that take
    ``extras`` as the arguments of their own.

    Both end at the same compiled driver with the same arguments, the ones of
    the operation behind the fill value in the order of the table.  The source
    is registered with ``linecache``, so that a traceback shows the line and
    the fingerprint of a dispatcher (``njit_stable``) covers the body.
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
        "check_input_lengths": check_input_lengths,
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
    reject_fill: bool = False,
    tick: Callable[..., Any] | None = None,
    tick_python: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Create the kernel of one variant: the function of the name of its
    operation (``mean``, ``nanmean``) with the signature of that operation.

    The stub is one function with two ways in.  From python the dtypes are
    resolved itself (``_python_prologue``) and ``call`` picks the driver - the
    sequential one or, where the cost model of the threads says it pays, the
    parallel one, as ``aggregate()`` does (``kernel.call``).  From jitted code
    the ``@overload`` resolves the dtype rule at compile time
    (``_typing_prologue``) and calls the sequential ``driver``: compiled code
    that calls a parallel function is not cached on disk.  ``tick`` and
    ``tick_python`` are the two ways to the kernel of the ticks, in the same
    manner.  Both ways say no to the
    input the drivers were not written for, in the same words - a fraction of
    what ``aggregate()`` asks, which also knows an axis, an indexed
    ``group_idx`` and a single value repeated over every label.
    ``fill_value=None`` asks for the dtype-dependent function default, resolved
    per path.  The signature is the one of the operation: its own argument
    first, ``size`` and ``fill_value`` last - read from the table of the
    package by the name of the operation (``_kernel_builder``).
    """

    # a nan read as the fill of dates or durations is the default of the
    # kernel - the NaT, or the zero of the sum - as it is the default of the
    # function for aggregate() (#300), which reads it off
    # ``temporal.TEMPORAL_NAT_FILL``: the kernels of those functions are the
    # ones built with a nan default
    default_is_nat = fill_default != fill_default
    resolve = _python_prologue(rule, fill_default, default_is_nat, reject_fill, stub_name)
    prepare = _typing_prologue(rule, fill_default, default_is_nat, reject_fill, stub_name, tick)
    stub, typing = _kernel_builder(func_extras(stub_name))(
        stub_name, driver, call, resolve, prepare, tick, tick_python, default_is_nat
    )
    _TYPING_FUNCTIONS[stub_name] = typing

    stub.__name__ = stub.__qualname__ = stub_name
    stub.__module__ = __name__
    # the typing function carries the name of the operation in its qualname -
    # numba mangles the symbol from module and qualname, and two sharing them
    # would share the symbol
    typing.__name__ = f"_typing_{stub_name}"
    typing.__qualname__ = f"_typing_{stub_name}"
    typing.__module__ = __name__
    stub.__doc__ = (
        f"{doc or f'The {stub_name} of every group'} - the compiled kernel, "
        "callable from jitted code and from python with the same arguments."
    )

    # no jit_options cache here: the shim of the implementation is compiled by
    # numba's overload machinery OUTSIDE the revisioned ``njit_stable``
    # namespace, and its cache key does not reliably capture the identity of
    # the captured driver - stale shims of earlier refactors kept being served
    # (observed as a nanfirst running plain-first machine code).  The shim
    # compiles in microseconds; the driver stays cached through ``njit_stable``.
    # the overload hands the typing function numba's own types at compile time
    # and returns the implementation it compiles - same signature for both,
    # which is why the builders above write both of them down
    register_overload(stub)(typing)

    return stub
