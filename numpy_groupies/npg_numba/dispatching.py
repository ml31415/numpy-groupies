"""The python-level wrappers of the numba implementation, and their registry.

``build_aggregate_op`` wraps one operation: it runs the validation and the
output-dtype/fill-value resolution, then hands everything to the compiled
driver.  Plain 1d input runs entirely inside the driver, everything else
(2d/axis, order, out-of-range sizes, unravelling) takes the slow path; the
registry at the bottom builds a wrapper per registered operation, so that
``aggregate()`` resolves with a single lookup.
"""

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, TypeAlias, cast

import numba as nb
import numpy as np
import numpy.typing as npt
from numba.core.dispatcher import Dispatcher
from numba.core.errors import NumbaError, UnsupportedBytecodeError
from numba.core.registry import cpu_target
from numba.core.typing import Signature
from numba.np.numpy_support import as_dtype

from numpy_groupies.dtypes import (
    Narrowing,
    compose_result_with_placeholders,
    resolve_callable_dtype_and_fill,
    resolve_narrowing,
    resolve_output_dtype,
    scalar_dtype,
    widen_strings,
)
from numpy_groupies.fills import DEFAULT_FILL_VALUE
from numpy_groupies.functions import EXTREMES, ExtraValues, func_extras
from numpy_groupies.inputs import (
    check_call_result_fits_memory,
    finish_result,
    position_marker,
    resolve_positions_dtype,
    shape_result,
    validate_input,
)
from numpy_groupies.npg_numba.kernel.build import KernelHandle, KernelPair
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import narrow_results, resolve_fill_plan
from numpy_groupies.npg_numba.kernel.stub import KERNEL_ARGUMENT_DEFAULTS, round_float16, widen_float16
from numpy_groupies.npg_numba.mt import (
    GROUP_MT_MIN_VALUES,
    group_chunk_count,
    mt_thread_count,
    run_in_team,
    should_use_group_mt,
)
from numpy_groupies.npg_numba.ops import (
    argreductions,
    averaging,
    collect,
    cumulative,
    distinct,
    integration,
    moments,
    order,
    reductions,
    sorting,
)
from numpy_groupies.npg_numba.steps import group_count, group_place, group_ranges, group_starts
from numpy_groupies.npg_numpy import aggregate as aggregate_np
from numpy_groupies.npg_numpy.dispatching import aliasing
from numpy_groupies.registry import (
    Registry,
    Resolved,
    custom_callable,
    funcs_no_separate_nan,
    function_names,
    merge_tables,
    resolve_name,
)
from numpy_groupies.temporal import build_temporal_op
from numpy_groupies.typing import AFillScalar, AFillValue, AResult, AScalar, AValue, RavelOrder
from numpy_groupies.validation import (
    DefaultFillMarker,
    check_requested_dtype_of_result_kinds,
    check_scalar_input,
    check_topk_input,
    is_complex_dtype,
    is_scalar_input,
    is_string_dtype,
)

# input dtypes whose 'sum' output dtype depends on the input length (the
# overflow guesses in resolve_output_dtype; int64 and uint64 keep their dtype)
_N_DEPENDENT_ADTYPES = frozenset(np.dtype(t) for t in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32"))

# functions whose answer dtype climbs with the number of the values, like
# the sum
_N_DEPENDENT_FUNCS = frozenset(("sum", "nansum", "cumsum", "nancumsum"))

# numba has no float16: a result asked for in it whose derived dtype float16
# holds is computed in float32, which holds that dtype and every float16 fill
_FLOAT16 = np.dtype(np.float16)
_FLOAT16_NARROWING = Narrowing(np.dtype(np.float32), _FLOAT16, True)
# the narrowings of a call without a dtype asked for
_NO_NARROWINGS: tuple[Narrowing | None, Narrowing | None] = (None, None)

# the dtypes and fill values that can be a key of the plan cache (a list
# cannot: the cache raises a TypeError)
_KeyedDType: TypeAlias = str | type | np.dtype | None
_HashableFillValue: TypeAlias = AFillScalar | None | tuple[AScalar, ...] | DefaultFillMarker
# the type of the fill is part of the key: ``5 == 5 + 0j`` and ``1 == True``
# hash alike
_FillTypes: TypeAlias = type | tuple[type, ...]


# a cost per value above the median's (``NS_PER_VALUE_SELECT``), for a callable of unknown cost
_NS_PER_VALUE_CUSTOM = 18.0


def _resolve_dtype_fill_plan(
    func: str,
    a_dtype: np.dtype,
    dtype: npt.DTypeLike | None,
    fill_value: AFillValue,
    n: int,
) -> tuple[np.dtype, AFillValue]:
    """The dtype of the answer and the fill of a call: the dtype asked for,
    or the derived one widened for the fill (``resolve_fill_plan``)."""
    out_dtype = resolve_output_dtype(dtype, func, a_dtype, n)
    # (positional: the plan is memoized by its arguments; the last one says whether the dtype is requested)
    return resolve_fill_plan(func, out_dtype, fill_value, dtype is not None)


@functools.lru_cache(maxsize=256)
def _dtype_fill_plan_cached(
    func: str,
    a_dtype: np.dtype,
    dtype: _KeyedDType,
    fill_value: _HashableFillValue,
    fill_types: _FillTypes,
    n: int,
) -> tuple[np.dtype, AFillValue]:
    return _resolve_dtype_fill_plan(func, a_dtype, dtype, fill_value, n)


def _dtype_fill_plan(
    func: str,
    a_dtype: np.dtype,
    dtype: npt.DTypeLike | None,
    fill_value: AFillValue,
    n: int,
) -> tuple[np.dtype, AFillValue]:
    """``_resolve_dtype_fill_plan``, memoized.  ``n`` is the number of the
    rows by which the integer sums widen, else 0.  An unhashable argument raises a
    TypeError for the caller to resolve without the memo; a duration of the
    generic unit, whose hash raises a ValueError, is resolved without
    it here.
    """
    fill_types: _FillTypes = tuple(map(type, fill_value)) if isinstance(fill_value, tuple) else type(fill_value)
    try:
        return _dtype_fill_plan_cached(
            func, a_dtype, cast("_KeyedDType", dtype), cast("_HashableFillValue", fill_value), fill_types, n
        )
    except ValueError:
        # (a refusal of the resolution is raised anew by it)
        return _resolve_dtype_fill_plan(func, a_dtype, dtype, fill_value, n)


def _resolve_aux_dtype(
    handle: KernelHandle, a_dtype: np.dtype, out_dtype: np.dtype, narrowing: Narrowing | None
) -> np.dtype:
    """The aux dtype of the driver: the widened accumulation dtype of the
    dispersion and moment kernels, the derived dtype of a running kernel that
    narrows at the write, else the dtype of the answer."""
    if handle.aux_widen:
        return np.result_type(a_dtype, np.float64)
    if narrowing is not None and handle.narrows_at_write:
        return narrowing.computing
    return out_dtype


def _has_real_dtype(a: AValue) -> bool:
    """Whether the values are an array of flags, integers or floats."""
    kind = getattr(getattr(a, "dtype", None), "kind", None)
    return kind is not None and kind in "biuf"


def _should_fall_back(handle: KernelHandle, a: AValue) -> bool:
    """Whether the driver cannot take the values: ``handle.placeable`` says, by default complex values
    (``array`` sets ``placeable``; ``skew`` and ``kurt`` rely on the default for their refusal)."""
    if handle.placeable is not None:
        return not handle.placeable(getattr(a, "dtype", None))
    return getattr(getattr(a, "dtype", None), "kind", "") == "c"


def _widen_real_into_complex(a: npt.NDArray[np.number], dtype: npt.DTypeLike) -> npt.NDArray[np.number]:
    """The real values of an extreme asked for in a complex dtype as the complex values of them, in the complex
    dtype that holds them: an integer result is rounded into a narrower one through it, twice."""
    return a.astype(np.promote_types(a.dtype, dtype))


def _driver_fill(handle: KernelHandle, fill_value: AFillValue) -> AFillScalar:
    """The fill the driver takes; an assembling driver (the collecting
    function, which fills with a sequence) gets a placeholder."""
    return 0.0 if handle.assembles else cast("AFillScalar", fill_value)


def build_aggregate_op(func: str, handle: KernelHandle) -> Callable[..., AResult]:
    """The python wrapper of one operation: it resolves the dtype and the fill
    (memoized on the plain 1d fast path) and calls the driver; values the
    driver cannot take go to ``handle.fallback`` or raise ``handle.refusal``.
    """
    # the own arguments of the operation, taken off the keywords by name and
    # handed to the driver in the order of the table (checked, and the ``k``
    # of the topk resolved, at the entry: ``entry.resolve_call_arguments``)
    extras = func_extras(func)
    extra_names = tuple(name for name, _annotation, _default in extras)
    extra_defaults = tuple(KERNEL_ARGUMENT_DEFAULTS.get(name, default) for name, _annotation, default in extras)
    extra_arguments = tuple(zip(extra_names, extra_defaults, strict=True))
    driver_call = handle.call
    # the sort fills no hole: its default fill becomes the scalar the driver
    # takes
    scalar_default_fill = func == "sort"
    # the dtype of a sum climbs with the rows of the call: they are a part of
    # the key of the plan
    is_row_count_dependent = func in _N_DEPENDENT_FUNCS
    # an extreme, plain or running: its kernel compares the values with the
    # result of their group, which are of one dtype
    is_extreme = func in EXTREMES

    def resolve_narrowings(
        dtype: npt.DTypeLike, a_dtype: np.dtype, n_rows: int, fill_value: AFillValue
    ) -> tuple[Narrowing | None, Narrowing | None]:
        """The narrowing into a requested narrower dtype, and the one
        left to a pass after the kernel: a running kernel writes into the
        narrower dtype itself.  An extreme of floats asked for in a wider
        float dtype is computed in the dtype of the values as well: its
        kernel compares values and result of one width.  numba has no
        float16: a result asked for in it is computed in the derived dtype,
        or in float32 where float16 holds that one, and rounded once after
        the kernel, by a running kernel as well."""
        narrowing = resolve_narrowing(func, dtype, a_dtype, n_rows, fill_value, widens_extremes=True)
        if np.dtype(dtype) == _FLOAT16:
            narrowing = narrowing or _FLOAT16_NARROWING
            return narrowing, narrowing
        return narrowing, None if handle.narrows_at_write else narrowing

    def compose_narrowed_result_with_placeholders(
        narrowing: Narrowing,
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None,
        fill_value: AFillValue,
        order: RavelOrder,
        axis: int | None,
        skip_negative_idx: bool,
        extra: ExtraValues,
        kwargs: dict[str, Any],
    ) -> AResult:
        """The answer of a call in a narrower integer dtype whose derived dtype
        does not hold the fill: the call asked twice in the derived
        dtype (``dtypes.compose_result_with_placeholders``) - the loops of the kernels
        stay as they are."""
        arguments = {**dict(zip(extra_names, extra, strict=True)), **kwargs}

        def compute(computing_dtype: np.dtype, computing_fill: AFillValue) -> AResult:
            return aggregate(
                group_idx, a, size, computing_fill, order, computing_dtype, axis, skip_negative_idx, **arguments
            )

        return compose_result_with_placeholders(compute, narrowing, func, fill_value)

    def hand_over(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None,
        fill_value: AFillValue,
        order: RavelOrder,
        dtype: npt.DTypeLike | None,
        axis: int | None,
        skip_negative_idx: bool,
        extra: ExtraValues,
        kwargs: dict[str, Any],
    ) -> AResult:
        """The result of values the driver cannot take (``_should_fall_back``): of ``handle.fallback``, which
        takes the own arguments by name, or the refusal of the operation (``handle.refusal``)."""
        if handle.fallback is None:
            raise TypeError(handle.refusal)
        own = dict(zip(extra_names, extra, strict=True))
        return handle.fallback(
            group_idx,
            a,
            func,
            size,
            fill_value,
            order,
            dtype,
            axis,
            skip_negative_idx=skip_negative_idx,
            **own,
            **kwargs,
        )

    def finish_driver_result(ret: AResult, rounds_to_float16: bool, narrowing_after: Narrowing | None) -> AResult:
        """The result of the driver in the dtype of the call: rounded back to float16 where its values were
        widened from it (``widen_float16``), then cast into the dtype asked for where it was computed in another
        one (``resolve_narrowings``)."""
        if rounds_to_float16:
            ret = round_float16(ret)
        return ret if narrowing_after is None else narrow_results(ret, narrowing_after.requested)

    def aggregate_validated(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None,
        fill_value: AFillValue,
        order: RavelOrder,
        dtype: npt.DTypeLike | None,
        axis: int | None,
        skip_negative_idx: bool,
        extra: ExtraValues,
        kwargs: dict[str, Any],
        rounds_to_float16: bool,
    ) -> AResult:
        """The result of any call: validated (``inputs.validate_input``) into flat labels and values, the
        driver called on them, and the result shaped (``inputs.finish_result``) and brought into the dtype of the
        call (``finish_driver_result``)."""
        validated = validate_input(
            group_idx,
            a,
            size=size,
            order=order,
            axis=axis,
            check_bounds=False,
            func_name=resolve_name(func, aliasing),
            skip_negative_idx=skip_negative_idx,
        )
        call_idx, call_a = group_idx, a
        group_idx, a, flat_size, ndim_idx = validated[:4]
        # a narrower dtype, and a wider one of an extreme of floats: computed in the derived one
        narrowing, narrowing_after = (
            _NO_NARROWINGS if dtype is None else resolve_narrowings(dtype, scalar_dtype(a), len(group_idx), fill_value)
        )
        if narrowing_after is not None:
            if not narrowing_after.holds_fill:
                return compose_narrowed_result_with_placeholders(
                    narrowing_after, call_idx, call_a, size, fill_value, order, axis, skip_negative_idx, extra, kwargs
                )
            dtype = narrowing_after.computing
        if func == "topk":
            # a group index of more dimensions is refused, as in the numpy
            # implementation
            check_topk_input(ndim_idx)

        scalar = is_scalar_input(a)
        a_key = scalar_dtype(a) if scalar else cast("npt.NDArray[np.generic]", a).dtype
        n_key = len(group_idx) if (is_row_count_dependent and a_key in _N_DEPENDENT_ADTYPES) else 0
        # the positions of an unsigned dtype are found in intp, and take the
        # dtype and the fill of the caller once shaped
        dtype, fill_value, unsigned_positions = resolve_positions_dtype(func, dtype, fill_value)
        if scalar:
            check_scalar_input(func)
        try:
            dtype, fill_value = _dtype_fill_plan(func, a_key, dtype, fill_value, n_key)
        except TypeError:
            # unhashable dtype/fill_value - resolve without the cache
            dtype, fill_value = _resolve_dtype_fill_plan(func, a_key, dtype, fill_value, n_key)
        # (a row of k values a group of a topk)
        check_call_result_fits_memory(
            validated, size, axis, func, np.dtype(dtype).itemsize * (int(extra[0]) if func == "topk" else 1)
        )
        if scalar:
            # a scalar reaches the driver as a full column of it (only sum, prod and len take one)
            a = np.full(len(group_idx), a)
        group_idx = np.ascontiguousarray(group_idx)
        a = np.ascontiguousarray(a)
        ret = driver_call(
            group_idx,
            a,
            flat_size,
            dtype,
            _resolve_aux_dtype(handle, a_key, dtype, narrowing),
            _driver_fill(handle, position_marker(validated, fill_value)),
            extra,
            skip_negative_idx,
        )
        if handle.post is not None:
            ret = handle.post(ret, group_idx, fill_value)
        else:
            ret = cast(AResult, ret)
        ret = finish_result(
            ret,
            validated,
            fill_value,
            order,
            axis,
            func,
            unsigned_positions=unsigned_positions,
            topk_count=int(extra[0]) if func == "topk" else None,
        )
        if rounds_to_float16 or narrowing_after is not None:
            # (no dtype was asked for where the result is rounded back to float16: no unsigned positions)
            ret = finish_driver_result(ret, rounds_to_float16, narrowing_after)
        return ret

    def aggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None = None,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        order: RavelOrder = "C",
        dtype: npt.DTypeLike | None = None,
        axis: int | None = None,
        skip_negative_idx: bool = False,
        **kwargs: Any,
    ) -> AResult:
        """The result of a call: the values made ready for the driver, then flat labels and values of one length
        in one compiled call, any other call validated first (``aggregate_validated``)."""
        # (a call that names no own argument pays nothing for the defaults)
        extra = extra_defaults
        if kwargs and extra_names:
            extra = tuple([kwargs.pop(name, default) for name, default in extra_arguments])
        if scalar_default_fill and fill_value is DEFAULT_FILL_VALUE:
            # of the dtype the driver is compiled for: a number, or a string
            fill_value = "" if is_string_dtype(getattr(a, "dtype", None)) else 0
        a = widen_strings(a, func, fill_value, dtype)
        rounds_to_float16 = False
        if not handle.assembles:
            # (the collecting function hands its values out as they are)
            a, rounds_to_float16 = widen_float16(a, fill_value, dtype)
        if is_extreme and dtype is not None and is_complex_dtype(dtype) and _has_real_dtype(a):
            a = _widen_real_into_complex(cast("npt.NDArray[np.number]", a), dtype)
        if (handle.fallback is not None or handle.refusal is not None) and _should_fall_back(handle, a):
            return hand_over(group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx, extra, kwargs)
        # the fast path, the point of this wrapper, written out here: plain 1d input, everything checked in one
        # compiled call with the plan of the dtype and the fill memoized (as a function of its own, with the driver
        # call of ``aggregate_validated`` shared, it cost 3-5 % of a call of 10 values; the tail is called only
        # where it has something to do, for the same reason)
        if (
            # (a cumulative counts its groups itself: only without a size)
            (size is None or (type(size) is int and not handle.nton))
            and axis is None
            and type(group_idx) is np.ndarray
            and group_idx.ndim == 1
            and group_idx.dtype.kind in "iu"
            and group_idx.size > 0
            and type(a) is np.ndarray
            and a.ndim == 1
            and a.shape[0] == group_idx.size
        ):
            a_key = a.dtype
            # a narrower dtype, and a wider one of an extreme of floats: computed in the derived one
            narrowing, narrowing_after = (
                _NO_NARROWINGS if dtype is None else resolve_narrowings(dtype, a_key, len(group_idx), fill_value)
            )
            if narrowing_after is not None and not narrowing_after.holds_fill:
                return compose_narrowed_result_with_placeholders(
                    narrowing_after, group_idx, a, size, fill_value, order, axis, skip_negative_idx, extra, kwargs
                )
            # the rows of the call, skipped ones included: the dtype of a sum
            # is derived from the arguments, and no label is read for it
            n_key = len(group_idx) if (is_row_count_dependent and a_key in _N_DEPENDENT_ADTYPES) else 0
            try:
                plan_dtype, plan_fill = _dtype_fill_plan(
                    func, a_key, dtype if narrowing_after is None else narrowing_after.computing, fill_value, n_key
                )
            except TypeError:
                # unhashable dtype/fill_value - resolved on the validated path
                plan_dtype = None
            if plan_dtype is not None:
                ret = driver_call(
                    group_idx,
                    a,
                    -1 if size is None else size,
                    plan_dtype,
                    _resolve_aux_dtype(handle, a_key, plan_dtype, narrowing),
                    _driver_fill(handle, plan_fill),
                    extra,
                    skip_negative_idx,
                )
                if handle.post is not None:
                    ret = handle.post(ret, group_idx, plan_fill)
                else:
                    ret = cast(AResult, ret)
                if rounds_to_float16 or narrowing_after is not None:
                    ret = finish_driver_result(ret, rounds_to_float16, narrowing_after)
                return ret
        return aggregate_validated(
            group_idx, a, size, fill_value, order, dtype, axis, skip_negative_idx, extra, kwargs, rounds_to_float16
        )

    return aggregate


class _CompiledGroupLoop(NamedTuple):
    """The loops over the groups around a compiled callable of the caller, and that compiled callable."""

    loop: Callable[..., None]
    mt_loop: Callable[..., None]
    nb_func: Dispatcher


@functools.lru_cache(maxsize=256)
def _resolve_group_call_signature(nb_func: Dispatcher, values_dtype: np.dtype) -> Signature | None:
    """The signature numba resolves for a call of the compiled callable from the loop over the groups, with
    a group of ``values_dtype``, compiled where the callable may compile; ``None`` where no compiled call takes
    such a group (an explicit signature that does not fit, a function of object mode, a function numba fails
    to compile for it).  Memoized, a failure included: asking numba costs more than a small call, and a
    compile that failed fails again."""
    try:
        args = (nb.types.Array(nb.from_dtype(values_dtype), 1, "C"),)
        return cast("Signature | None", cpu_target.typing_context.resolve_function_type(nb.typeof(nb_func), args, {}))
    except (NumbaError, UnsupportedBytecodeError):
        # the errors of the compiler alone: any other one is no failed compile of the callable (numba's
        # typing context is no public interface, and a change of it has to show)
        return None


def _infer_result_dtype(signature: Signature) -> np.dtype | None:
    """The dtype numba infers for the result of the callable; ``None`` for a result that is no scalar number or
    flag (a date, a duration, a string, a tuple, an array, ``None``).

    The type is inferred from the dtype of the values, the callable is not run: where no group has a value,
    ``lambda x: x[0]`` of integers gives an integer result (filled with ``0`` or the fill), where numpy finds
    the callable refusing no values and gives ``float64``.  A case of this implementation alone.
    """
    return_type = nb.types.unliteral(signature.return_type)
    if isinstance(return_type, (nb.types.Boolean, nb.types.Number)):
        return cast("np.dtype", as_dtype(return_type))
    return None


def _is_stored_by_group_loop(result_dtype: np.dtype | None, dtype: npt.DTypeLike | None) -> bool:
    """Whether the loop over the groups stores a result of ``result_dtype`` in its array of the dtype asked for
    (``None``: of the result's own): a number or a flag in an array of numbers or flags numba computes in, which
    has no ``float16`` (a dtype that does not hold the kind of the result is refused before:
    ``validation.check_requested_dtype_of_result_kinds``).  No date, duration, string or object, and no
    integer in an integer dtype with values the dtype of the results does not hold (``int64`` results in ``uint64``):
    the loop would wrap them, and computed in the dtype of the results it would not hold the fill
    (``_resolve_computing_dtype``)."""
    if result_dtype is None:
        return False
    stored = result_dtype if dtype is None else np.dtype(dtype)
    is_unheld_integer = _is_narrowed_integer(result_dtype, stored) and not np.can_cast(stored, result_dtype)
    return stored.kind in "biufc" and stored != np.float16 and not is_unheld_integer


def _is_narrowed_integer(result_dtype: np.dtype, dtype: np.dtype) -> bool:
    """Whether integer results are asked for in an integer dtype that does not hold every value of theirs."""
    return result_dtype.kind in "iu" and dtype.kind in "iu" and not np.can_cast(result_dtype, dtype)


def _resolve_computing_dtype(result_dtype: np.dtype, dtype: np.dtype) -> np.dtype:
    """The dtype the loop over the groups stores the results in: the one asked for, except integer results in a
    narrower integer dtype, stored in their own dtype and narrowed after the loop with their range checked
    (``kernel.checks.narrow_results``), never wrapped - as numpy refuses a result beyond the range.
    Example: ``len(x)`` (``int64``) in ``int32`` is computed in ``int64``, in ``float32`` in ``float32``."""
    return result_dtype if _is_narrowed_integer(result_dtype, dtype) else dtype


def _compiled_group_loop(func: Callable[..., AScalar]) -> _CompiledGroupLoop:
    """The sequential and the parallel loop over the groups around a compiled
    callable of the caller; the parallel one cuts the groups into ranges, the
    counting sort before stays sequential.  A function the caller compiled is
    called as it is, with the options it was compiled with."""
    nb_func = func if isinstance(func, Dispatcher) else nb.njit(func)

    # the helpers compiled for this loop alone, apart from the dispatchers of
    # the operations
    count = nb.njit(group_count)
    starts_of = nb.njit(group_starts)
    place = nb.njit(group_place)
    ranges = nb.njit(group_ranges)

    @nb.njit
    def place_values(
        group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, skip_negative_idx: bool
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
        """The counts, the block starts and the values placed in a block per
        group in input order, by a counting sort."""
        counts = count(group_idx, n_groups, skip_negative_idx)
        starts = starts_of(counts)
        a_sorted = np.empty(a.size, a.dtype)
        place(group_idx, a, starts.copy(), a_sorted)
        return counts, starts, a_sorted

    @nb.njit
    def apply_range(
        first: int,
        last: int,
        counts: npt.NDArray[np.int64],
        starts: npt.NDArray[np.int64],
        a_sorted: npt.NDArray[np.number],
        ret: npt.NDArray[np.number],
    ) -> None:
        """Write the result of the callable for every group of a range into ``ret``."""
        for g in range(first, last):
            n = counts[g]
            if n > 0:
                ret[g] = nb_func(a_sorted[starts[g] : starts[g] + n])

    @nb.njit
    def loop(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        ret: npt.NDArray[np.number],
        skip_negative_idx: bool,
    ) -> None:
        n_groups = len(ret)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        apply_range(0, n_groups, counts, starts, a_sorted, ret)

    @nb.njit(parallel=True)
    def mt_loop(
        group_idx: npt.NDArray[np.integer],
        a: npt.NDArray[np.number],
        ret: npt.NDArray[np.number],
        n_threads: int,
        skip_negative_idx: bool,
    ) -> None:
        n_groups = len(ret)
        counts, starts, a_sorted = place_values(group_idx, a, n_groups, skip_negative_idx)
        if not should_use_group_mt(n_groups, n_threads, group_idx.shape[0], _NS_PER_VALUE_CUSTOM):
            # the sequential loop, bit for bit
            apply_range(0, n_groups, counts, starts, a_sorted, ret)
            return
        # ranges of about equal value count, every group in one: the result
        # of the sequential loop, bit for bit
        n_ranges = group_chunk_count(n_threads, n_groups)
        edges, _largest = ranges(counts, n_ranges)
        for r in nb.prange(n_ranges):
            apply_range(edges[r], edges[r + 1], counts, starts, a_sorted, ret)

    return _CompiledGroupLoop(loop, mt_loop, nb_func)


def build_generic_aggregate(func: Callable[..., AScalar]) -> Callable[..., AResult]:
    """The aggregation of a callable of the caller over the values of every
    group; a call whose values the loop cannot call the callable for, or
    whose result it cannot store, is handed to the numpy implementation.
    Not cached on disk: the captured callable has no stable key.
    """
    jitfunc, mt_jitfunc, nb_func = _compiled_group_loop(func)
    numpy_op = _compose_numpy_operation(func)
    is_compiled = isinstance(func, Dispatcher)

    def aggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None = None,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        order: RavelOrder = "C",
        dtype: npt.DTypeLike | None = None,
        axis: int | None = None,
        skip_negative_idx: bool = False,
    ) -> AResult:
        validated = validate_input(
            group_idx,
            a,
            size=size,
            order=order,
            axis=axis,
            check_bounds=False,
            func_name=None,
            skip_negative_idx=skip_negative_idx,
        )
        call_idx, call_a = group_idx, a
        group_idx, a, flat_size = validated[:3]
        if is_scalar_input(a):
            check_scalar_input(func)

        call_dtype = scalar_dtype(a)
        # numba has no float16: a float32 answer is rounded back to the dtype
        # of the input, an answer of another dtype is the callable's own
        a, rounds_to_float16 = widen_float16(a, fill_value, dtype)
        values_dtype = scalar_dtype(a)
        # dates and strings the loop takes from no function the caller compiled
        signature = (
            None
            if is_compiled and values_dtype.kind not in "biufc"
            else _resolve_group_call_signature(nb_func, values_dtype)
        )
        result_dtype = None if signature is None else _infer_result_dtype(signature)
        if dtype is not None and result_dtype is not None:
            # the kind of the results is known before the loop: a dtype asked for that does not hold it is refused
            # here, in the words numpy refuses it in once the callable has run
            check_requested_dtype_of_result_kinds(func, dtype, {result_dtype.kind}, call_dtype)
        if not _is_stored_by_group_loop(result_dtype, dtype):
            # the loop cannot call the callable for these values (a function numba fails to compile for them,
            # an explicit signature that does not fit them, a function of object mode), or cannot store its
            # result in the dtype asked for: the call goes to numpy as the caller made it
            return numpy_op(call_idx, call_a, size, fill_value, order, dtype, axis, skip_negative_idx)
        # the dtype of the results is the return type numba infers for the values, known before the loop runs:
        # the fill is judged by it before the callable is called, where the other implementations judge it after
        dtype, fill_value = resolve_callable_dtype_and_fill(
            func, dtype, result_dtype if dtype is None else None, values_dtype, fill_value
        )
        computing = _resolve_computing_dtype(cast("np.dtype", result_dtype), dtype)
        check_call_result_fits_memory(validated, size, axis, None, computing.itemsize)
        ret = np.full(flat_size, fill_value, dtype=computing)
        group_idx = np.ascontiguousarray(group_idx)

        # the thread count is read only where the parallel path may pay
        if len(group_idx) >= GROUP_MT_MIN_VALUES:
            n_threads = mt_thread_count()
        else:
            n_threads = 1
        if n_threads > 1:
            run_in_team(n_threads, mt_jitfunc, group_idx, a, ret, n_threads, skip_negative_idx)
        else:
            jitfunc(group_idx, a, ret, skip_negative_idx)
        if computing != dtype:
            ret = narrow_results(ret, dtype)

        ret = shape_result(ret, validated, fill_value, order, axis, func)
        if rounds_to_float16 and getattr(ret, "dtype", None) == np.float32:
            return round_float16(ret)
        return ret

    return aggregate


@functools.lru_cache(maxsize=128)
def _get_cached_generic(func: Callable[..., AScalar]) -> Callable[..., AResult]:
    """The aggregation of a callable, memoized (bounded)."""
    return build_generic_aggregate(func)


def _compose_numpy_operation(func: Callable[..., AScalar]) -> Callable[..., AResult]:
    """The operation of a callable numba cannot compile: the call with every argument handed to the numpy
    implementation, which answers or refuses it."""

    def op(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | Sequence[int] | None = None,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        order: RavelOrder = "C",
        dtype: npt.DTypeLike | None = None,
        axis: int | None = None,
        skip_negative_idx: bool = False,
    ) -> AResult:
        return aggregate_np(
            group_idx, a, func, size, fill_value, order, dtype, axis, skip_negative_idx=skip_negative_idx
        )

    return op


def _is_callable_in_group_loop(func: Callable[..., AScalar]) -> bool:
    """Whether the compiled loop over the groups can call ``func``: a function of python, which numba
    compiles, or one numba compiled already, but no parallel one - a parallel launch inside the parallel loop
    aborts the process under the workqueue threading layer.  A callable object, a function of numpy or of C
    cannot be called there."""
    if isinstance(func, Dispatcher):
        return not func.targetoptions.get("parallel")
    return inspect.isfunction(func)


def _custom_operation(func: Callable[..., AScalar]) -> Resolved:
    """The operation of a callable of the caller, compiled into a loop over
    the groups and memoized; a callable the loop cannot call is handed to the
    numpy implementation, and so is a call whose values the loop cannot call
    the callable for or whose result it cannot store
    (``build_generic_aggregate``)."""
    callable_ = custom_callable(func)
    if not _is_callable_in_group_loop(callable_):
        return Resolved(callable_, _compose_numpy_operation(callable_))
    return Resolved(callable_, _get_cached_generic(callable_))


# --------------------------------------------------------------- registry
#
# the families of the functions, in the order of registration; every module
# names its kernels in ``KERNELS``
_FAMILIES = (reductions, argreductions, averaging, moments, order, integration, cumulative, sorting, distinct, collect)


_TABLE: dict[str, KernelPair] = merge_tables(_FAMILIES, "KERNELS")


def state_bytes_per_group(func: str, dtype: np.dtype = np.dtype("float64")) -> int:
    """The bytes the state of the operation holds per group (for the
    benchmark of the thread counts)."""
    pair = _TABLE[func]
    handle = pair.plain
    return handle.state_bytes_per_group_of(StateLayout(dtype, dtype, dtype))


def build_ops() -> dict[str, Callable[..., AResult]]:
    """The wrapper of every operation variant, by name."""
    funcs: dict[str, Callable[..., AResult]] = {}
    for funcname, pair in _TABLE.items():
        funcs[funcname] = build_aggregate_op(funcname, pair.plain)
        if funcname not in funcs_no_separate_nan:
            funcs["nan" + funcname] = build_aggregate_op("nan" + funcname, pair.nan)
    return funcs


_op_dict = build_ops()


def build_tick_ops() -> dict[str, Callable[..., AResult]]:
    """The operations on the int64 ticks of temporal values, for the functions
    whose numeric kernel is not exact on them (``handle.tick``), built by the
    same factory; the percentile shares the operation of the quantile.
    """
    built: dict[str, Callable[..., AResult]] = {}
    ops: dict[str, Callable[..., AResult]] = {}
    for funcname, pair in _TABLE.items():
        for name, handle in ((funcname, pair.plain), ("nan" + funcname, pair.nan_variant)):
            if handle is None or handle.tick is None:
                continue
            tick = handle.tick
            if tick.name not in built:
                built[tick.name] = build_aggregate_op(tick.name.removeprefix("nan"), tick)
            ops[name] = built[tick.name]
    return ops


_tick_ops = build_tick_ops()


def _call_operation(
    op: Callable[..., AResult],
    group_idx: npt.NDArray[np.integer],
    values: AValue,
    size: int,
    fill_value: AFillValue,
    dtype: npt.DTypeLike | None,
    order: RavelOrder,
    **kwargs: Any,
) -> AResult:
    """Call an operation of this implementation with flat values along no axis (the
    place of ``order`` in the signature is the implementation's)."""
    return op(group_idx, values, size, fill_value, order, dtype, None, **kwargs)


def build_temporal_ops(
    op_dict: Mapping[str, Callable[..., AResult]],
    tick_ops: Mapping[str, Callable[..., AResult]],
) -> dict[str, Callable[..., tuple[AResult, AFillValue]]]:
    """The temporal operation of every function: the policy of the package
    composed with the operations of this implementation, whose kernels take
    temporal values as they are."""
    ops: dict[str, Callable[..., tuple[AResult, AFillValue]]] = {}
    for name in function_names():
        ops[name] = build_temporal_op(
            name,
            op_dict.get(name),
            tick_op=tick_ops.get(name),
            # the compiled kernels take the temporal values as they are
            native=True,
            call=_call_operation,
            resolve=op_dict.get,
            # the tick kernels carry the NaT policy themselves
            tick_handles_nat=tick_ops.get(name) is not None,
        )
    return ops


_temporal_ops = build_temporal_ops(_op_dict, _tick_ops)

# alias (name or callable) -> (canonical name, wrapper), one lookup per call;
# a name without a wrapper holds None
dispatch = Registry(_op_dict, aliasing, _custom_operation, _temporal_ops)
