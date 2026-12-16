"""The python-level wrappers of the numba implementation, and their registry.

``build_aggregate_op`` wraps one operation: it runs the validation and the
output-dtype/fill-value resolution, then hands everything to the compiled
driver.  Plain 1d input runs entirely inside the driver, everything else
(2d/axis, order, out-of-range sizes, unravelling) takes the slow path; the
registry at the bottom builds a wrapper per registered operation, so that
``aggregate()`` resolves with a single lookup.
"""

import functools
from collections.abc import Callable, Mapping
from typing import Any, TypeAlias, cast

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.driver import aliasing
from numpy_groupies.dtypes import (
    Narrowing,
    answer_with_placeholders,
    resolve_narrowing,
    resolve_output_dtype,
    scalar_dtype,
    widen_strings,
)
from numpy_groupies.fills import (
    DEFAULT_FILL_VALUE,
    check_fill_kind,
    resolve_fill_value,
    resolve_result_fill_value,
)
from numpy_groupies.functions import ExtraValues, func_extras
from numpy_groupies.inputs import (
    cast_unsigned_positions,
    position_marker,
    resolve_positions_dtype,
    shape_answer,
    validate_input,
)
from numpy_groupies.npg_numba.kernel.build import KernelHandle, KernelPair
from numpy_groupies.npg_numba.kernel.call import StateLayout
from numpy_groupies.npg_numba.kernel.checks import narrow_answers, resolve_fill_plan
from numpy_groupies.npg_numba.kernel.stub import KERNEL_ARGUMENT_DEFAULTS, is_float16_fill, round_float16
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
    order,
    reductions,
    sorting,
)
from numpy_groupies.npg_numba.steps import group_count, group_place, group_ranges, group_starts
from numpy_groupies.registry import (
    Registry,
    Resolved,
    can_name_a_function,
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
    check_quantile_arguments,
    check_scalar_input,
    check_topk_input,
    check_topk_shape,
    is_scalar_input,
    is_string_dtype,
    resolve_topk_count,
)

# input dtypes whose 'sum' output dtype depends on the input length (the
# overflow guesses in resolve_output_dtype)
_N_DEPENDENT_ADTYPES = frozenset(
    np.dtype(t) for t in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "uint64")
)

# functions whose answer dtype climbs with the number of the values, like
# the sum
_N_DEPENDENT_FUNCS = frozenset(("sum", "nansum", "cumsum", "nancumsum"))

# the dtypes and fill values that can be a key of the dtype plan cache:
# the hashable ones (a list is not, the cache raises a TypeError for it)
_KeyedDType: TypeAlias = str | type | np.dtype | None
_HashableFillValue: TypeAlias = AFillScalar | None | tuple[AScalar, ...] | DefaultFillMarker
# the types of a fill value, beside it in the key: ``5 == 5 + 0j`` and
# ``1 == True`` hash alike, and the cache would hand the fill of the one, with
# its checks passed, to a call of the other - a sum of floats takes the int
# and refuses the complex number (a position and a count refuse it before)
_FillTypes: TypeAlias = type | tuple[type, ...]


# the cost per value of a callable of the caller's own is unknown - the
# median's number stands in: a cheaper callable is dominated by the counting
# sort anyway, a costlier one only makes the parallel path pay off sooner
_NS_PER_VALUE_CUSTOM = 18.0


def _resolve_dtype_fill_plan(
    func: str,
    a_dtype: np.dtype,
    dtype: npt.DTypeLike | None,
    fill_value: AFillValue,
    n: int,
    scalar: bool,
) -> tuple[np.dtype, AFillValue]:
    """The output dtype and the fill value of a call: the dtype the caller
    asked for, or the one derived from the values and widened for the fill as
    the numpy backend widens it (``dtypes.widen_for_fill``)."""
    if scalar:
        check_scalar_input(func)
    out_dtype = resolve_output_dtype(dtype, func, a_dtype, n)
    return resolve_fill_plan(func, out_dtype, fill_value, requested=dtype is not None)


@functools.lru_cache(maxsize=256)
def _dtype_fill_plan_cached(
    func: str,
    a_dtype: np.dtype,
    dtype: _KeyedDType,
    fill_value: _HashableFillValue,
    fill_types: _FillTypes,
    n: int,
    scalar: bool,
) -> tuple[np.dtype, AFillValue]:
    return _resolve_dtype_fill_plan(func, a_dtype, dtype, fill_value, n, scalar)


def _dtype_fill_plan(
    func: str,
    a_dtype: np.dtype,
    dtype: npt.DTypeLike | None,
    fill_value: AFillValue,
    n: int,
    scalar: bool,
) -> tuple[np.dtype, AFillValue]:
    """Memoized output-dtype and fill-value resolution.

    ``n`` carries ``len(group_idx)`` only for the length-dependent ``sum``
    dtype guesses; unhashable arguments fail the cache lookup with a
    TypeError, which the caller answers with the uncached resolution.  A
    duration of numpy's generic unit fails it with a ValueError of its hash
    (#333), and is resolved without the memo here.
    """
    fill_types: _FillTypes = tuple(map(type, fill_value)) if isinstance(fill_value, tuple) else type(fill_value)
    try:
        return _dtype_fill_plan_cached(
            func, a_dtype, cast("_KeyedDType", dtype), cast("_HashableFillValue", fill_value), fill_types, n, scalar
        )
    except ValueError:
        # (a refusal of the resolution is raised anew by it)
        return _resolve_dtype_fill_plan(func, a_dtype, dtype, fill_value, n, scalar)


def _aux_dtype(handle: KernelHandle, a_dtype: np.dtype, out_dtype: np.dtype, narrowing: Narrowing | None) -> np.dtype:
    """The auxiliary (widened accumulation) dtype of the dispersion kernels,
    and the derived dtype a running kernel computes in where it writes into a
    narrower integer dtype (``KernelHandle.narrows_at_write``)."""
    if handle.aux_widen:
        return np.result_type(a_dtype, np.float64)
    if narrowing is not None and handle.narrows_at_write:
        return narrowing.computing
    return out_dtype


def _needs_fallback(handle: KernelHandle, a: AValue) -> bool:
    """Whether the input is one the compiled driver cannot handle - the
    complex input by default, which the median cannot partition; an operation
    that knows more says so with the ``placeable`` of its handle."""
    if handle.placeable is not None:
        return not handle.placeable(getattr(a, "dtype", None))
    return getattr(getattr(a, "dtype", None), "kind", "") == "c"


def _driver_fill(handle: KernelHandle, fill_value: AFillValue) -> AFillScalar:
    """The fill value the driver takes - an assembling driver gets a
    placeholder instead, the fill value is the business of its post hook."""
    # only the collecting function fills with a sequence, and it assembles
    return 0.0 if handle.assembles else cast("AFillScalar", fill_value)


def _compose_quantile_arguments_resolver(func: str) -> Callable[[tuple[Any, ...]], ExtraValues]:
    """The resolver of the arguments of a quantile: it checks the quantile and
    its method - the quantile a fraction, the percentile a percentage, whose
    kernel scales the argument down itself - and hands them back."""

    def resolve_quantile_arguments(extra: tuple[Any, ...]) -> ExtraValues:
        q, method = extra
        check_quantile_arguments(func, q, method)
        return extra

    return resolve_quantile_arguments


def _resolve_topk_arguments(extra: tuple[Any, ...]) -> ExtraValues:
    """The arguments of the topk, the number of its values resolved to a whole
    count: a fraction or a negative k would fail to type inside the compiled
    driver, saying nothing a caller can act on."""
    k, largest = extra
    return resolve_topk_count(k), largest


def _answer_with_placeholders(
    aggregate: Callable[..., AResult],
    func: str,
    narrowing: Narrowing,
    group_idx: npt.NDArray[np.integer],
    a: AValue,
    size: int | tuple[int, ...] | npt.NDArray[np.integer] | None,
    fill_value: AFillValue,
    order: RavelOrder,
    axis: int | None,
    skip_negative_idx: bool,
    arguments: dict[str, Any],
) -> AResult:
    """The answer of a call in a narrower integer dtype whose derived dtype
    does not hold the fill (#318): the operation ``aggregate`` asked twice in
    the derived dtype (``dtypes.answer_with_placeholders``) - the loops of the
    kernels stay as they are."""

    def compute(computing_dtype: np.dtype, computing_fill: AFillValue) -> AResult:
        return aggregate(
            group_idx, a, size, computing_fill, order, computing_dtype, axis, skip_negative_idx, **arguments
        )

    return answer_with_placeholders(compute, narrowing, func, fill_value)


# the resolvers of the arguments an operation has of its own, by the name of
# the function - asked once per call, before the driver is reached
# what a caller hands over is whatever the caller wrote: the resolver takes it
# as it is, checks it, and answers the values the driver is called with
_EXTRA_ARGUMENT_RESOLVERS: dict[str, Callable[[tuple[Any, ...]], ExtraValues]] = {
    "quantile": _compose_quantile_arguments_resolver("quantile"),
    "percentile": _compose_quantile_arguments_resolver("percentile"),
    "topk": _resolve_topk_arguments,
}


def build_aggregate_op(func: str, handle: KernelHandle) -> Callable[..., AResult]:
    """Create the python-level wrapper around one compiled kernel.

    The wrapper holds no kernel machinery of its own: it resolves dtype and
    fill value (memoized on the plain 1d fast path) and delegates to the
    jitted driver; inputs the driver cannot handle go to the operation's
    python-level ``fallback``, or raise its ``refusal``.
    """
    # the arguments the operation has of its own, as the table of the package
    # names them: taken off the keywords of the call by their names, and
    # handed to the driver in the order of the table
    extras = func_extras(func)
    extra_names = tuple(name for name, _annotation, _default in extras)
    extra_defaults = tuple(KERNEL_ARGUMENT_DEFAULTS.get(name, default) for name, _annotation, default in extras)
    extra_arguments = tuple(zip(extra_names, extra_defaults, strict=True))
    resolve_extra_arguments = _EXTRA_ARGUMENT_RESOLVERS.get(func.removeprefix("nan").removeprefix("tick_"))
    driver_call = handle.call
    # the sort emits one value per input item and never fills a hole: the
    # empty list the shared fill value resolution hands out for it becomes
    # the scalar the compiled driver expects
    scalar_default_fill = func == "sort"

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
        # a negative index is skipped in the loops of the kernels themselves -
        # they leave its row out in any case, and refuse it after unless asked
        # to skip it
        # the defaults are a tuple that is there already: a call that names
        # none of the arguments pays nothing for them
        extra = extra_defaults
        if kwargs and extra_names:
            extra = tuple([kwargs.pop(name, default) for name, default in extra_arguments])
            if resolve_extra_arguments is not None:
                extra = resolve_extra_arguments(extra)
        if scalar_default_fill and fill_value is DEFAULT_FILL_VALUE:
            # of the dtype the driver is compiled for: a number, or a string
            fill_value = "" if is_string_dtype(getattr(a, "dtype", None)) else 0
        a = widen_strings(a, func, fill_value, dtype)
        # numba has no float16: the values survive the widening cast to
        # float32 exactly, an inexact result is rounded back once, after the
        # kernel - the collecting function hands its values out themselves
        # instead, and a float16 input is always an array (the getattr gate
        # does not narrow the union)
        is16 = not handle.assembles and getattr(a, "dtype", None) == np.float16
        if is16:
            a = cast("npt.NDArray[np.number]", a).astype(np.float32)
        # the dtype the caller asked for - the slow path resolves it in place
        user_dtype = dtype
        # dtypes the compiled driver cannot handle, handed to the numpy twin
        if (handle.fallback is not None or handle.refusal is not None) and _needs_fallback(handle, a):
            if handle.fallback is not None:
                # the fallback (the numpy implementation) takes the arguments
                # of the operation under their own names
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
            # the refusal is thrown while the call is still being prepared
            raise TypeError(handle.refusal)
        # fast path: plain 1d-in/1d-out - bounds check, size detection,
        # allocation and kernel in one compiled call, everything else falls
        # through to the full validation machinery
        if (
            # the cumulatives derive the group count from the indices
            # themselves, so size=None takes the fast path too - a second max
            # scan plus the validation machinery would cost ~0.09ms per 500k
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
            # a narrower integer dtype is cast into, with the range checked:
            # the call computes in the derived dtype (#318)
            narrowing = narrowing_after = None
            if dtype is not None:
                narrowing = resolve_narrowing(func, dtype, a_key, len(group_idx), fill_value)
                # a running kernel writes into the narrower dtype itself, every
                # other answer is narrowed in one pass after the kernel (#318)
                narrowing_after = None if handle.narrows_at_write else narrowing
            if narrowing_after is not None and not narrowing_after.holds_fill:
                return _answer_with_placeholders(
                    aggregate,
                    func,
                    narrowing_after,
                    group_idx,
                    a,
                    size,
                    fill_value,
                    order,
                    axis,
                    skip_negative_idx,
                    {**dict(zip(extra_names, extra, strict=True)), **kwargs},
                )
            # the rows of the call, skipped ones included: the dtype of a sum
            # is derived from the arguments, and no label is read for it
            n_key = len(group_idx) if (func in _N_DEPENDENT_FUNCS and a_key in _N_DEPENDENT_ADTYPES) else 0
            try:
                # a dtype that is no key of the cache raises there, which is caught
                plan_dtype, plan_fill = _dtype_fill_plan(
                    func,
                    a_key,
                    dtype if narrowing_after is None else narrowing_after.computing,
                    fill_value,
                    n_key,
                    False,
                )
            except TypeError:
                # unhashable dtype/fill_value - resolve on the slow path
                plan_dtype = None
            if plan_dtype is not None:
                ret = driver_call(
                    group_idx,
                    a,
                    -1 if size is None else size,
                    plan_dtype,
                    _aux_dtype(handle, a_key, plan_dtype, narrowing),
                    _driver_fill(handle, plan_fill),
                    extra,
                    skip_negative_idx,
                )
                if handle.post is not None:
                    ret = handle.post(ret, group_idx, plan_fill)
                else:
                    # only the collecting operation assembles a list
                    ret = cast(AResult, ret)
                if is16 and dtype is None and is_float16_fill(plan_fill):
                    ret = cast(AResult, round_float16(ret))
                if narrowing_after is not None:
                    ret = narrow_answers(ret, narrowing_after.requested)
                return ret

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
        # a narrower integer dtype is cast into, with the range checked - the
        # rows of the call counted as the ladder of the sums counts them
        narrowing = narrowing_after = None
        if dtype is not None:
            narrowing = resolve_narrowing(func, dtype, scalar_dtype(a), len(group_idx), fill_value)
            narrowing_after = None if handle.narrows_at_write else narrowing
        if narrowing_after is not None:
            if not narrowing_after.holds_fill:
                return _answer_with_placeholders(
                    aggregate,
                    func,
                    narrowing_after,
                    call_idx,
                    call_a,
                    size,
                    fill_value,
                    order,
                    axis,
                    skip_negative_idx,
                    {**dict(zip(extra_names, extra, strict=True)), **kwargs},
                )
            dtype = narrowing_after.computing
        if func == "topk":
            # the topk answers a (size, k) matrix: the axis of a 1d value
            # leaves the answer at its (size, k) and is granted, a group
            # index of more dimensions is refused - the same calls the numpy
            # backend grants and refuses
            check_topk_input(ndim_idx)

        # TODO: The typecheck should be done by the wrapper itself, not by resolve_answer_dtype
        scalar = is_scalar_input(a)
        # a scalar reaches the compiled driver as a full column of that one
        # value, so its dtype is all that is left to resolve the plan from
        a_key = scalar_dtype(a) if scalar else cast("npt.NDArray[np.generic]", a).dtype
        n_key = len(group_idx) if (func in _N_DEPENDENT_FUNCS and a_key in _N_DEPENDENT_ADTYPES) else 0
        # the kind of the fill, asked again of a sequence that had no dtype
        # to ask before its validation
        check_fill_kind(fill_value, a_key)
        # the positions of an unsigned dtype are found in intp, and take the
        # dtype and the fill of the caller once shaped
        dtype, fill_value, unsigned_positions = resolve_positions_dtype(func, dtype, fill_value)
        try:
            # a dtype that is no key of the cache raises there, which is caught
            dtype, fill_value = _dtype_fill_plan(func, a_key, dtype, fill_value, n_key, scalar)
        except TypeError:
            # unhashable dtype/fill_value - resolve without the cache
            dtype, fill_value = _resolve_dtype_fill_plan(func, a_key, dtype, fill_value, n_key, scalar)
        if scalar:
            # scalar input is sum/prod/len only (the plan raises otherwise) -
            # materialize it for the jitted driver
            a = np.full(len(group_idx), a)
        group_idx = np.ascontiguousarray(group_idx)
        a = np.ascontiguousarray(a)

        ret = driver_call(
            group_idx,
            a,
            flat_size,
            dtype,
            _aux_dtype(handle, a_key, dtype, narrowing),
            _driver_fill(handle, position_marker(validated, fill_value)),
            extra,
            skip_negative_idx,
        )
        if handle.post is not None:
            # the post hook makes what the driver assembled the result of the
            # caller
            ret = handle.post(ret, group_idx, fill_value)
        else:
            # only the collecting operation assembles a list
            ret = cast(AResult, ret)

        if ndim_idx <= 1 and func == "topk":
            # the topk answers (size, k)
            check_topk_shape(ret, flat_size, int(extra[0]))
        ret = shape_answer(ret, validated, fill_value, order, axis, func)
        if is16 and user_dtype is None and is_float16_fill(fill_value):
            ret = cast(AResult, round_float16(ret))
        ret = cast_unsigned_positions(ret, unsigned_positions)
        if narrowing_after is not None:
            ret = narrow_answers(ret, narrowing_after.requested)
        return ret

    return aggregate


def _compiled_group_loop(func: Callable[..., AScalar]) -> tuple[Callable[..., None], Callable[..., None]]:
    """Compile a user callable and wrap the per-group loop around it: the
    sequential one, and the parallel one that cuts the *groups* into ranges
    the threads work on one after another.  The counting sort stays single
    threaded in both - a third of the work, and the values of a group have to
    be together where the callable is called on them."""
    nb_func = nb.njit(func)
    # the helpers are compiled for this loop alone - a compiled specialization
    # must not reach into the dispatchers of another operation
    count = nb.njit(group_count)
    starts_of = nb.njit(group_starts)
    place = nb.njit(group_place)
    ranges = nb.njit(group_ranges)

    @nb.njit
    def place_values(
        group_idx: npt.NDArray[np.integer], a: npt.NDArray[np.number], n_groups: int, skip_negative_idx: bool
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.number]]:
        """The counting sort that places the values of every group in a
        contiguous block, in input order (a stable argsort's order at a
        fraction of its cost: 1.3ms against 33ms per 500k values), handing
        back the counts and the block starts besides."""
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
        """The callable of the caller, applied to the values of a range of
        groups - a call per group costs more than a cheap callable (6.0ms
        against 4.3ms per million values)."""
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
            # not worth it, or one thread only: the sequential loop, bit for
            # bit
            apply_range(0, n_groups, counts, starts, a_sorted, ret)
            return
        # the groups are cut into ranges of about equal value count, every
        # group in exactly one - no two threads touch one group, nothing is
        # folded afterwards, the result is the sequential loop's bit for bit
        n_ranges = group_chunk_count(n_threads, n_groups)
        # the largest block of every range is not needed here: the callable is
        # called on the block of the group itself
        edges, _largest = ranges(counts, n_ranges)
        for r in nb.prange(n_ranges):
            apply_range(edges[r], edges[r + 1], counts, starts, a_sorted, ret)

    return loop, mt_loop


def build_generic_aggregate(func: Callable[..., AScalar]) -> Callable[..., AResult]:
    """Create the aggregation loop for an arbitrary user callable, applied to
    the values of every group, the data sorted by group index first.  No
    on-disk caching here: the captured user callable has no stable cache key
    (and potentially an unstable repr), so numba's cache could neither be
    relied on to hit, nor trusted against false hits.
    """
    jitfunc, mt_jitfunc = _compiled_group_loop(func)

    def aggregate(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None = None,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        order: RavelOrder = "C",
        dtype: npt.DTypeLike | None = None,
        axis: int | None = None,
        ddof: float = 0,
        skip_negative_idx: bool = False,
    ) -> AResult:
        # this loop runs only for funcs that are no key of the dispatch table:
        # no arg reduction, no one-to-one answer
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
        group_idx, a, flat_size = validated[:3]

        # without a dtype of the caller, the answer of a callable of the
        # caller is read as a float - what the numpy based backends answer in
        requested = dtype is not None
        dtype = np.dtype(dtype) if requested else np.dtype(np.float64)
        fill_value = resolve_fill_value(func, fill_value, dtype)
        resolve_result_fill_value(fill_value, dtype, func=func, requested=requested)
        ret = np.full(flat_size, fill_value, dtype=dtype)
        group_idx = np.ascontiguousarray(group_idx)

        # the thread count is asked of every call that is big enough for the
        # parallel path at all - a small call should not pay for the runtime
        # call
        if len(group_idx) >= GROUP_MT_MIN_VALUES:
            n_threads = mt_thread_count()
        else:
            n_threads = 1
        if n_threads > 1:
            run_in_team(n_threads, mt_jitfunc, group_idx, a, ret, n_threads, skip_negative_idx)
        else:
            jitfunc(group_idx, a, ret, skip_negative_idx)

        return shape_answer(ret, validated, fill_value, order, axis, func)

    return aggregate


@functools.lru_cache(maxsize=128)
def _get_cached_generic(func: Callable[..., AScalar]) -> Callable[..., AResult]:
    """LRU-cache generic aggregate loops per user callable (bounded)."""
    return build_generic_aggregate(func)


def _custom_operation(func: Callable[..., AScalar]) -> Resolved:
    """The operation of a callable of the caller's own: compiled into a loop
    over the groups, memoized in the bounded LRU of this backend (the
    compilation is the expensive part).
    """
    callable_ = custom_callable(func)
    if not can_name_a_function(callable_):
        raise TypeError(
            "numba can only compile a function as func, a callable object is not one of those (the numpy implementation runs any callable)"
        ) from None

    def op(
        group_idx: npt.NDArray[np.integer],
        a: AValue,
        size: int | tuple[int, ...] | npt.NDArray[np.integer] | None = None,
        fill_value: AFillValue = DEFAULT_FILL_VALUE,
        order: RavelOrder = "C",
        dtype: npt.DTypeLike | None = None,
        axis: int | None = None,
        **kwargs: Any,
    ) -> AResult:
        # numba has no float16: the values survive the widening cast to
        # float32 exactly, an inexact result is rounded back to the dtype of
        # the input
        is16 = getattr(a, "dtype", None) == np.float16
        if is16:
            a = cast("npt.NDArray[np.number]", a).astype(np.float32)
        loop = _get_cached_generic(callable_)
        ret = loop(group_idx, a, size, fill_value, order, dtype, axis, **kwargs)
        return cast("AResult", round_float16(ret)) if is16 and dtype is None else ret

    return Resolved(callable_, op)


# --------------------------------------------------------------- registry
#
# the families of the functions, in the order of their registration: every
# module names its kernels in ``KERNELS``, and the table of the backend is
# all of them - a family that is not named here does not exist
_FAMILIES = (reductions, argreductions, averaging, order, integration, cumulative, sorting, distinct, collect)


_TABLE: dict[str, KernelPair] = merge_tables(_FAMILIES, "KERNELS")


def state_bytes_per_group(func: str, dtype: np.dtype = np.dtype("float64")) -> int:
    """The bytes the state of the operation holds per group.

    The state of the parallel path is what the cost model measures against
    the cache of the machine; the benchmark table of the thread counts
    reports it beside the times.
    """
    pair = _TABLE[func]
    handle = pair.plain
    measure = handle.state_bytes_per_group_of
    assert measure is not None  # every kernel carries the declaration
    layout = StateLayout(dtype, dtype, dtype)
    return measure(layout)


def get_ops() -> dict[str, Callable[..., AResult]]:
    """Create the wrapper function of every registered operation variant."""
    funcs: dict[str, Callable[..., AResult]] = {}
    for funcname, pair in _TABLE.items():
        funcs[funcname] = build_aggregate_op(funcname, pair.plain)
        if funcname not in funcs_no_separate_nan:
            funcs["nan" + funcname] = build_aggregate_op("nan" + funcname, pair.nan)
    return funcs


_op_dict = get_ops()


def get_tick_ops() -> dict[str, Callable[..., AResult]]:
    """The operations of the backend on the int64 ticks of temporal values -
    for the functions whose numeric kernel is not exact on them: the float64
    mean rounds, the int64 median promotes to float64.

    The kernel of such a function names its tick kernel (``handle.tick``, see
    ``kernel.temporal``), and the operation is built from it by the same
    factory as the numeric ones - so range and method names of a quantile are
    asked of both alike.  The percentile shares the kernel of the quantile
    and its operation: the policy of the package hands the fraction over.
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


_tick_ops = get_tick_ops()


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
    """The call of an operation of this backend: the flattening order travels
    between the fill value and the dtype, where the temporal policy of the
    package does not have to know it - and the values are flat, along no
    axis."""
    return op(group_idx, values, size, fill_value, order, dtype, None, **kwargs)


def get_temporal_ops(
    op_dict: Mapping[str, Callable[..., AResult]],
    tick_ops: Mapping[str, Callable[..., AResult]],
) -> dict[str, Callable[..., tuple[AResult, AFillValue]]]:
    """The temporal operation of every function of the backend: the policy of
    the function and the operations of the backend, composed into the
    operation that answers the datetime64 and the timedelta64 input.  The
    compiled kernels of this backend take the temporal values as they are, so
    they are the native operation of the functions that have one."""

    def resolve(name: str) -> Callable[..., AResult] | None:
        return op_dict.get(name)

    ops: dict[str, Callable[..., tuple[AResult, AFillValue]]] = {}
    for name in function_names():
        ops[name] = build_temporal_op(
            name,
            op_dict.get(name),
            tick_op=tick_ops.get(name),
            # the compiled kernels take the temporal values as they are
            native=True,
            call=_call_operation,
            resolve=resolve,
            # the tick kernels carry the NaT policy of the function
            # themselves: the plain form poisons the group of a NaT, the nan
            # form leaves it out - the engine hands the rows over as they are
            tick_handles_nat=tick_ops.get(name) is not None,
        )
    return ops


_temporal_ops = get_temporal_ops(_op_dict, _tick_ops)

# alias (string or callable) -> (canonical name, wrapper function), every
# alias of every known function and so one dict lookup on the call path -
# names this backend has no wrapper for come along holding None
dispatch = Registry(_op_dict, aliasing, _custom_operation, _temporal_ops)
