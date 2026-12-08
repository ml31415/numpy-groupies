"""What a kernel asks of its input before it runs: the shapes and dtypes, the
fill value, the number of the groups.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import numba as nb
import numpy as np
import numpy.typing as npt

from numpy_groupies.dtypes import (
    TEMPORAL_KINDS,
    is_temporal_scalar,
)
from numpy_groupies.fills import check_fill_kind
from numpy_groupies.npg_numba.jit import njit_stable, register_overload
from numpy_groupies.temporal import NAT_TICK
from numpy_groupies.typing import AScalar
from numpy_groupies.validation import (
    EMPTY_GROUP_IDX,
    FILL_NOT_BOOLEAN,
    FILL_NOT_CONVERTIBLE,
    LENGTH_MISMATCH,
    NON_INTEGER_GROUP_IDX,
    OBJECT_COLUMN_NOT_FOR_NUMBA,
    TOO_LARGE_SIZE_PREFIX,
    is_integer_dtype,
    is_numeric_dtype,
)


def resolve_default_fill(fill_default: AScalar, out_dtype: np.dtype) -> AScalar:
    """The njit-kernel twin of the DEFAULT_FILL_VALUE resolution: a nan default
    only fits inexact outputs (a complex output needs the nan in both parts),
    a temporal output takes its unit's zero or NaT as the scalar (an int cannot
    be written into a temporal array), integer and bool fall back to 0."""
    if out_dtype.kind in TEMPORAL_KINDS:
        if fill_default != fill_default:  # nan
            return cast("AScalar", np.asarray(NAT_TICK).view(out_dtype)[()])
        return cast("AScalar", np.asarray(0, dtype=np.int64).view(out_dtype)[()])
    if fill_default != fill_default:  # nan
        if out_dtype.kind == "c":
            return complex(fill_default, fill_default)
        if out_dtype.kind not in "fc":
            return 0
    return fill_default


# What the drivers of this package are written for: two flat 1d arrays, of
# integer labels and of numeric values, of the same length and not empty.
# Shape and dtype are what a type knows - jitted code is answered by the
# typing function of the kernel, a python call by its body, and the two value
# checks go into both entry points (see ``make_stub``).  ``aggregate()`` is
# the entry point that knows an axis, an indexed ``group_idx`` and a single
# value repeated over every label, and it validates all of that in
# ``numpy_groupies.input_validation`` before a driver sees anything.  The
# words of the complaints live in ``numpy_groupies.validation`` - python call
# and kernels say the same things about the same faults.
FLAT_INPUT = "the kernels take flat one-dimensional input"
_SCALAR_INPUT = "the kernels take one value per label - a scalar is not supported"
NUMERIC_VALUES = "the kernels take numeric values"

# the temporal dtypes a kernel does not take.  The comparisons of compiled code
# order temporal values (NaT as the smallest tick) and ``val != val`` detects
# NaT like a nan, so the selection and reduction kernels run on temporal values
# directly - but the arithmetic of the squared moments has no temporal unit
# (numpy refuses it as well), the sort of numba makes no move when a NaT is in
# the values (its comparison leaves the NaT incomparable, and the algorithm
# hands the input back - numba/numba#10981; the partition answers the NaT the
# way numpy does), and the truthiness and hashing of a temporal value are not
# compiled operations.
_TEMPORAL_KERNEL_REFUSED = frozenset(
    {
        "sort",
        "all",
        "any",
        "prod",
        "cumprod",
        "var",
        "std",
        "skew",
        "kurt",
        "trapezoid",
        "sumofsquares",
    }
)
# a datetime64 sum has no unit to accumulate either; the durations of a
# timedelta64 add up fine, NaT included, which the addition propagates
_TEMPORAL_DATETIME_REFUSED = frozenset({"sum", "cumsum"})


def _temporal_refusal(stub_name: str, a_dtype: np.dtype) -> str:
    """The complaint of a kernel that does not take temporal values."""
    base = stub_name.removeprefix("nan")
    if a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED:
        return (
            f"the {stub_name} kernel takes no {a_dtype.name} values - numpy refuses {base} "
            f"of datetime64 values as well, and so does aggregate()"
        )
    return (
        f"the {stub_name} kernel takes no {a_dtype.name} values - aggregate() aggregates "
        f"temporal input on its int64 ticks"
    )


def temporal_gate(stub_name: str, a_dtype: np.dtype) -> None:
    """Refuse the temporal dtypes a kernel cannot take, by its name."""
    base = stub_name.removeprefix("nan")
    if base in _TEMPORAL_KERNEL_REFUSED or (a_dtype.kind == "M" and base in _TEMPORAL_DATETIME_REFUSED):
        raise TypeError(_temporal_refusal(stub_name, a_dtype))


# what only the kernel of an operation that cannot place a fill value has to
# say - the collecting one, whose absent group holds an empty sequence
NO_FILL_REFUSAL = "The {name} kernel has no fill_value - an absent group holds an empty sequence"


def _ndim(x: Any) -> int:
    """The number of dimensions of an argument, before it is converted - the
    conversion would promote a scalar to a one-element array and mask the
    right complaint."""
    ndim = getattr(x, "ndim", None)
    if ndim is None:
        return int(np.ndim(x))
    return int(ndim)


def kernel_inputs(group_idx: Any, a: Any) -> tuple[Any, Any]:
    """The two arrays of a python call of a kernel, contiguous and checked.

    What the typing function answers for jitted code by type - a shape it can
    see, a dtype it can name - the python call answers here, where the arrays
    are values again and it can name the entry point that knows an axis.
    """
    ndim_group_idx = _ndim(group_idx)
    ndim_a = _ndim(a)
    if ndim_a == 0:
        raise ValueError(_SCALAR_INPUT)
    if ndim_group_idx != 1 or ndim_a != 1:
        raise ValueError(f"{FLAT_INPUT} - use aggregate() for an axis or an indexed group_idx")
    group_idx = np.ascontiguousarray(group_idx)
    a = np.ascontiguousarray(a)
    if not is_integer_dtype(group_idx.dtype):
        # the same complaint the python-level call makes about the labels
        raise TypeError(NON_INTEGER_GROUP_IDX)
    if a.dtype.kind == "O":
        # the compiled driver has no dtype for the values of an object column
        # - the complaint is the one of the package and not the TypingError
        # of the compiler behind it
        raise TypeError(OBJECT_COLUMN_NOT_FOR_NUMBA)
    if not is_numeric_dtype(a.dtype) and a.dtype.kind not in TEMPORAL_KINDS:
        raise ValueError(f"{NUMERIC_VALUES}, not {a.dtype}")
    return group_idx, a


def tick_fill(fill_value: Any, a_dtype: np.dtype) -> int:
    """The tick of the fill value of a temporal column, for its tick kernel.

    Nothing given and a nan are the NaT of the unit, a plain number is a tick
    of that unit, and a date or a duration of the column's own kind is read in
    that unit: ``np.int64()`` of it reads its value and forgets its unit, and of
    a date even answers its seconds since the epoch.  The kind of the fill is
    asked here too - the tick stub answers a temporal column without ever
    reaching the python prologue that asks it for the other kernels.
    """
    check_fill_kind(fill_value, a_dtype)
    if fill_value is None or (isinstance(fill_value, float) and fill_value != fill_value):
        return NAT_TICK
    if is_temporal_scalar(fill_value):
        return int(np.asarray(fill_value, dtype=a_dtype).view(np.int64))
    return int(fill_value)


def temporal_fill_scalar(fill_value: Any, out_dtype: np.dtype) -> AScalar:
    """The fill value of a temporal output, as the scalar of its dtype: a nan
    (and the averaging functions' default) is the unit's NaT, an integer the
    tick it names, and a temporal value passes through."""
    if isinstance(fill_value, (float, np.floating)) and fill_value != fill_value:
        return cast("AScalar", np.asarray(NAT_TICK).view(out_dtype)[()])
    if isinstance(fill_value, (np.datetime64, np.timedelta64)):
        if np.asarray(fill_value).dtype.kind == out_dtype.kind:
            return cast("AScalar", np.asarray(fill_value).astype(out_dtype)[()])
        raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=out_dtype.type.__name__))
    if isinstance(fill_value, (bool, np.bool_, int, np.integer)):
        # a plain number names the tick of the unit, as it does for
        # aggregate() - the value plus the ticks since the NaT would make
        # the zero of the unit the end of time and answer it with a NaT
        return cast("AScalar", np.asarray(int(fill_value), dtype=np.int64).view(out_dtype)[()])
    raise ValueError(FILL_NOT_CONVERTIBLE.format(dtype=out_dtype.type.__name__))


def numpy_dtype(dtype: Any) -> np.dtype | None:
    """The numpy dtype of a dtype of either world (numba translates its element
    types, and the ``numpy_groupies.validation`` predicates ask the translated
    one)."""
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return dtype
    return nb.np.numpy_support.as_dtype(dtype)


def fill_type_ok(fill_type: Any) -> bool:
    """Whether the type of the fill value can hold a number.

    The typing function sees the type, not the value: a non-number (a string,
    say) is refused ahead of the driver's numba error.  A None is the "give me
    the default" of the signature, and an optional value may hold it - both
    are fine.
    """
    if fill_type is None:
        # the signature default: numba hands the None of an omitted argument here
        return True
    if isinstance(
        fill_type, (nb.types.NoneType, nb.types.Number, nb.types.Boolean, nb.types.NPDatetime, nb.types.NPTimedelta)
    ):
        return True
    if isinstance(fill_type, nb.types.Omitted):
        # an omitted argument - it carries the signature's None, which asks for
        # the operation's default
        return fill_type.value is None
    if isinstance(fill_type, nb.types.Optional):
        return isinstance(
            fill_type.type, (nb.types.Number, nb.types.Boolean, nb.types.NPDatetime, nb.types.NPTimedelta)
        )
    return False


def _fill_fits(fill_value: Any, low: Any, high: Any, high_exclusive: Any) -> bool:
    """Whether the fill value fits the output it fills.

    The overload below picks the comparison that is exact per type: a signed
    integer against the integer bounds of the output, everything else against
    the bounds a float holds exactly (a nan fits nothing) - an unsigned at the
    very top of the output range is refused, where numpy would take it.  The
    function itself is never called - jitted code reaches the overload's
    implementation.
    """
    raise NotImplementedError("the overload of _fill_fits provides the implementation")


@register_overload(_fill_fits)
def _fill_fits_overload(fill_value: Any, low: Any, high: Any, high_exclusive: Any) -> Callable[..., bool]:
    if isinstance(fill_value, nb.types.Integer) and getattr(fill_value, "signed", True):
        # against the integer bounds - the largest one fits exactly, which a
        # float comparison would not say
        def _fill_fits_body(fill_value: Any, low: Any, high: Any, high_exclusive: Any) -> bool:
            return bool(low <= fill_value <= high)
    else:
        # against the bounds a float holds exactly - a nan fits nothing
        def _fill_fits_body(fill_value: Any, low: Any, high: Any, high_exclusive: Any) -> bool:
            return bool(fill_value == fill_value and low <= fill_value < high_exclusive)

    return _fill_fits_body


@njit_stable
def fill_differs(fill_value: Any, forced_fill: float) -> bool:
    """Whether the fill value is the caller's own rather than the forced default.

    A temporal fill is compared by its tick, since numba knows no comparison of
    a temporal scalar with a number.  The comparison asks no unit question: the
    zero this decision is given is the zero of the unit as well as the number
    zero, and a default that is no whole number - the nan of the operations
    that fill with nan - is no tick at all, so no date and no duration is ever
    equal to it.  What differs, the NaT included, is the caller's own and
    belongs into the groups the loop never touched.  The isinstance is dead
    code for the numeric dtypes.
    """
    if isinstance(fill_value, (np.datetime64, np.timedelta64)):
        if forced_fill != forced_fill or forced_fill != int(forced_fill):
            return True
        return bool(np.int64(fill_value) != np.int64(int(forced_fill)))
    return bool(fill_value != forced_fill)


@njit_stable
def require_inputs(group_idx: Any, a: Any) -> None:
    """The two value checks a call of a kernel cannot be trusted to skip: an
    empty ``group_idx`` leaves the driver nothing to reduce, and a short ``a``
    has it read past the end of the array, which numba never catches.  The
    python call asks the same two questions in ``_python_prologue``."""
    if len(group_idx) == 0:
        raise ValueError(EMPTY_GROUP_IDX)
    if len(a) != len(group_idx):
        raise ValueError(LENGTH_MISMATCH)


@njit_stable
def require_fittable(
    fill_value: Any,
    is_bool: bool,
    is_exact: bool,
    low: int,
    high: int,
    high_exclusive: float,
    message: str,
) -> None:
    """Whether the fill value fits the output, as compiled code sees it: a
    boolean output takes the two booleans, an integer output an exact number
    of its own range, the inexact ones anything, and a temporal output the
    temporal value it is handed - a NaT is the fill a NaT result asks for, no
    bound of a number holds it.  The bounds and the complaint are resolved by
    the typing function once per compiled signature (``_typing_prologue``) -
    jitted code cannot ask numpy.
    """
    if isinstance(fill_value, (np.datetime64, np.timedelta64)):
        return
    if is_bool and fill_value != 0 and fill_value != 1:
        raise ValueError(FILL_NOT_BOOLEAN)
    if is_exact and not _fill_fits(fill_value, low, high, high_exclusive):
        raise ValueError(message)


@functools.cache
def array_type(dtype: np.dtype) -> nb.types.Type:
    """The numba type of a contiguous 1d array of *dtype*.

    The dtype rules are read through this type from the python call too, so the
    two calls of one kernel cannot disagree about the output dtype.  One type
    per dtype is enough, and cached - ``typeof`` of an array costs a dozen
    microseconds, more than the whole call of a small kernel.
    """
    return cast("nb.types.Type", nb.typeof(np.empty(0, dtype=dtype)))


@njit_stable
def raise_too_large_for_size(size_arg: int) -> None:
    """The complaint of an explicit size that is too small.

    Built in a function of its own: the numba string machinery inlined into
    the caller cost the hot loops of every operation ~15% - more than the
    size in the message is worth.
    """
    raise ValueError(TOO_LARGE_SIZE_PREFIX + str(size_arg))


@njit_stable
def checked_max_groups(group_idx: npt.NDArray[np.integer], size_arg: int) -> int:
    """The number of the groups of one aggregation, with every index known to
    be below it: one past the largest index, or the explicitly requested size
    where that is no smaller.

    The scan for the largest index is taken in any case.  It is for the scans
    that check no more than the sign of an index themselves - the first, the
    last and the arg-reductions: a check of the upper end in their loop
    measured 0.04 ms per half a million values, this scan 0.06 ms, and a
    loop that checks would pay for both where no size is requested.
    """
    n_groups: int = np.max(group_idx) + 1
    if size_arg >= 0:
        # an explicit size may be larger than the largest index, never smaller
        if n_groups > size_arg:
            raise_too_large_for_size(size_arg)
        n_groups = size_arg
    return n_groups


@njit_stable
def resolve_max_groups(group_idx: npt.NDArray[np.integer], size_arg: int) -> int:
    """The number of the groups of one aggregation: the explicitly requested
    size, or one past the largest group index if there is none.

    The scan of the indices for their largest is a pass over all of them
    (3ms per ten million indices), so it is only worth its price when the
    number is not known yet.  A requested size that is too small is not
    complained about here: the kernel knows the number and keeps the bounds
    check of the indices - the complaint comes from there.
    """
    if size_arg >= 0:
        return size_arg
    n_groups: int = np.max(group_idx) + 1
    return n_groups
