"""The public API of the package.

``aggregate`` is the best implementation available at import time (numba,
else numpy, else pure python); every function is also a name of its own
(``npg.mean(group_idx, a)``).

The implementations are the modules ``npg_numpy``, ``npg_numba``, ``npg_purepy`` and their aggregates
``aggregate_np``, ``aggregate_nb``, ``aggregate_py``; ``aggregate_numpy``, ``aggregate_numba`` and
``aggregate_purepy`` are the same modules, kept as aliases.  A name of an implementation is ``None``
where its package is missing; pure python is always there.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

from numpy_groupies import npg_purepy
from numpy_groupies.cache import purge_cache
from numpy_groupies.functions import bind_functions
from numpy_groupies.gathering import bind_uaggregate
from numpy_groupies.registry import function_names

# the refusals of a value a dtype does not hold, for the caller to catch
from numpy_groupies.validation import DtypeValueError, LossyConversionError, OutOfRangeError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal, Protocol, overload

    import numpy.typing as npt

    from numpy_groupies.grouping import GroupBy
    from numpy_groupies.npg_numpy.labeling import Labeling
    from numpy_groupies.registry import FuncName
    from numpy_groupies.typing import AFillValue, AResult, AScalar, AValue, RavelOrder

    class Aggregate(Protocol):
        """The canonical signature of the public ``aggregate`` (bound to the best
        implementation at import time).

        Differences to the most restrictive one: the pure python fallback does
        not take a sequence ``size``; only numba honours ``out``.
        """

        def __call__(
            self,
            group_idx: npt.NDArray[np.integer],
            a: AValue,
            func: FuncName | Callable[..., AScalar] = "sum",
            size: int | Sequence[int] | None = None,
            fill_value: AFillValue = ...,
            order: RavelOrder = "C",
            dtype: npt.DTypeLike | None = None,
            axis: int | None = None,
            out: npt.NDArray[np.number] | None = None,
            skip_negative_idx: bool = False,
            **kwargs: Any,
        ) -> AResult: ...

    class EntryPoint(Protocol):
        """Entry point of one function of the package: the ``aggregate`` arguments
        plus the function's own ones (``ddof``, ``q``, ``dx``, ``reverse``),
        passed between ``a`` and ``size`` at runtime and not spelled out here.
        """

        def __call__(
            self,
            group_idx: npt.NDArray[np.integer],
            a: AValue,
            *args: Any,
            size: int | Sequence[int] | None = None,
            fill_value: AFillValue = ...,
            order: RavelOrder = "C",
            dtype: npt.DTypeLike | None = None,
            axis: int | None = None,
            **kwargs: Any,
        ) -> AResult: ...

    # the gather of a result: numpy and numba gather into an array, pure
    # python (without numpy) into a list
    def unpack(
        group_idx: npt.NDArray[np.integer], ret: AResult | list[Any], fill_value: AFillValue = ...
    ) -> AResult | list[Any]: ...

    class UnpackInto(Protocol):
        """The signature of ``unpack_into``: the gather into an array of the caller."""

        def __call__(
            self, group_idx: npt.NDArray[np.integer], ret: AResult, out: AResult, fill_value: AFillValue = ...
        ) -> AResult: ...

    class ToLabels(Protocol):
        """The labeling of the values into the group labels the aggregations take.

        The signature of the public ``to_labels`` (bound to the best
        implementation at import time).
        """

        @overload
        def __call__(
            self,
            values: npt.ArrayLike,
            *,
            sort: bool = ...,
            missing: Any = ...,
            dtype: npt.DTypeLike = ...,
            return_uniques: Literal[False] = ...,
        ) -> npt.NDArray[np.integer[Any]]: ...

        @overload
        def __call__(
            self,
            values: npt.ArrayLike,
            *,
            sort: bool = ...,
            missing: Any = ...,
            dtype: npt.DTypeLike = ...,
            return_uniques: Literal[True],
        ) -> Labeling: ...

    class Factorize(Protocol):
        """The signature of the public ``factorize``: ``to_labels`` with ``return_uniques=True``."""

        def __call__(
            self, values: npt.ArrayLike, *, sort: bool = False, missing: Any = ..., dtype: npt.DTypeLike = ...
        ) -> Labeling: ...

    class RelabelDense(Protocol):
        """The signature of the public ``relabel_dense``."""

        @overload
        def __call__(self, labels: npt.ArrayLike, *, return_uniques: Literal[False] = ...) -> npt.NDArray[np.intp]: ...

        @overload
        def __call__(self, labels: npt.ArrayLike, *, return_uniques: Literal[True]) -> Labeling: ...

    class LabelPeriods(Protocol):
        """The signature of the public ``label_periods``."""

        @overload
        def __call__(
            self, values: npt.ArrayLike, freq: str = ..., *, missing: Any = ..., return_uniques: Literal[False] = ...
        ) -> npt.NDArray[np.intp]: ...

        @overload
        def __call__(
            self, values: npt.ArrayLike, freq: str = ..., *, missing: Any = ..., return_uniques: Literal[True]
        ) -> Labeling: ...

    # tools needing a package the caller may not have: None where absent
    unpack_into: UnpackInto | None
    step_count: Callable[[npt.ArrayLike], int] | None
    step_indices: Callable[[npt.ArrayLike], npt.NDArray[np.intp]] | None
    multi_arange: Callable[[npt.ArrayLike], npt.NDArray[np.intp]] | None
    label_contiguous: Callable[[npt.ArrayLike], npt.NDArray[np.intp]] | None
    relabel_dense: RelabelDense | None
    relabel_masked: Callable[[npt.ArrayLike, npt.ArrayLike], npt.NDArray[np.intp]] | None
    to_labels: ToLabels | None
    factorize: Factorize | None
    to_labels_np: ToLabels | None
    to_labels_nb: ToLabels | None
    # the old names of two labeling functions that run out
    label_contiguous_1d: Callable[[npt.ArrayLike], npt.NDArray[np.intp]] | None
    relabel_groups_unique: Callable[[npt.ArrayLike], npt.NDArray[np.intp]] | None
    relabel_groups_masked: Callable[[npt.ArrayLike, npt.ArrayLike], npt.NDArray[np.intp]] | None
    combine_labels: Callable[[Sequence[npt.ArrayLike]], npt.NDArray[np.int64]] | None
    label_periods: LabelPeriods | None
    # the values in no group of the labeling unless the caller names others
    MISSING_VALUES: tuple[Any, ...] | None
    default_fill_value: Callable[..., AFillValue] | None
    groupby: Callable[..., GroupBy[Any]] | None


# ---------------------------------------------------------------------------
# the implementations
#
# An implementation is a module: aggregate and per-function
# entry points as attributes (the numba kernels too, which jitted code can
# reach; a plain python object is no numba type, a module attribute is).

# implementation modules - None where the needed package is not installed
npg_numpy: ModuleType | None
npg_numba: ModuleType | None
# the gather of the numba implementation for ``uaggregate``, None where it is absent
_gather_into_nb: Callable[..., AResult] | None

# implementation aggregates - None where the implementation is absent
aggregate: Aggregate
aggregate_np: Aggregate | None
aggregate_nb: Aggregate | None
# pure python is always there and keeps its own type: it answers with a list
# where the numpy and numba implementations answer with an array
aggregate_py = npg_purepy.aggregate
aggregate_purepy = npg_purepy

# registered so that ``import numpy_groupies.aggregate_purepy`` works
sys.modules["numpy_groupies.aggregate_purepy"] = npg_purepy

try:
    import numpy as np
except ImportError:
    # no numpy, no numpy implementation: none of its names
    npg_numpy = None
    aggregate_np = None
    aggregate_numpy = None
    multi_arange = None
    label_contiguous = None
    relabel_dense = None
    relabel_masked = None
    combine_labels = None
    label_periods = None
    MISSING_VALUES = None
    to_labels = cast("ToLabels", None)
    factorize = cast("Factorize", None)
    to_labels_np = None
    label_contiguous_1d = None
    relabel_groups_unique = None
    relabel_groups_masked = None
    default_fill_value = None
    groupby = None
    step_count = None
    step_indices = None

    # pure python is the only implementation: it answers with a list and gathers a list
    aggregate = cast("Aggregate", aggregate_py)
    from numpy_groupies.npg_purepy import unpack
else:
    # importing the module also sets it as the package attribute
    from numpy_groupies import npg_numpy
    from numpy_groupies.npg_numpy import aggregate, unpack

    aggregate_np = aggregate
    aggregate_numpy = npg_numpy
    if npg_numpy is not None:
        sys.modules["numpy_groupies.aggregate_numpy"] = npg_numpy

    from numpy_groupies.fills import default_fill_value
    from numpy_groupies.labeling import MISSING_VALUES

    # the labeling helpers that run out, each a line of numpy with a warning
    from numpy_groupies.npg_numpy.deprecations import (
        label_contiguous,
        label_contiguous_1d,
        multi_arange,
        relabel_groups_masked,
        relabel_groups_unique,
        relabel_masked,
        step_count,
        step_indices,
    )
    from numpy_groupies.npg_numpy.labeling import (
        combine_labels,
        factorize,
        label_periods,
        relabel_dense,
        to_labels,
    )

    to_labels_np = to_labels

try:
    import numba
except ImportError:
    # no numba, no numba implementation
    npg_numba = None
    aggregate_nb = None
    aggregate_numba = None
    unpack_into = None
    _gather_into_nb = None
    to_labels_nb = None
else:
    # importing the module also sets it as the package attribute
    from numpy_groupies import npg_numba
    from numpy_groupies.npg_numba import aggregate, unpack, unpack_into
    from numpy_groupies.npg_numba.gather import gather_into as _gather_into_nb
    from numpy_groupies.npg_numba.labeling import factorize, to_labels

    # numba is the default aggregate of the package
    aggregate_nb = aggregate
    aggregate_numba = npg_numba
    to_labels_nb = to_labels
    if npg_numba is not None:
        sys.modules["numpy_groupies.aggregate_numba"] = npg_numba


# the aggregation broadcast back to the items, gathered into an array of the
# caller only where the aggregate of the package is the numba one
uaggregate = bind_uaggregate(aggregate, unpack, _gather_into_nb if aggregate is aggregate_nb else None)


# ---------------------------------------------------------------------------
# the functions of the package
#
# One entry point per function, with the function in the name; built at
# runtime from the entry point table so they cannot drift.  Declared for the
# type checker below; ``test_registry.py`` keeps the two in step.

_functions = bind_functions(aggregate, function_names())
globals().update(_functions)

# the names a pandas user looks for: ``count`` and ``size`` are the ``len`` -
# every value of the group, the nans as well (``nanlen`` leaves them out, and so does ``GroupBy.count``,
# as in pandas)
agg = aggregate
count = _functions["len"]
size = _functions["len"]

# the groupby over named columns, over the aggregate and the labeling bound
# above
if npg_numpy is not None:
    from numpy_groupies.grouping import bind_groupby

    # (both bound above, as npg_numpy is there)
    groupby = bind_groupby(aggregate, cast("ToLabels", to_labels))

    # pandas and polars are no dependencies and are not imported here.  Where
    # the caller has imported one already, its objects get the ``npg`` accessor
    # now; otherwise with the first of its objects grouped, or by the import of
    # ``numpy_groupies.pandas_flavor`` or ``numpy_groupies.polars_flavor``
    # (an entry of None blocks the import of a package)
    if sys.modules.get("pandas") is not None:
        from numpy_groupies import pandas_flavor
    if sys.modules.get("polars") is not None:
        from numpy_groupies import polars_flavor

if TYPE_CHECKING:
    sum: EntryPoint
    prod: EntryPoint
    first: EntryPoint
    last: EntryPoint
    len: EntryPoint
    nunique: EntryPoint
    mean: EntryPoint
    median: EntryPoint
    quantile: EntryPoint
    percentile: EntryPoint
    trapezoid: EntryPoint
    var: EntryPoint
    std: EntryPoint
    skew: EntryPoint
    kurt: EntryPoint
    all: EntryPoint
    any: EntryPoint
    allnan: EntryPoint
    anynan: EntryPoint
    max: EntryPoint
    min: EntryPoint
    argmax: EntryPoint
    argmin: EntryPoint
    sort: EntryPoint
    array: EntryPoint
    topk: EntryPoint
    mode: EntryPoint
    sumofsquares: EntryPoint
    cumsum: EntryPoint
    cumprod: EntryPoint
    cummax: EntryPoint
    cummin: EntryPoint
    nansum: EntryPoint
    nanprod: EntryPoint
    nanfirst: EntryPoint
    nanlast: EntryPoint
    nanlen: EntryPoint
    nannunique: EntryPoint
    nanmean: EntryPoint
    nanmedian: EntryPoint
    nanquantile: EntryPoint
    nanpercentile: EntryPoint
    nantrapezoid: EntryPoint
    nanvar: EntryPoint
    nanstd: EntryPoint
    nanskew: EntryPoint
    nankurt: EntryPoint
    nanall: EntryPoint
    nanany: EntryPoint
    nanmax: EntryPoint
    nanmin: EntryPoint
    nanargmax: EntryPoint
    nanargmin: EntryPoint
    nansumofsquares: EntryPoint
    nancumsum: EntryPoint
    nancumprod: EntryPoint
    nancummax: EntryPoint
    nancummin: EntryPoint


try:
    # Version is added only when packaged
    from numpy_groupies._version import __version__
except ImportError:
    try:
        from setuptools_scm import get_version
    except ImportError:
        __version__ = "0.0.0"
    else:
        __version__ = get_version(root="..", relative_to=__file__)
        del get_version
