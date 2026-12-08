"""The numba implementation of aggregate: compiled per-dtype kernels behind
one dispatch, with ``out=`` support and caching for custom callables.

``aggregate`` is the entry point; the modules beside it hold one kernel per
function of the package, under that function's name.  A kernel is the compiled
driver of its operation and nothing else, callable from jitted code and from
python alike - the jitted call resolves the output dtype from the numba types
at compile time, the python one from the dtype of the array, so the two cannot
answer with different dtypes.  Shapes are refused at compile time, the array
dtypes and the fill value in the python call; there is no further validation:
``group_idx`` must be flat, 1d and of an integer dtype, the values flat, 1d
and numeric.

Called from python a kernel takes the threads of the machine where that pays,
like ``aggregate()`` does - the same cost model, the same team.  Called from
jitted code it runs on the thread of its caller: compiled code that calls a
parallel function is not cached on disk, and a caller that wants threads
there spreads its own loop.

Every kernel takes ``(group_idx, a, size=-1, fill_value=<default>)`` plus the
argument of its own (``ddof``, ``q``, ``dx``, ``reverse``, which sorts each
group descending).  ``size=-1`` detects the group count from the data; the
``fill_value`` default is nan for inexact results, 0 otherwise, and None asks
for it.  ``array`` hands out a list of the arrays of the groups (numba cannot
hold an object array), an empty group an empty one - a custom fill value is
applied by ``aggregate()``.  ``topk`` answers a (size, k) matrix of the k
largest values, the missing values (nans, NaT) in no selection.

Against ``aggregate()`` the kernels are restricted to flat 1d input: sum
overflow guesses widen to int64, float16 is widened to float32 in the python
entry (the values survive that cast exactly, an inexact result is rounded
back once - from jitted code a float16 never arrives).  Datetime64 and
timedelta64 run on their int64 ticks: the ``aggregate()`` entry composes the
policy of ``numpy_groupies.temporal`` with the operations of this backend
(refusing what numpy refuses, carrying NaT, returning the unit), while the
kernels whose arithmetic can take temporal values aggregate them directly
(NaT is the smallest tick, ``val != val`` detects it) - the product and
cumulative product, the sum of squares, the dispersion, the higher moments,
the trapezoid, the truthiness and the sort refuse them by name, and the mean,
the median and the quantiles answer on the ticks, the mean exact, rounded
half to even.  What numpy refuses for a datetime64 alone - its sum and its
median - the kernels refuse as well, like ``aggregate()``.
"""

from numpy_groupies.cache import sweep_old_revisions_once
from numpy_groupies.npg_numba.api import aggregate
from numpy_groupies.npg_numba.dispatching import state_bytes_per_group as state_bytes_per_group
from numpy_groupies.npg_numba.gather import unpack, unpack_into
from numpy_groupies.npg_numba.jit import cache_revision
from numpy_groupies.npg_numba.labeling import factorize, to_labels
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
from numpy_groupies.npg_numba.steps import step_count, step_indices

# numba never removes a cached compile: the ones of the cache revisions before
# the one of this package are never read again, and are removed here - once
# per revision
sweep_old_revisions_once(cache_revision())


# ---------------------------------------------------------------------------
# the kernels - one stub per function of the package: the python entry of
# the compiled driver and the name jitted code calls.  Their names shadow
# the builtins 'len', 'sum', 'min', 'all' and 'any' for this whole module -
# the one place of the package where 'sum' is not the builtin.

sum = reductions.sum.plain.stub
nansum = reductions.sum.nan.stub
prod = reductions.prod.plain.stub
nanprod = reductions.prod.nan.stub
len = reductions.len.plain.stub
nanlen = reductions.len.nan.stub
all = reductions.all.plain.stub
nanall = reductions.all.nan.stub
any = reductions.any.plain.stub
nanany = reductions.any.nan.stub
last = reductions.last.plain.stub
nanlast = reductions.last.nan.stub
first = reductions.first.plain.stub
nanfirst = reductions.first.nan.stub
allnan = reductions.allnan.plain.stub
anynan = reductions.anynan.plain.stub
min = reductions.min.plain.stub
nanmin = reductions.min.nan.stub
max = reductions.max.plain.stub
nanmax = reductions.max.nan.stub
sumofsquares = reductions.sumofsquares.plain.stub
nansumofsquares = reductions.sumofsquares.nan.stub

argmax = argreductions.argmax.plain.stub
nanargmax = argreductions.argmax.nan.stub
argmin = argreductions.argmin.plain.stub
nanargmin = argreductions.argmin.nan.stub

mean = averaging.mean.plain.stub
nanmean = averaging.mean.nan.stub
std = averaging.std.plain.stub
nanstd = averaging.std.nan.stub
var = averaging.var.plain.stub
nanvar = averaging.var.nan.stub
skew = averaging.skew.plain.stub
nanskew = averaging.skew.nan.stub
kurt = averaging.kurt.plain.stub
nankurt = averaging.kurt.nan.stub

median = order.median.plain.stub
nanmedian = order.median.nan.stub
quantile = order.quantile.plain.stub
nanquantile = order.quantile.nan.stub
percentile = order.percentile.plain.stub
nanpercentile = order.percentile.nan.stub
trapezoid = integration.trapezoid.plain.stub
nantrapezoid = integration.trapezoid.nan.stub
sort = sorting.sort.plain.stub
nunique = distinct.nunique.plain.stub
nannunique = distinct.nunique.nan.stub
topk = sorting.topk.plain.stub
mode = distinct.mode.plain.stub

# the collecting function: a list of the arrays of the groups - numba cannot
# hold an object array, a list of arrays it can
array = collect.array.plain.stub

cumsum = cumulative.cumsum.plain.stub
nancumsum = cumulative.cumsum.nan.stub
cumprod = cumulative.cumprod.plain.stub
nancumprod = cumulative.cumprod.nan.stub
cummax = cumulative.cummax.plain.stub
nancummax = cumulative.cummax.nan.stub
cummin = cumulative.cummin.plain.stub
nancummin = cumulative.cummin.nan.stub


def __dir__() -> list[str]:
    """The names of the functions of the backend, among the module's own."""
    return sorted(globals())


__all__ = [
    "aggregate",
    "all",
    "allnan",
    "any",
    "anynan",
    "argmax",
    "argmin",
    "array",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "factorize",
    "first",
    "kurt",
    "last",
    "len",
    "max",
    "mean",
    "median",
    "min",
    "mode",
    "nanall",
    "nanany",
    "nanargmax",
    "nanargmin",
    "nancummax",
    "nancummin",
    "nancumprod",
    "nancumsum",
    "nanfirst",
    "nankurt",
    "nanlast",
    "nanlen",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nannunique",
    "nanpercentile",
    "nanprod",
    "nanquantile",
    "nanskew",
    "nanstd",
    "nansum",
    "nansumofsquares",
    "nantrapezoid",
    "nanvar",
    "nunique",
    "percentile",
    "prod",
    "quantile",
    "skew",
    "sort",
    "std",
    "step_count",
    "step_indices",
    "sum",
    "sumofsquares",
    "to_labels",
    "topk",
    "trapezoid",
    "unpack",
    "unpack_into",
    "var",
]
