"""The numba implementation of aggregate: compiled per-dtype kernels behind
one dispatch, with ``out=`` support and caching for custom callables.
``dispatch`` is the table of that dispatch, as in every backend: every name of
a function and its aliases, with the operation of this backend behind it.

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
the median and the quantiles answer on the ticks, the mean exact, cut
towards zero like numpy.  What numpy refuses for a datetime64 alone - its sum and its
median - the kernels refuse as well, like ``aggregate()``.
"""

from numpy_groupies.cache import sweep_old_revisions_once, sweep_unused_daily
from numpy_groupies.npg_numba.api import aggregate
from numpy_groupies.npg_numba.dispatching import dispatch as dispatch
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
# within a revision, the compiles of an identity that is used no more - a numba
# setting, a minor version of numpy, a state of the helpers - are removed a week
# after their last use, once a day
sweep_unused_daily(cache_revision())


# ---------------------------------------------------------------------------
# the kernels - one stub per function of the package: the python entry of
# the compiled driver and the name jitted code calls.  Their names shadow
# the builtins 'len', 'sum', 'min', 'all' and 'any' for this whole module -
# the one place of the package where 'sum' is not the builtin.

sum = reductions.sum_k.plain.stub
nansum = reductions.sum_k.nan.stub
prod = reductions.prod_k.plain.stub
nanprod = reductions.prod_k.nan.stub
len = reductions.len_k.plain.stub
nanlen = reductions.len_k.nan.stub
all = reductions.all_k.plain.stub
nanall = reductions.all_k.nan.stub
any = reductions.any_k.plain.stub
nanany = reductions.any_k.nan.stub
last = reductions.last_k.plain.stub
nanlast = reductions.last_k.nan.stub
first = reductions.first_k.plain.stub
nanfirst = reductions.first_k.nan.stub
allnan = reductions.allnan_k.plain.stub
anynan = reductions.anynan_k.plain.stub
min = reductions.min_k.plain.stub
nanmin = reductions.min_k.nan.stub
max = reductions.max_k.plain.stub
nanmax = reductions.max_k.nan.stub
sumofsquares = reductions.sumofsquares_k.plain.stub
nansumofsquares = reductions.sumofsquares_k.nan.stub

argmax = argreductions.argmax_k.plain.stub
nanargmax = argreductions.argmax_k.nan.stub
argmin = argreductions.argmin_k.plain.stub
nanargmin = argreductions.argmin_k.nan.stub

mean = averaging.mean_k.plain.stub
nanmean = averaging.mean_k.nan.stub
std = averaging.std_k.plain.stub
nanstd = averaging.std_k.nan.stub
var = averaging.var_k.plain.stub
nanvar = averaging.var_k.nan.stub
skew = averaging.skew_k.plain.stub
nanskew = averaging.skew_k.nan.stub
kurt = averaging.kurt_k.plain.stub
nankurt = averaging.kurt_k.nan.stub

median = order.median_k.plain.stub
nanmedian = order.median_k.nan.stub
quantile = order.quantile_k.plain.stub
nanquantile = order.quantile_k.nan.stub
percentile = order.percentile_k.plain.stub
nanpercentile = order.percentile_k.nan.stub
trapezoid = integration.trapezoid_k.plain.stub
nantrapezoid = integration.trapezoid_k.nan.stub
sort = sorting.sort_k.plain.stub
nunique = distinct.nunique_k.plain.stub
nannunique = distinct.nunique_k.nan.stub
topk = sorting.topk_k.plain.stub
mode = distinct.mode_k.plain.stub

# the collecting function: a list of the arrays of the groups - numba cannot
# hold an object array, a list of arrays it can
array = collect.array_k.plain.stub

cumsum = cumulative.cumsum_k.plain.stub
nancumsum = cumulative.cumsum_k.nan.stub
cumprod = cumulative.cumprod_k.plain.stub
nancumprod = cumulative.cumprod_k.nan.stub
cummax = cumulative.cummax_k.plain.stub
nancummax = cumulative.cummax_k.nan.stub
cummin = cumulative.cummin_k.plain.stub
nancummin = cumulative.cummin_k.nan.stub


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
