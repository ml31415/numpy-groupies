"""The numbagg backend as a benchmark participant, imported with
``--numbagg`` in :mod:`numpy_groupies.benchmarks.generic` - numbagg is an
optional dependency (part of the dev extras), an ImportError on this module
means it is not installed."""

import numbagg
import numpy as np

from numpy_groupies.benchmarks._shared import has_nan, name_function

# numbagg compiles its grouped reductions to parallel-target gufuncs and
# decides under its own hood what to do with the threads of the machine: the
# target is chosen when the function is called, and the runtime splits the
# work over the threads where there is anything to split.  There is nothing
# to split on a one-dimensional input - the whole array is the core of the
# kernel - so the threads of the machine bring nothing, and the call runs
# where it runs.  The benchmark does not hold numbagg at one thread and does
# not measure it twice: that is a decision of numbagg, and a second column
# would only show the same numbers twice.
funcs = {
    "sum": numbagg.group_nansum,
    "prod": numbagg.group_nanprod,
    "sumofsquares": numbagg.group_nansum_of_squares,
    "len": numbagg.group_nancount,
    "all": numbagg.group_nanall,
    "any": numbagg.group_nanany,
    "min": numbagg.group_nanmin,
    "max": numbagg.group_nanmax,
    "mean": numbagg.group_nanmean,
    "std": numbagg.group_nanstd,
    "var": numbagg.group_nanvar,
    "first": numbagg.group_nanfirst,
    "last": numbagg.group_nanlast,
    "argmin": numbagg.group_nanargmin,
    "argmax": numbagg.group_nanargmax,
    "nansum": numbagg.group_nansum,
    "nanprod": numbagg.group_nanprod,
    "nansumofsquares": numbagg.group_nansum_of_squares,
    "nanlen": numbagg.group_nancount,
    "nanall": numbagg.group_nanall,
    "nanany": numbagg.group_nanany,
    "nanmin": numbagg.group_nanmin,
    "nanmax": numbagg.group_nanmax,
    "nanmean": numbagg.group_nanmean,
    "nanstd": numbagg.group_nanstd,
    "nanvar": numbagg.group_nanvar,
    "nanfirst": numbagg.group_nanfirst,
    "nanlast": numbagg.group_nanlast,
    "nanargmin": numbagg.group_nanargmin,
    "nanargmax": numbagg.group_nanargmax,
}
ddof_funcs = frozenset(("std", "var", "nanstd", "nanvar"))


def aggregate(group_idx, a, func="sum", ddof=0):
    """numbagg grouped reductions as a benchmark participant.

    numbagg 0.9 ships nan-guarded grouped reductions only, so a plain function
    runs through its nan twin - which answers what the plain function of this
    package answers as long as the values hold no nan.  Whether they do is
    asked of every plain call, and belongs to its time: with a nan in the
    values numbagg has no counterpart, and the call raises NotImplementedError
    like every operation numbagg does not have - reported as "----".
    ``ddof`` defaults to 0 like in the rest of this package (numbagg's own
    default is 1).  numbagg finds the number of the groups itself.

    The threads of the machine are numbagg's own business: it compiles its
    grouped reductions to parallel targets and uses the pool where there is
    anything to split - and on a one-dimensional input there is nothing,
    the whole array being the core of the kernel.  The benchmark does not
    hold it at one thread and does not measure it a second time.
    """
    name = name_function(func)
    if name in ("anynan", "allnan"):
        # the truth of the flags of the nans, which hold no nan themselves
        flags = np.isnan(a)
        return (numbagg.group_nanany if name == "anynan" else numbagg.group_nanall)(flags, group_idx).astype(bool)
    if name == "nanall":
        # no truth of a group of nans alone: numbagg answers the truth of
        # nothing for it, and counts what there is
        return (numbagg.group_nanall(a, group_idx) != 0) & (numbagg.group_nancount(a, group_idx) > 0)
    if name in ("nanargmin", "nanargmax"):
        # a group of nans alone has no position: a nan to numbagg, the fill
        # value to the package
        positions = funcs[name](a, group_idx)
        return np.where(np.isnan(positions), -1, positions).astype(np.int64)
    fn = funcs.get(name)
    if fn is None:
        raise NotImplementedError(f"numbagg has no grouped '{name}'")
    if not name.startswith("nan") and has_nan(a):
        raise NotImplementedError(f"numbagg has no grouped '{name}' that answers a nan with the nan")
    if name in ddof_funcs:
        return fn(a, group_idx, ddof=ddof)
    return fn(a, group_idx)
