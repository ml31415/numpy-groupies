"""The numbagg backend as a benchmark participant, imported with
``--numbagg`` in :mod:`numpy_groupies.benchmarks.generic` - numbagg is an
optional dependency (part of the dev extras), an ImportError on this module
means it is not installed."""

import numbagg
import numpy as np

from numpy_groupies.benchmarks._shared import name_function

# numbagg compiles its grouped reductions to parallel-target gufuncs and
# decides under its own hood what to do with the threads of the machine: the
# target is chosen when the function is called, and the runtime splits the
# work over the threads where there is anything to split.  There is nothing
# to split on a one-dimensional input - the whole array is the core of the
# kernel - so the threads of the machine bring nothing, and the call runs
# where it runs.  The benchmark does not hold numbagg at one thread and does
# not measure it twice: that is a decision of numbagg, and a second column
# would only show the same numbers twice.
#
# numbagg 0.9 ships nan-guarded grouped reductions only: every one of them
# leaves the nans out, which is the ``nan...`` function of this package and
# not the plain one - that one answers a group that holds a nan with the nan.
# So the nan functions are the column of numbagg, and the plain ones are
# there only where numbagg answers them on values that hold no nan by their
# making (see ``aggregate``).
funcs = {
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
ddof_funcs = frozenset(("nanstd", "nanvar"))


def aggregate(group_idx, a, func="sum", ddof=0):
    """numbagg grouped reductions as a benchmark participant.

    The ``nan...`` functions are the reductions of numbagg.  A plain function
    is answered where numbagg has the means for the answer of this package:
    the truth of the values and the flags of the nans hold no nan, and
    neither do the labels, whose count is the number of the rows of a group.
    The other plain functions have no counterpart - a sum that answers a nan
    with the nan is none numbagg has - and raise NotImplementedError like
    every operation numbagg does not have, reported as "----".  ``ddof``
    defaults to 0 like in the rest of this package (numbagg's own default is
    1).  numbagg finds the number of the groups itself.

    The threads of the machine are numbagg's own business: it compiles its
    grouped reductions to parallel targets and uses the pool where there is
    anything to split - and on a one-dimensional input there is nothing,
    the whole array being the core of the kernel.  The benchmark does not
    hold it at one thread and does not measure it a second time.
    """
    name = name_function(func)
    if name in ("anynan", "allnan"):
        # the truth of the flags of the nans
        flags = np.isnan(a)
        return (numbagg.group_nanany if name == "anynan" else numbagg.group_nanall)(flags, group_idx).astype(bool)
    if name in ("any", "all"):
        # the truth of the values: a nan is no zero, so it is true
        truth = a != 0
        return (numbagg.group_nanany if name == "any" else numbagg.group_nanall)(truth, group_idx).astype(bool)
    if name == "len":
        # the rows of a group: the count of its labels, of which none is a nan
        return numbagg.group_nancount(group_idx, group_idx)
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
    if name in ddof_funcs:
        return fn(a, group_idx, ddof=ddof)
    return fn(a, group_idx)
