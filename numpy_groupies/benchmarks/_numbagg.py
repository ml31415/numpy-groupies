"""numbagg as a participant of the benchmark (``--numbagg``); an ImportError
means numbagg is not installed."""

import numbagg
import numpy as np

from numpy_groupies.benchmarks._shared import NO_POSITION, name_function, refuse_temporal

# numbagg has nan-guarded reductions only: the ``nan...`` functions.  Its
# threads have nothing to split on flat input, so it is measured once.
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
    """numbagg as a participant: the ``nan...`` functions, and of the plain
    ones ``len``, ``all``, ``any``, ``allnan`` and ``anynan``, whose answer
    holds no nan; other functions raise NotImplementedError.  ``ddof``
    defaults to 0 (numbagg: 1).
    """
    refuse_temporal(a)
    name = name_function(func)
    if name in ("anynan", "allnan"):
        flags = np.isnan(a)
        return (numbagg.group_nanany if name == "anynan" else numbagg.group_nanall)(flags, group_idx).astype(bool)
    if name in ("any", "all"):
        # a nan is true
        truth = a != 0
        return (numbagg.group_nanany if name == "any" else numbagg.group_nanall)(truth, group_idx).astype(bool)
    if name == "len":
        # the count of the labels, none of which is a nan
        return numbagg.group_nancount(group_idx, group_idx)
    if name == "nanall":
        # a group of nans alone is not true
        return (numbagg.group_nanall(a, group_idx) != 0) & (numbagg.group_nancount(a, group_idx) > 0)
    if name in ("nanargmin", "nanargmax"):
        # a group of nans alone: a nan to numbagg, the fill to the package
        positions = funcs[name](a, group_idx)
        return np.where(np.isnan(positions), NO_POSITION, positions).astype(np.int64)
    fn = funcs.get(name)
    if fn is None:
        raise NotImplementedError(f"numbagg has no grouped '{name}'")
    if name in ddof_funcs:
        return fn(a, group_idx, ddof=ddof)
    return fn(a, group_idx)
