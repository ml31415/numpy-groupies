"""The callable of the caller in the numba backend: its compiled loop is built once."""

import numpy as np

from numpy_groupies import npg_numba
from numpy_groupies.npg_numba import dispatching


def test_numba_callable_cache_construction(monkeypatch):
    group_idx = np.array([0, 1, 1, 2])
    a = np.arange(4.0)
    func = lambda x: np.sum(x)

    constructed = []
    orig_build = dispatching.build_generic_aggregate

    def counting(func):
        constructed.append(func)
        return orig_build(func)

    monkeypatch.setattr(dispatching, "build_generic_aggregate", counting)

    for _ in range(3):
        npg_numba.aggregate(group_idx, a, func=func)

    # the loop is built once and reused - the cache of the implementation is
    # bounded and holds it
    assert len(constructed) == 1
