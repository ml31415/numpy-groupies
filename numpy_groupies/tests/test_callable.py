"""The callable of the caller in the numba backend: its indices are checked, and
its compiled loop is built once.
"""

import re

import numpy as np
import pytest

from numpy_groupies import npg_numba
from numpy_groupies.npg_numba import aggregate, dispatching
from numpy_groupies.validation import NEGATIVE_INDICES, TOO_LARGE_FOR_SIZE


def test_custom_callable_checks_indices():
    """The custom callable groups the values with the counting sort, which
    checks the group indices on the way."""
    a = np.arange(4.0)
    with pytest.raises(ValueError, match=NEGATIVE_INDICES):
        aggregate(np.array([0, -1, 0, 1]), a, func=np.sum)
    with pytest.raises(ValueError, match=re.escape(TOO_LARGE_FOR_SIZE.format(size=1))):
        aggregate(np.array([0, 1, 0, 1]), a, func=np.sum, size=1)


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

    # the loop is built once and reused - the cache of the backend is bounded
    # and holds it (dict.setdefault used to build it on every call)
    assert len(constructed) == 1
