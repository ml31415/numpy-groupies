"""Tests for the names of the modules of the implementations.

The modules of the implementations are called ``npg_numpy``, ``npg_numba``
and ``npg_purepy``; the names they had before are still there and reach the
same implementations.
"""

import importlib

import pytest

import numpy_groupies


def test_modules_of_implementations_carry_their_new_names():
    """The modules of the implementations are the ones of the new names."""
    assert numpy_groupies.npg_numpy.__name__ == "numpy_groupies.npg_numpy"
    assert numpy_groupies.npg_numba.__name__ == "numpy_groupies.npg_numba"
    assert numpy_groupies.npg_purepy.__name__ == "numpy_groupies.npg_purepy"


@pytest.mark.parametrize(
    ("old", "new", "name"),
    [
        ("aggregate_numpy", "npg_numpy", "mean"),
        ("aggregate_purepy", "npg_purepy", "aggregate"),
        ("aggregate_numba", "npg_numba", "mean"),
    ],
)
def test_old_names_of_modules_reach_implementations(old, new, name):
    """The old names and paths of the modules are the modules of the
    implementations: they are in sys.modules under their old names, so that
    the path of an import stays."""
    module = importlib.import_module(f"numpy_groupies.{old}")
    assert getattr(numpy_groupies, old) is module
    assert getattr(module, name) is getattr(getattr(numpy_groupies, new), name)
