"""The layout of the package: the names of its modules and the tables its
backends are put together from."""

import importlib
import pkgutil
from types import ModuleType, SimpleNamespace

import pytest

import numpy_groupies as npg
from numpy_groupies.registry import function_names, merge_tables

BACKENDS = [name for name in ("npg_purepy", "npg_numpy", "npg_numba") if getattr(npg, name) is not None]


def collect_packages():
    """Every package of the distribution but the tests and the benchmarks."""
    packages = [npg]
    for info in pkgutil.walk_packages(npg.__path__, "numpy_groupies."):
        if info.ispkg and not info.name.startswith(("numpy_groupies.tests", "numpy_groupies.benchmarks")):
            packages.append(importlib.import_module(info.name))
    return packages


@pytest.mark.parametrize("package", collect_packages(), ids=lambda package: package.__name__)
def test_module_shadows_no_name_of_package(package):
    """A module named like a function of its package is the module or the
    function, whichever was bound last."""
    exported = set(function_names()) | set(getattr(package, "__all__", ()))
    for info in pkgutil.iter_modules(package.__path__):
        if info.name in ("pandas_flavor", "polars_flavor") or info.name.startswith("_"):
            # the adapters import a library that need not be there
            continue
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        assert info.name not in exported, info.name
        assert isinstance(getattr(package, info.name), ModuleType), info.name
        assert getattr(package, info.name) is module, info.name


@pytest.mark.parametrize("backend", [name for name in BACKENDS if name != "npg_purepy"])
def test_families_name_functions_of_package(backend):
    """The table of a backend is the tables of its families: every name in it
    is a function of the package, and the numba backend has all of them."""
    dispatching = importlib.import_module(f"numpy_groupies.{backend}.dispatching")
    names = set(dispatching._op_dict)
    assert names <= set(function_names())
    if backend == "npg_numba":
        assert names == set(function_names())


def test_merge_tables_refuses_name_twice():
    first = SimpleNamespace(__name__="first", OPS={"sum": 1, "prod": 2})
    second = SimpleNamespace(__name__="second", OPS={"sum": 3})
    assert merge_tables([first], "OPS") == {"sum": 1, "prod": 2}
    with pytest.raises(ValueError, match="'sum' is registered twice, the second time in second"):
        merge_tables([first, second], "OPS")
