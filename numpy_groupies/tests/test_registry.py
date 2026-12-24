"""The names, the aliases and the registry of the package; ``registry`` imports no numpy,
as pure python loads it before numpy is known to be there.
"""

import ast
import inspect
import re
from dataclasses import dataclass
from typing import get_args

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import functions, validation
from numpy_groupies.npg_numpy.dispatching import aliasing
from numpy_groupies.registry import (
    FuncName,
    Registry,
    Resolved,
    aliasing_py,
    build_dispatch,
    custom_callable,
    funcs_no_separate_nan,
    function_names,
    get_numpy_aliasing,
    resolve_name,
)
from numpy_groupies.tests.helpers import (
    assert_same_result,
    deselect_when,
    impl_name,
)
from numpy_groupies.validation import FUNC_NOT_A_FUNCTION


def test_names_of_literal_type_are_names_of_alias_table():
    """The literal type of the func parameter names exactly the names of the alias table."""
    names = set(get_args(FuncName))
    assert names == {name for name in aliasing if isinstance(name, str)}
    # the table without the numpy functions names the same functions
    assert names == {name for name in aliasing_py if isinstance(name, str)}


def test_build_dispatch_resolves_every_alias():
    """Every alias of every known function is a key of the fused table, holding the name and the operation."""
    op_dict = {"sum": sum, "min": min}
    aliasing = {"sum": "sum", "add": "sum", "min": "min", "amin": "min"}

    dispatch = build_dispatch(op_dict, aliasing)

    assert set(dispatch) == set(aliasing)
    assert dispatch["add"] == Resolved("sum", sum, None)
    assert dispatch["amin"] == Resolved("min", min, None)


def test_name_is_resolved_without_asking_func_for_hash():
    """A func that cannot be a key names no function - and is not looked up to find

    that out.  ``resolve_name`` asks the type first, so the lookup that could not
    be made is never the thing that appears to have failed.
    """
    assert resolve_name([np.sum]) is None
    assert resolve_name({"func": "sum"}) is None
    assert resolve_name("amin") == "min"
    assert resolve_name(np.amin) is None  # the names-only table holds no objects
    assert resolve_name(np.amin, aliasing) == "min"


def test_func_neither_name_nor_callable_is_reported():
    for func in (42, [1, 2], {"a": 1}, np.array([1.0])):
        with pytest.raises(ValueError, match=re.escape(FUNC_NOT_A_FUNCTION.format(func=func))):
            custom_callable(func)


def _registry():
    """A registry with two known functions and a factory for the caller's own."""
    op_dict = {"sum": sum, "min": min}
    aliasing = {"sum": "sum", "add": "sum", "min": "min"}

    def custom(func):
        # the factories of the backends tell a func that named nothing from
        # one that can be run
        callable_ = custom_callable(func)
        return Resolved(callable_, callable_)

    return Registry(op_dict, aliasing, custom)


def test_registry_looks_up_both_kinds_of_func_at_once():
    """A known function and a callable of the caller come out of one lookup."""
    registry = _registry()

    funcname, impl, temporal_op = registry["add"]
    assert (funcname, impl) == ("sum", sum)
    assert temporal_op is None

    # a callable of the caller's own: the factory makes it the operation
    def my_func(values):
        return sum(values)

    funcname, impl, temporal_op = registry[my_func]
    assert funcname is my_func
    assert impl is my_func
    assert temporal_op is None


def test_registry_looks_up_unhashable_func():
    """A func that is no key (``__eq__`` without ``__hash__``) is answered as a callable."""

    @dataclass
    class Callable:
        def __call__(self, values):
            return sum(values)

    registry = _registry()
    func = Callable()
    with pytest.raises(TypeError):
        registry[func]
    funcname, impl, temporal_op = registry.custom(func)
    assert funcname is func
    assert impl is func
    assert temporal_op is None


def test_functions_holding_none_match_registry():
    """``validation`` and the registry agree that ``array`` alone is filled with None."""

    assert validation.NONE_RESULT_FUNCTIONS == frozenset({"array"})
    assert frozenset(functions.default_fill_values) - validation.NONE_RESULT_FUNCTIONS


def test_every_function_of_package_is_declared_for_type_checker():
    """The entry points built at run time are the names declared for the type checker."""
    tree = ast.parse(inspect.getsource(npg))
    declared = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and isinstance(node.annotation, ast.Name)
        and node.annotation.id == "EntryPoint"
    }

    assert declared == set(function_names())


def test_package_carries_every_function_of_registry(impl):
    """Every function of the registry, nan variants included, is a name of the package and of every backend."""

    for name in function_names():
        assert hasattr(npg, name), f"the package has no {name}"
        assert hasattr(impl, name), f"the {impl_name(impl)} backend has no {name}"


@pytest.mark.parametrize("name", sorted(function_names()))
def test_entry_point_of_package_matches_function(name):
    """``npg.mean(group_idx, a)`` is ``npg.aggregate(group_idx, a, func="mean")``."""

    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    actual = getattr(npg, name)(group_idx, a, size=2)
    desired = npg.aggregate(group_idx, a, func=name, size=2)
    assert_same_result(actual, desired, name)


# the arguments a function has of its own - they have to reach the function
# through the entry point of the package
_ENTRY_POINT_ARGUMENTS = [
    ("var", {"ddof": 1}),
    ("std", {"ddof": 1}),
    ("quantile", {"q": 0.25, "method": "lower"}),
    ("percentile", {"q": 25.0}),
    ("trapezoid", {"dx": 2.0}),
    ("sort", {"reverse": True}),
    ("topk", {"k": 2, "largest": False}),
]


@pytest.mark.parametrize(("name", "kwargs"), _ENTRY_POINT_ARGUMENTS)
def test_entry_point_passes_arguments_of_function(name, kwargs):
    """The arguments of the function reach it through the entry point.

    The entry point of the package takes the arguments of its function - the
    ``ddof`` of the variance, the ``q`` of the quantile - and hands them on.
    """

    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    actual = getattr(npg, name)(group_idx, a, size=2, **kwargs)
    desired = npg.aggregate(group_idx, a, func=name, size=2, **kwargs)
    assert_same_result(actual, desired, name)


@deselect_when(lambda name, prefix: prefix and name in funcs_no_separate_nan, reason="the function has no nan variant")
@pytest.mark.parametrize(("name", "kwargs"), _ENTRY_POINT_ARGUMENTS)
@pytest.mark.parametrize("prefix", ["", "nan"])
def test_entry_point_signature_names_arguments_of_function(name, kwargs, prefix):
    """The signature of the entry point names the arguments of its function,
    the one of the nan variant as well - the help of it is read off there."""
    parameters = inspect.signature(getattr(npg, prefix + name)).parameters
    assert set(kwargs) <= set(parameters)
    assert "func" not in parameters


# every key of the table: the names, the functions of numpy and the builtins -
# taken of the table, not told by their module, which numpy names differently
# from version to version
_NUMPY_FUNCTIONS = get_numpy_aliasing(np)
_ALIASES = sorted(alias for alias in aliasing if isinstance(alias, str)) + sorted(
    (alias for alias in aliasing if not isinstance(alias, str)),
    key=lambda alias: (alias in _NUMPY_FUNCTIONS, alias.__name__),
)


@pytest.mark.parametrize(
    "alias",
    _ALIASES,
    ids=[
        alias if isinstance(alias, str) else f"{'np.' if alias in _NUMPY_FUNCTIONS else ''}{alias.__name__}"
        for alias in _ALIASES
    ],
)
def test_every_alias_matches_named_function(impl, alias):
    """Every alias (numpy's names, numpy's functions, the builtins) answers like the function it names."""
    canonical = aliasing[alias]
    group_idx = np.array([0, 0, 1, 1, 1])
    a = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    actual = impl.aggregate(group_idx, a, func=alias, size=2)
    desired = impl.aggregate(group_idx, a, func=canonical, size=2)
    assert_same_result(actual, desired, canonical)
