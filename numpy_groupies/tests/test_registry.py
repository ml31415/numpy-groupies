"""The names, the aliases and the registry of the package; ``registry`` imports no numpy,
as pure python loads it before numpy is known to be there.
"""

import ast
import inspect
import re
import types
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import functions, validation
from numpy_groupies.driver import aliasing
from numpy_groupies.npg_numba import aggregate, dispatch
from numpy_groupies.npg_numpy.dispatching import _op_dict
from numpy_groupies.registry import (
    FuncName,
    Registry,
    Resolved,
    aliasing_py,
    build_dispatch,
    custom_callable,
    funcs_common,
    funcs_no_separate_nan,
    function_names,
    get_numpy_aliasing,
    resolve_name,
)
from numpy_groupies.tests.helpers import (
    assert_same_result,
    deselect_when,
    impl_name,
    is_function_available,
)
from numpy_groupies.validation import FUNC_NOT_A_FUNCTION


def test_names_of_literal_type_are_names_of_alias_table():
    """The literal type of the func parameter names exactly the names of the alias table."""
    names = set(get_args(FuncName))
    assert names == {name for name in aliasing if isinstance(name, str)}
    # the table without the numpy functions names the same functions
    assert names == {name for name in aliasing_py if isinstance(name, str)}


def test_build_dispatch_resolves_every_alias():
    """Every alias of every known function is a key of the fused table, one without an
    implementation as well, holding the name and no operation.
    """
    op_dict = {"sum": sum, "min": min}
    aliasing = {"sum": "sum", "add": "sum", "min": "min", "amin": "min", "nansum": "nansum"}

    dispatch = build_dispatch(op_dict, aliasing)

    assert set(dispatch) == set(aliasing)
    assert dispatch["add"] == Resolved("sum", sum, None)
    assert dispatch["amin"] == Resolved("min", min, None)
    assert dispatch["nansum"] == Resolved("nansum", None, None)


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
    aliasing = {"sum": "sum", "add": "sum", "min": "min", "nansum": "nansum"}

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
    # a function the backend does not implement is a key of the table too
    assert registry["nansum"] == Resolved("nansum", None, None)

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


def test_func_named_nothing_is_reported_by_factory():
    """The factory of the backend tells a func that named nothing from one that can be run."""
    registry = _registry()
    with pytest.raises(ValueError, match=re.escape(FUNC_NOT_A_FUNCTION.format(func=42))):
        registry[42]


def test_functions_holding_none_match_registry():
    """``validation`` and the registry agree that ``array`` alone is filled with None."""

    assert validation.NONE_RESULT_FUNCTIONS == frozenset({"array"})
    assert frozenset(functions.default_fill_values) - validation.NONE_RESULT_FUNCTIONS


def _the_support_matrix_of_the_docs():
    """The columns and the rows of the table of functions of ``docs/functions.md``."""
    docs = Path(__file__).parents[2] / "docs" / "functions.md"
    if not docs.exists():  # pragma: no cover - the docs are not in the wheel
        pytest.skip("the docs are not there")
    columns = []
    rows = []
    for line in docs.read_text().splitlines():
        # the first cell names one function or several, each in backticks;
        # the rows of the nan-variants and of the custom callables name no
        # function of their own, and their marks carry a footnote
        match = re.match(r"\|\s*(`[^|]+`)\s*\|\s*(x|-)\s*\|\s*(x|-)\s*\|\s*(x|-)\s*\|", line)
        if match is None:
            if not columns:
                # the head of the table names the backends in its columns
                head = re.match(r"\|\s*Function\s*\|(.+)\|", line)
                if head and "numba" in head.group(1):
                    columns = [name.strip() for name in head.group(1).split("|")]
            continue
        names, numpy, numba, purepy = match.groups()
        rows.append((tuple(n.strip().strip("`") for n in names.split(",")), numpy, numba, purepy))
    assert rows, "the table of the supported functions is not in the docs"
    return columns, rows


def _check_support_matrix_against_backend(impl, columns, rows):
    """Every function of the rows of the table is supported by the backend
    exactly where the column of the backend marks it."""
    # the columns of the table name the backends
    columns_of_the_backends = {"numpy": "numpy", "numba": "numba", "purepy": "pure python"}
    name_of_the_backend = impl_name(impl)
    column = columns.index(columns_of_the_backends[name_of_the_backend])

    for names, *marks in rows:
        for name in names:
            available = is_function_available(impl, name)
            assert available == (marks[column] == "x"), f"{name} and the {name_of_the_backend} backend"


def _compose_stub_backend(impl, without):
    """A stub of the backend: its name, and a dispatch table that holds the
    operations of the backend but the ones of ``without`` - those it holds
    without an operation, the way a backend marks a function it lacks."""
    table = impl.dispatch
    op_dict = {name: table[name].op for name in function_names() if name not in without}
    # the aliases of the backend's own table, the numpy functions for numpy and numba only
    aliasing_of_backend = {alias: resolved.funcname for alias, resolved in table.items()}
    return types.SimpleNamespace(
        __name__=f"npg_{impl_name(impl)}", dispatch=Registry(op_dict, aliasing_of_backend, table.custom)
    )


def test_support_matrix_of_docs_agrees_with_backends(impl):
    """The table of the docs marks exactly the functions every backend answers."""
    columns, rows = _the_support_matrix_of_the_docs()
    # every function of the package has its row, so none of them is left unchecked
    assert {name for names, *_ in rows for name in names} == set(funcs_common)
    _check_support_matrix_against_backend(impl, columns, rows)


# the two ways the table of the docs and a backend disagree
_BACKEND_LACKS, _DOCS_LACK = "function missing from the backend", "docs mark the function unsupported"


@pytest.mark.parametrize("disagreement", [_BACKEND_LACKS, _DOCS_LACK])
def test_support_matrix_check_fails_where_docs_and_backend_disagree(impl, disagreement):
    """The check of the table of the docs reads the dispatch table of the
    backend: it fails for a backend that lacks a function the docs mark, and
    for docs that do not mark a function the backend has."""
    columns, rows = _the_support_matrix_of_the_docs()
    # the row of the sum, which every backend has
    names, *marks = next(row for row in rows if "sum" in row[0])
    if disagreement == _BACKEND_LACKS:
        impl = _compose_stub_backend(impl, without={"sum"})
    else:
        rows = [(names, *["-"] * len(marks)) if row[0] == names else row for row in rows]
    with pytest.raises(AssertionError, match="^sum and the"):
        _check_support_matrix_against_backend(impl, columns, rows)


def test_is_function_available_reads_dispatch_table(impl):
    """``is_function_available`` reads the dispatch table; a callable or an unknown name is never missing."""
    assert all(is_function_available(impl, name) for name in function_names())
    assert is_function_available(impl, "nonexistent")
    assert is_function_available(impl, lambda values: values[0])


@pytest.mark.parametrize("missing", ["sum", "nanmean", "cummax", "topk"])
def test_is_function_available_returns_false_for_function_backend_lacks(impl, missing):
    """A stub of the backend that lacks one function lacks that one and no
    other: the table holds it without an operation."""
    stub = _compose_stub_backend(impl, without={missing})
    assert {name for name in function_names() if not is_function_available(stub, name)} == {missing}


def test_list_of_functions_names_every_function_of_package():
    """``funcs_common`` and its nan variants name every function of the package."""

    names = set(funcs_common)
    for name in _op_dict:
        assert name in names or name.removeprefix("nan") in names, name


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
        assert hasattr(impl._module, name), f"the {impl_name(impl)} backend has no {name}"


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


def test_every_known_function_is_implemented():
    """The numba dispatch table holds an operation for every function it knows."""
    missing = sorted({resolved.funcname for resolved in dispatch.values() if resolved.op is None})
    assert missing == []


def test_func_named_nothing():
    """A func that is no key of the dispatch table at all.

    It is neither a function anybody knows nor a callable of the caller's own,
    so it says so - the error of a callable is a different one.
    """
    group_idx = np.array([0, 0, 1, 1])
    a = np.array([1.0, 3.0, 7.0, 2.0])
    with pytest.raises(ValueError, match=re.escape(FUNC_NOT_A_FUNCTION.format(func="no_such_function"))):
        aggregate(group_idx, a, func="no_such_function", size=2)
