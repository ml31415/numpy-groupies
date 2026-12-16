"""Shared helpers for the test suite: the backend registry and the ``impl``
fixture proxy.

Backends signal missing functionality with ``NotImplementedError``. The
``_BackendProxy`` translates that into ``pytest.skip`` at runtime, so a module
running over every backend needs no bookkeeping for the functions one of them
lacks.  What is left of the predicates answers a question inside a test -
whether this backend computes with python numbers - and nothing more: a result
that deviates from the group loop is measured like any other result, never
filtered out of the collection.
"""

from functools import wraps

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref, reference_names
from numpy_groupies.registry import (
    funcs_collecting,
    function_names,
)


def impl_name(impl):
    """Short backend name ("purepy", "numpy", ...) for a backend module
    or its ``_BackendProxy``.

    The name of the module of a backend carries the name of the backend:
    ``npg_purepy`` is the pure python one, ``npg_numpy`` the numpy one.
    """
    if isinstance(impl, _BackendProxy):
        return impl._name
    return impl.__name__.rsplit(".", 1)[-1].removeprefix("npg_")


def compose_import_blocker(*packages: str) -> str:
    """The source of a ``sitecustomize.py`` that makes the packages unimportable.

    A test that asks what the package does without one of its optional
    packages starts a process of its own with this module on its path: the
    package was imported long ago in the process of the tests.
    """
    return (
        "import sys\n\n\n"
        "class _BlockImports:\n"
        f"    blocked = {packages!r}\n\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in self.blocked:\n"
        "            raise ImportError(f'{name} is blocked for this test')\n"
        "        return None\n\n\n"
        "sys.meta_path.insert(0, _BlockImports())\n"
    )


def write_protect(*arrays):
    """Write protect the arrays a fixture shares between tests, and hand them back.

    A test that writes into one of them fails at that place rather than in
    whatever test reads the data next.
    """
    for array in arrays:
        array.setflags(write=False)
    return arrays


def random_group_idx(rng, size, n_groups):
    """Random group labels in ``[0, n_groups)`` with the given shape.

    Pass the ``rng`` fixture as generator.
    """
    return rng.integers(0, n_groups, size=size)


def random_values(rng, size):
    """Random normally distributed float values with the given shape.

    Pass the ``rng`` fixture as generator.
    """
    return rng.standard_normal(size)


def is_function_available(impl, func):
    """False only for a function of the package the backend has no operation for.

    The dispatch table of the backend answers it - the one it hands out as
    ``dispatch``, as the stub backend of a test does; the answer is a lookup
    and nothing else - asking the backend to run the function would make the
    numba backend compile a kernel per function in every worker of the
    parallel run, which is where the minutes of a cold run went.  The table
    holds every name of the package, the ones the backend lacks without an
    operation.  A callable of the caller, and a name that is no function of
    the package at all, are not the backend's to lack: a test that passes such
    a name asks for its refusal, and is not deselected.  Accepts a backend
    module or its ``_BackendProxy``, and a function name or callable.
    """
    table = impl.dispatch
    try:
        # a get, not a subscript: the subscript resolves every func the table
        # does not hold as a callable of the caller
        resolved = table.get(func)
    except TypeError:
        # a func that cannot be a key of a dict is the caller's own
        return True
    return resolved is None or resolved.op is not None


def _wrap_notimplemented_skip(impl, name=None):
    """Backends raise ``NotImplementedError`` for missing functionality.
    Translate that into ``pytest.skip`` instead of a test error."""

    @wraps(impl)
    def try_skip(*args, **kwargs):
        try:
            return impl(*args, **kwargs)
        except NotImplementedError:
            pytest.skip("Functionality not implemented")

    if name:
        try_skip.__name__ = name
    return try_skip


class _BackendProxy:
    """Proxy around a backend module.

    - ``aggregate`` is wrapped so that ``NotImplementedError`` becomes a
      ``pytest.skip``.
    - every other attribute is forwarded to the module; a missing attribute
      (e.g. ``step_count`` on backends that do not provide it) also becomes
      a ``pytest.skip``.
    """

    def __init__(self, module):
        self._module = module
        self._name = module.__name__.rsplit(".", 1)[-1].removeprefix("npg_")
        self.aggregate = _wrap_notimplemented_skip(module.aggregate, f"aggregate_{self._name}")

    @property
    def dispatch(self):
        """The dispatch table of the backend under test."""
        return self._module.dispatch

    def __getattr__(self, name):
        if name.startswith("_"):
            # keep dunder/private probes (copy, pickle, introspection) honest
            raise AttributeError(name)
        try:
            return getattr(self._module, name)
        except AttributeError:
            pytest.skip(f"{self._name} backend does not provide {name!r}")


# The functions the sweeps of the suite ask for: every function the package
# knows whose value the group loop of the reference computes as well.  The
# list is derived from the registry of the package, so a function that is
# added there is asked for from the start.
func_list = tuple(name for name in function_names() if name in set(reference_names()))


def assert_result_dtype(impl, actual, dtype):
    """The dtype of the answer of a backend, where the call asked for none.

    The pure python implementation derives no dtype of its own - the python
    numbers of the values are its answer - so the dtype is asked of the
    backends that have one.  The question is asked in one place, so that the
    tests over the complex values do not answer it again and again.
    """
    if not is_purepy(impl):
        assert np.asarray(actual).dtype == np.dtype(dtype)


# the python number of every kind of number a dtype names - written down
# here on purpose, not imported from the backend it measures
PYTHON_TYPE_OF_KIND = {"b": bool, "i": int, "u": int, "f": float, "c": complex}


def assert_requested_dtype(impl, actual, dtype):
    """The answer of a backend in the dtype the call asked for: an array of
    that dtype, or the python numbers of its kind from the pure python
    implementation, which answers in the kind of a dtype and not its width
    (#276) - and hands out the strings of the values as they are."""
    if is_purepy(impl):
        python_type = PYTHON_TYPE_OF_KIND.get(np.dtype(dtype).kind)
        if python_type is not None:
            assert [type(value) for value in actual] == [python_type] * len(actual), actual
    else:
        assert np.asarray(actual).dtype == np.dtype(dtype)


def assert_same_result(actual, desired, func, rtol=10**-10, atol=0.0):
    """Compare the results of two backends, whatever the function returns.

    The collecting functions hand out a sequence per group, the others one
    number - the comparison looks at the one it is given, so that the tests
    over ``func_list`` need no exception for the shape of the result.

    ``atol`` is the absolute tolerance of the answers that are zero: the
    variance of a group whose values are all the same is zero, and the two
    ways of computing it leave a rounding residue behind - one of them the
    size of the sum of the values, the other one of its square.
    """
    if func in funcs_collecting:
        _assert_same_groups(actual, desired)
    elif np.asarray(desired).dtype.kind in "mM":
        # dates and durations are ticks of a unit: no tolerance, the same unit
        assert np.asarray(actual).dtype == desired.dtype
        np.testing.assert_array_equal(actual, desired)
    else:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)


def assert_matches_the_group_loop(impl, func, block, values, rtol=10**-10, atol=0.0):
    """Compare the result of a backend against the group loop.

    The yardstick of the suite: a backend is measured against the group loop
    of :mod:`numpy_groupies.reference`, never against itself.  The values are the ones of
    the block - the plain ones, the ones with nans in them or the complex
    ones.
    """
    actual = impl.aggregate(block.group_idx, values, func=func, size=block.size)
    desired = aggregate_ref(block.group_idx, values, func=func, size=block.size)
    assert_same_result(actual, desired, func, rtol=rtol, atol=atol)


def _assert_same_groups(actual, desired):
    """Compare two collections of per-group sequences."""
    actual_groups = list(actual) if isinstance(actual, list) else np.ravel(actual)
    desired_groups = list(desired) if isinstance(desired, list) else np.ravel(desired)
    assert len(actual_groups) == len(desired_groups), f"{len(actual_groups)} groups against {len(desired_groups)}"
    for g, (one, other) in enumerate(zip(actual_groups, desired_groups)):
        if one is None or other is None:
            assert one is None and other is None, f"group {g}: {one!r} != {other!r}"
        else:
            np.testing.assert_array_equal(one, other, err_msg=f"group {g}")


def is_purepy(impl):
    """True for the implementation that computes with python numbers.

    Python numbers have a kind but no width: purepy answers a ``dtype``
    argument in the python numbers of its kind, and derives no dtype of its
    own where none is asked for.  Its other gaps have their own names - the
    temporal ones the ``not_purepy`` mark, the multidimensional output
    the refusal of the backend itself.
    """
    return impl_name(impl) == "purepy"


def is_numba(impl):
    """True for the implementation that compiles what it is given as func.

    A compiled function and a callable object are two different things to that
    implementation, where the other two only call what they are handed.
    """
    return impl_name(impl) == "numba"


class _BackendsMark:
    """The mark that collects a test for the named backends alone.

    A ``backends`` mark on a test, or as the ``pytestmark`` of a module on
    every test of it, and the closest one wins - ``@numba_only`` on a test of
    a module marked ``not_purepy``.  The ``impl`` of the test is parametrized
    with the backends the mark names (``pytest_generate_tests`` of the
    conftest), so the others neither run it nor show up as skipped; a backend
    that is not installed is deselected, and a test that asks for no ``impl``
    is left alone.

    The mark is used bare (``@not_numba``, ``pytestmark = not_purepy``) or
    with the reason for the reader (``@not_numba("numba has no object
    columns")``, ``reason=...``; empty parentheses are the bare mark).  The
    reason is not read at run time.
    """

    def __init__(self, *names):
        self._decorator = pytest.mark.backends(*names)
        # (read by pytest where the mark is the ``pytestmark`` of a module)
        self.mark = self._decorator.mark

    def __call__(self, test_or_reason=None, *, reason=None):
        if callable(test_or_reason):
            return self._decorator(test_or_reason)
        reason = test_or_reason if test_or_reason is not None else reason
        return self._decorator if reason is None else self._decorator.with_args(reason=reason)


# what the numba backend alone has - its kernels, ``out=``, its float32 path
# of float16, its answers measured against the numpy backend
numba_only = _BackendsMark("numba")
# what the numpy backend alone does - the callable of the caller over
# temporal values, its operations on the ticks
numpy_only = _BackendsMark("numpy")
# what the pure python backend has no part in: the temporal values, an axis
# and labels of more dimensions, the width of a dtype (it computes with
# python numbers, which wrap nowhere), the dtype of an answer (it answers a
# list)
not_purepy = _BackendsMark("numpy", "numba")
# what the numba backend compiles nothing for: an object column, a callable
# of the caller over strings
not_numba = _BackendsMark("purepy", "numpy")


def deselect_when(predicate, reason=None):
    """The mark that deselects the cases of a test that cannot run at all.

    ``predicate`` takes parameters of the case by name - ``impl`` the backend
    module - and answers True for a case to deselect (the
    ``pytest_collection_modifyitems`` of the conftest asks it), so the
    decision is made at the collection and the case is not skipped at
    runtime.  ``reason`` is for the reader:
    ``@deselect_when(lambda impl, kwargs: is_purepy(impl) and "axis" in kwargs,
    reason="the pure python backend takes no axis")``.
    """
    # (with_args: a callable alone would be taken as the test to mark)
    return pytest.mark.deselect_when.with_args(predicate, reason=reason)


def assert_matches_the_group_loop_values(impl, group_idx, a, func, size=None, rtol=10**-10, **kwargs):
    """The result of a backend against the group loop, for the values of the
    caller - the arguments of the function (the quantile and its method) go
    to both.

    The counts compare exactly - an integer count has no tolerance - and the
    moments and the quantiles with the tolerance of their own.
    """
    actual = impl.aggregate(group_idx, a, func=func, size=size, **kwargs)
    desired = aggregate_ref(group_idx, a, func=func, size=size, **kwargs)
    np.testing.assert_allclose(actual, desired, rtol=rtol, equal_nan=True)


def assert_refuses_alike(call, measure):
    """``call`` refuses what ``measure`` refuses, with the same exception in
    the same words.

    The test of a call listed as refused: ``measure`` has to refuse it, so a
    call that comes to be answered fails here instead of passing as an answer.
    The exception is the measure's, so no word of the rule is written down
    twice - the rule book and its words are pinned in ``test_validation``.
    """
    with pytest.raises(Exception) as desired:
        measure()
    with pytest.raises(desired.type) as actual:
        call()
    assert actual.type is desired.type
    assert str(actual.value) == str(desired.value)


# The sizes of the data the generic sweep runs over: the small one is below
# the floor of the parallel path of the numba backend (``MT_MIN_VALUES`` is
# 100_000), the big one above it.  The sweep measures the sequential path and
# the parallel one with the very same test - the backends that have no
# threads answer the same at both sizes.
SWEEP_SIZES = {"small": 1_000, "large": 200_000}

# the ends of the ranges the interpolation of the order statistics is asked at
INT64 = np.iinfo(np.int64)
FLOAT_MAX = np.finfo(np.float64).max

# groups of integers whose sums leave the window float64 holds exactly, beyond
# what the reference computes (it sums the floats of the values): totals
# float64 does not hold, the groups whose mean lies a hair beside the half of
# a float - a quotient rounded twice lands on the half and goes to the even
# neighbour, the exact one goes the other way (#331) - and uint64 values
# beyond int64, which carry a 2**64 of their own
EXACT_MEAN_GROUPS = {
    "beyond 2**53": np.array([2**53 + 1, 0, 0], dtype=np.int64),
    "beyond 2**60": np.array([2**60, 2**60 + 1], dtype=np.int64),
    "beside a half": np.array([2**60 + 128] * 16 + [2**60 + 129], dtype=np.int64),
    "beside a negative half": np.array([-(2**60) - 128] * 16 + [-(2**60) - 129], dtype=np.int64),
    "uint64": np.array([2**64 - 1, 2**64 - 2, 2**63, 1], dtype=np.uint64),
}
