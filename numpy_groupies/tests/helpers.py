"""Shared helpers of the suite: the backend marks, the assertions against the
group loop and the shared data.
"""

import textwrap

import numpy as np
import pytest

from numpy_groupies.reference import aggregate_ref, reference_names
from numpy_groupies.registry import (
    funcs_collecting,
    function_names,
)
from numpy_groupies.temporal import TEMPORAL_DATETIME_REJECTED, TEMPORAL_TIMEDELTA_REJECTED


def compose_missing_words(rng, num):
    """The column of words of a frame of the flavor tests, an object array with missing ones (None) by the column
    ``num`` of the frame: none in the group 0, all in the group 6, a fifth of the others."""
    words = rng.choice(np.array(["pear", "fig", "apple", "date"], dtype=object), num.size)
    words[(num == 6) | ((num != 0) & (rng.random(num.size) < 0.2))] = None
    return words


# the answers of a groupby, of the flavor tests and the one of a mapping: every one labels the keys first, so a
# refusal of the keys is one of them all - ``size`` does not answer what ``sum`` refuses
GROUPBY_ACCESSORS = [
    pytest.param(lambda grouped: grouped.size(), id="size"),
    pytest.param(lambda grouped: grouped.agg("size"), id="agg size"),
    pytest.param(lambda grouped: grouped.ngroups, id="ngroups"),
    pytest.param(lambda grouped: grouped.grouping, id="grouping"),
    pytest.param(lambda grouped: grouped.sum(), id="sum"),
    pytest.param(lambda grouped: grouped.count(), id="count"),
    pytest.param(lambda grouped: grouped.agg("sum"), id="agg sum"),
]


def impl_name(impl):
    """Short backend name ("purepy", "numpy", ...) of a backend module.

    The name of the module of a backend carries the name of the backend:
    ``npg_purepy`` is the pure python one, ``npg_numpy`` the numpy one.
    """
    return impl.__name__.rsplit(".", 1)[-1].removeprefix("npg_")


def compose_import_blocker(*packages: str) -> str:
    """The source of a ``sitecustomize.py`` that makes the packages unimportable.

    A test that asks what the package does without one of its optional
    packages starts a process of its own with this module on its path: the
    package was imported long ago in the process of the tests.
    """
    return textwrap.dedent(f"""\
        import sys


        class _BlockImports:
            blocked = {packages!r}

            def find_spec(self, name, path=None, target=None):
                if name.split('.')[0] in self.blocked:
                    raise ImportError(f'{{name}} is blocked for this test')
                return None


        sys.meta_path.insert(0, _BlockImports())
        """)


def write_protect(*arrays):
    """Write protect the arrays a fixture shares between tests, and hand them back.

    A test that writes into one of them fails at that place rather than in
    whatever test reads the data next.
    """
    for array in arrays:
        array.setflags(write=False)
    return arrays


# The functions the sweeps of the suite ask for: every function the package
# knows whose value the group loop of the reference computes as well.  The
# list is derived from the registry of the package, so a function that is
# added there is asked for from the start.
_REFERENCE_NAMES = set(reference_names())
func_list = tuple(name for name in function_names() if name in _REFERENCE_NAMES)


def assert_result_dtype(impl, actual, dtype):
    """The answer of a backend has ``dtype``; pure python, which derives no dtype, is not asked."""
    if not is_purepy(impl):
        assert np.asarray(actual).dtype == np.dtype(dtype)


# the python number of every kind of number a dtype names - written down
# here on purpose, not imported from the backend it measures
PYTHON_TYPE_OF_KIND = {"b": bool, "i": int, "u": int, "f": float, "c": complex}


def assert_requested_dtype(impl, actual, dtype):
    """The answer is an array of ``dtype``, or from pure python the python numbers of its kind, in the rows of a
    ``topk`` as well."""
    if is_purepy(impl):
        python_type = PYTHON_TYPE_OF_KIND.get(np.dtype(dtype).kind)
        numbers = [number for value in actual for number in (value if isinstance(value, list) else [value])]
        if python_type is not None:
            assert [type(number) for number in numbers] == [python_type] * len(numbers), actual
    else:
        assert np.asarray(actual).dtype == np.dtype(dtype)


def assert_equal_by_parts(actual, desired):
    """``actual`` equals ``desired``, a complex one part by part: a nan in one part is a nan of the whole number to
    numpy's testing, whatever the other part holds."""
    actual = np.asarray(actual, dtype=desired.dtype)
    if desired.dtype.kind != "c":
        np.testing.assert_array_equal(actual, desired)
        return
    np.testing.assert_array_equal(actual.real, desired.real)
    np.testing.assert_array_equal(actual.imag, desired.imag)


def assert_same_result(actual, desired, func, rtol=10**-10, atol=0.0):
    """Compare two answers of ``func``: per-group sequences, strings, dates and durations exactly, numbers with a
    tolerance.

    ``atol`` is for answers that are zero, where two ways of computing a variance leave different residues.
    """
    if func in funcs_collecting:
        _assert_same_groups(actual, desired)
    elif np.asarray(desired).dtype.kind == "U":
        # strings are equal or not (pure python answers them in a list, whose dtype numpy guesses)
        np.testing.assert_array_equal(actual, desired)
    elif np.asarray(desired).dtype.kind in "mM":
        # dates and durations are ticks of a unit: no tolerance, the same unit
        assert np.asarray(actual).dtype == desired.dtype
        np.testing.assert_array_equal(actual, desired)
    else:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)


def assert_matches_the_group_loop(impl, group_idx, a, func, size=None, rtol=10**-10, atol=0.0, **kwargs):
    """Compare the answer of a backend against the group loop; ``kwargs`` go to both."""
    actual = impl.aggregate(group_idx, a, func=func, size=size, **kwargs)
    desired = aggregate_ref(group_idx, a, func=func, size=size, **kwargs)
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
    """True for the implementation that computes with python numbers, which have a kind but no width."""
    return impl_name(impl) == "purepy"


def is_numpy_dtype_for_purepy(impl, dtype):
    """True for a ``dtype`` the pure python implementation refuses: any but None and a python number type."""
    return is_purepy(impl) and dtype is not None and not any(dtype is python_type for python_type in (bool, int, float, complex))


def is_numpy(impl):
    """True for the implementation that computes with numpy alone."""
    return impl_name(impl) == "numpy"


def is_temporal_function_refused(func, dtype):
    """True for a function numpy refuses of temporal values of ``dtype`` - by the tables of the package, so that no
    other TypeError passes for a refusal."""
    refused = TEMPORAL_DATETIME_REJECTED if np.dtype(dtype).kind == "M" else TEMPORAL_TIMEDELTA_REJECTED
    return func.removeprefix("nan") in refused


def is_numba(impl):
    """True for the implementation that compiles a callable it is given as func."""
    return impl_name(impl) == "numba"


class _BackendsMark:
    """The mark that collects a test for the named backends alone; the closest mark wins.

    Used bare (``@not_numba``, ``pytestmark = not_purepy``) or with a reason for the
    reader (``@not_purepy("the pure python backend takes flat labels")``), which is not read at run time.
    """

    def __init__(self, *names):
        self._decorator = pytest.mark.backends(*names)
        # (read by pytest where the mark is the ``pytestmark`` of a module)
        self.mark = self._decorator.mark

    def __call__(self, test_or_reason=None):
        if callable(test_or_reason):
            return self._decorator(test_or_reason)
        return self._decorator if test_or_reason is None else self._decorator.with_args(reason=test_or_reason)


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
# what the numba backend has no part in
not_numba = _BackendsMark("purepy", "numpy")


def deselect_when(predicate, reason=None):
    """The mark that deselects the cases for which ``predicate`` (parameters by name) answers True.

    ``@deselect_when(lambda impl, kwargs: is_purepy(impl) and "axis" in kwargs, reason="no axis")``
    """
    # (with_args: a callable alone would be taken as the test to mark)
    return pytest.mark.deselect_when.with_args(predicate, reason=reason)


def xfail_when(predicate, reason=None):
    """The mark that expects the cases for which ``predicate`` (parameters by name) answers True to fail, strictly.

    For an accepted deviation of the result of one implementation: the case still runs and fails on its assertion,
    an exception of another kind is a failure, and a pass the day the deviation goes is one as well.
    """
    return pytest.mark.xfail_when.with_args(predicate, reason=reason)


# the cases of a test with a ``dtype`` parameter that the pure python backend refuses: a dtype of numpy,
# where it takes the python number types alone
numpy_dtypes_not_purepy = deselect_when(is_numpy_dtype_for_purepy, reason="pure python takes python number types alone")

# no implementation warns about the nan of a group's arithmetic: the mark makes a RuntimeWarning fail the test
fail_on_runtime_warning = pytest.mark.filterwarnings("error::RuntimeWarning")


def assert_refuses_alike(call, measure):
    """``call`` refuses what ``measure`` refuses, with the same exception in the same words.

    ``measure`` has to refuse, so a call that comes to be answered fails here.
    """
    with pytest.raises(Exception) as desired:
        measure()
    with pytest.raises(desired.type) as actual:
        call()
    assert actual.type is desired.type
    assert str(actual.value) == str(desired.value)


def first_value(values):
    """A callable of the caller, named like no function of the package: the first value of a group."""
    return values[0]


def row(group_idx, a, func, *, id=None, **kwargs):
    """The row of the call ``aggregate(group_idx, a, func, **kwargs)``, with an id that reads like it, or the
    one given (named short, not by a verb, so that a row fits a line).

    The arguments of ``aggregate``, in its order: the labels, the values and the function positional, the keywords
    of the call and the id ``id=`` by keyword. The test takes the arguments ``group_idx, a, func, kwargs``:
    ``row(np.array([0, 1, 1]), INTS, "sum", fill_value=1.5)`` is the id
    ``sum of int64[3], labels=[0, 1, 1], fill_value=1.5``.
    """
    return pytest.param(group_idx, a, func, kwargs, id=_row_id(group_idx, a, func, kwargs, id=id))


def checked(group_idx, a, func, desired, *, id=None, **kwargs):
    """The row of a call (:func:`row`) and its result checked by hand: the arguments of ``aggregate`` in its order
    and the result positional, the rest by keyword as in :func:`row`. The test takes ``group_idx, a, func,
    kwargs, desired``.
    """
    return pytest.param(group_idx, a, func, kwargs, desired, id=_row_id(group_idx, a, func, kwargs, id=id))


def _row_id(group_idx, a, func, kwargs, *, id):
    """The id of a row of a call: the one given, or the function, the values, the labels and the keywords."""
    if id:
        return id
    words = [f"{_describe_function(func)} of {_describe_values(a)}", f"labels={_describe_labels(group_idx)}"]
    words += [f"{key}={_describe_keyword(value)}" for key, value in kwargs.items()]
    return ", ".join(words)


def _describe_function(func):
    """A function in the id of a call: by its name, a callable of numpy or python by its module as well, one
    compiled with numba as such, a callable without a name (a ``functools.partial``) by its type, anything else by
    its repr."""
    if isinstance(func, str):
        return func
    if not callable(func):
        return repr(func)
    name = getattr(func, "__name__", None) or type(func).__name__
    if getattr(func, "py_func", None) is not None:
        return f"nb.njit({name})"
    module = {"numpy": "np.", "builtins": "builtins."}.get(getattr(func, "__module__", None), "")
    return f"{module}{name}"


def _describe_values(a):
    """Values in the id of a call: a list or a tuple by its length, a scalar by its type, an array by its dtype and
    shape and the nan and infinities among its numbers."""
    if isinstance(a, (list, tuple)):
        return f"{type(a).__name__}[{len(a)}]"
    if np.isscalar(a):
        return type(a).__name__
    words = f"{a.dtype}{list(a.shape)}"
    if a.dtype.kind in "fc":
        missing = [word for word, is_in in (("nan", np.isnan(a).any()), ("inf", np.isinf(a).any())) if is_in]
        words += f" with {' and '.join(missing)}" if missing else ""
    return words


def _describe_labels(group_idx):
    """Labels in the id of a call: a few of them as they are, more by their dtype and shape."""
    group_idx = np.asarray(group_idx)
    if group_idx.size <= 6:
        return str(group_idx.tolist())
    return _describe_values(group_idx)


def _describe_keyword(value):
    """A keyword in the id of a call; a date or a duration by its unit and its ticks, since the repr of a date of a
    unit with a count overflows near the ends of int64, and a callable (a type as well) as a function is."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return f"{value.dtype}({value.view(np.int64)})"
    if isinstance(value, np.ndarray):
        return f"array({value.tolist()})"
    if callable(value):
        return _describe_function(value)
    return repr(value)


# the sizes of the sweep: below and above the floor of the parallel path of the
# numba backend (``MT_MIN_VALUES``)
SWEEP_SIZES = {"small": 1_000, "large": 200_000}

# the layouts of the labels a rule is asked in, one word each, which the tests
# parametrize with and compare against: one dimension, one dimension along an
# axis of the values, one dimension with rows skipped by a negative label, two
# dimensions
FLAT, ALONG_AXIS, SKIPPED_ROWS, TWO_DIMENSIONS = "flat", "along an axis", "skipped rows", "in two dimensions"

# the ends of the ranges the interpolation of the order statistics is asked at
INT64 = np.iinfo(np.int64)
FLOAT_MAX = np.finfo(np.float64).max

# groups of integers whose sums float64 does not hold exactly: totals beyond
# 2**53, means a hair beside the half of a float, uint64 beyond int64
EXACT_MEAN_GROUPS = {
    "beyond 2**53": np.array([2**53 + 1, 0, 0], dtype=np.int64),
    "beyond 2**60": np.array([2**60, 2**60 + 1], dtype=np.int64),
    "beside a half": np.array([2**60 + 128] * 16 + [2**60 + 129], dtype=np.int64),
    "beside a negative half": np.array([-(2**60) - 128] * 16 + [-(2**60) - 129], dtype=np.int64),
    "uint64": np.array([2**64 - 1, 2**64 - 2, 2**63, 1], dtype=np.uint64),
}
