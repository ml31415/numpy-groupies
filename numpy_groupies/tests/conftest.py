"""fixtures and collection hooks shared by the test modules"""

import inspect
import typing
import zlib

import numpy as np
import numpy.typing as npt
import pytest

from numpy_groupies import npg_numba, npg_numpy, npg_purepy
from numpy_groupies.tests.helpers import (
    SWEEP_SIZES,
    _BackendProxy,
    is_function_available,
    is_numba,
    is_purepy,
)

# the backends the suite runs against, by name - the module of every
# implementation, None for one that is not installed: its cases are deselected
_BACKENDS = {"purepy": npg_purepy, "numpy": npg_numpy, "numba": npg_numba}


class Block(typing.NamedTuple):
    """Labels and values for the comparisons against the group loop.

    ``group_idx`` labels ``a``; ``a_nans`` and ``a_complex`` are the same
    positions with nans (the complex one in one part, the other, or both).
    ``a_ints``, ``a_ints8`` and ``a_uints`` carry three integer dtypes: the wide
    signed one, the narrow signed one (kept by the reductions that preserve the
    values of the group) and the narrow unsigned one (widened by the number
    of rows in the sums).  ``size`` names two groups more than the labels use, so an absent
    group is part of every comparison.
    """

    group_idx: npt.NDArray[np.integer]
    size: int
    a: npt.NDArray[np.number]
    a_nans: npt.NDArray[np.floating]
    a_complex: npt.NDArray[np.complexfloating]
    a_ints: npt.NDArray[np.integer]
    a_ints8: npt.NDArray[np.integer]
    a_uints: npt.NDArray[np.integer]

    @property
    def a_flags(self) -> npt.NDArray[np.bool_]:
        """The values as flags, ``a > 0``."""
        return self.a > 0


@pytest.fixture(params=list(_BACKENDS.values()), ids=list(_BACKENDS))
def impl(request):
    """The backend under test as a ``_BackendProxy``: used like the module,
    ``NotImplementedError`` and missing attributes become ``pytest.skip``."""
    return _BackendProxy(request.param)


@pytest.hookimpl(tryfirst=True)
def pytest_generate_tests(metafunc):
    """Parametrize ``impl`` with the backends of the closest ``backends`` mark
    (:mod:`.helpers`); first among the marks, so the backend leads the id."""
    marker = metafunc.definition.get_closest_marker("backends")
    if marker is None or "impl" not in metafunc.fixturenames:
        return
    names = [name for name in _BACKENDS if name in marker.args]
    only = pytest.mark.parametrize("impl", [_BACKENDS[name] for name in names], indirect=True, ids=names)
    metafunc.definition.add_marker(only, append=False)


def _hit_markers(item, params, name):
    """The marks ``name`` of the test (:mod:`.helpers`) whose predicate answers True for the parameters of the case."""
    return [
        marker
        for marker in item.iter_markers(name)
        if marker.args[0](**{param: params[param] for param in inspect.signature(marker.args[0]).parameters})
    ]


def _is_deselected_case(item, params):
    """Whether a case cannot run at all: its backend is not installed, or
    any ``deselect_when`` mark of the test (:mod:`.helpers`) answers True for
    its parameters."""
    if "impl" in params and params["impl"] is None:
        return True
    return bool(_hit_markers(item, params, "deselect_when"))


def _seeded_generator(request, name: str) -> np.random.Generator:
    """A generator seeded with ``--seed`` and ``name``, independent of the tests run before."""
    return np.random.default_rng([request.config.getoption("--seed"), zlib.crc32(name.encode())])


@pytest.fixture
def rng(request):
    """The generator of one test, seeded with ``--seed`` and the id of the test."""
    return _seeded_generator(request, request.node.nodeid)


@pytest.fixture(scope="module")
def rng_mod(request):
    """The generator of the fixtures of a module, seeded with ``--seed`` and the module name."""
    return _seeded_generator(request, request.module.__name__)


@pytest.fixture(scope="session")
def block(request):
    """Twelve groups of uneven length plus two absent labels (12, 13), for comparisons against the group loop.

    Groups 0-3 are the nan cases: all nan, one clean value, one nan, two values with one nan.
    Groups 4-11 hold 5-32 values, a third of them nan. ``a_complex`` puts the nan in the real
    part, the imaginary part or both. No infinities: numpy's own functions disagree on them.
    The arrays are write protected. Session scope: the block is the same in every module.
    """
    rng = np.random.default_rng(request.config.getoption("--seed"))
    sizes = (3, 1, 1, 2, 5, 8, 13, 20, 32, 24, 16, 9)
    group_idx = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    a = rng.standard_normal(group_idx.size)

    a_nans = a.copy()
    a_nans[::3] = np.nan  # a nan in about every third group
    a_nans[group_idx == 0] = np.nan  # a group of nothing but nans
    a_nans[group_idx == 1] = a[group_idx == 1]  # a single value, no nan with it
    a_nans[group_idx == 2] = np.nan  # a single value, and that one a nan
    two = np.flatnonzero(group_idx == 3)  # two values, exactly one of them a nan
    a_nans[two[:1]] = np.nan
    a_nans[two[1:]] = a[two[1:]]

    real, imag = a.copy(), a.copy()
    real[0::12] = np.nan
    imag[1::12] = np.nan
    real[2::12] = np.nan
    imag[2::12] = np.nan
    plain = group_idx == 1
    real[plain] = imag[plain] = a[plain]
    a_complex = np.empty(a.size, dtype=np.complex128)
    a_complex.real, a_complex.imag = real, imag
    a_complex[group_idx == 0] = np.nan + 1j * np.nan
    kinds = [complex(np.nan, 1.0), complex(1.0, np.nan), complex(np.nan, np.nan)]
    eight = np.flatnonzero(group_idx == 5)
    a_complex[eight[:6]] = kinds * 2
    a_complex[eight[6:]] = (1 + 1j) * a[eight[6:]]

    # scaled down, so the product of the biggest group of the scaled block stays
    # finite: an infinity times an infinity is nan or inf by the order of the
    # multiplications, which differs between the backends
    scale = 0.99 / np.max(np.abs(a_complex[~np.isnan(a_complex)]))
    a_complex = a_complex * scale

    # small integers, so the products of the biggest group fit every dtype and
    # no wrap makes the backends disagree
    a_ints = rng.integers(-2, 3, group_idx.size)
    a_ints8 = rng.integers(-2, 3, group_idx.size).astype(np.int8)
    a_uints = rng.integers(0, 5, group_idx.size).astype(np.uint8)

    block = Block(
        group_idx=group_idx,
        size=14,  # labels 12 and 13 name no value at all
        a=a,
        a_nans=a_nans,
        a_complex=a_complex,
        a_ints=a_ints,
        a_ints8=a_ints8,
        a_uints=a_uints,
    )
    for array in (group_idx, a, a_nans, a_complex, a_ints, a_ints8, a_uints):
        array.setflags(write=False)
    return block


@pytest.fixture(params=SWEEP_SIZES.values(), ids=list(SWEEP_SIZES), scope="module")
def n_values(request):
    """The sizes of :data:`.helpers.SWEEP_SIZES`: below and above the floor of the parallel path."""
    return request.param


@pytest.fixture(scope="module")
def scaled_block(block, n_values):
    """The block repeated to ``n_values`` rows; module scope, as the big size is hundreds of megabytes."""
    repeats = -(-n_values // block.group_idx.size)
    group_idx = np.tile(block.group_idx, repeats)[:n_values]
    a, a_nans, a_complex, a_ints, a_ints8, a_uints = (
        np.tile(values, repeats)[:n_values]
        for values in (block.a, block.a_nans, block.a_complex, block.a_ints, block.a_ints8, block.a_uints)
    )
    for array in (group_idx, a, a_nans, a_complex, a_ints, a_ints8, a_uints):
        array.setflags(write=False)
    return Block(
        group_idx=group_idx,
        size=block.size,
        a=a,
        a_nans=a_nans,
        a_complex=a_complex,
        a_ints=a_ints,
        a_ints8=a_ints8,
        a_uints=a_uints,
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Deselect cases that cannot run, mark the expected failures and the numba large sweep ``mt``, group tests
    by function for xdist.

    Deselected: a backend that is not installed, a ``deselect_when`` hit, an ``impl``/``func`` pair the
    dispatch lacks, the large sweep size for purepy. A ``xfail_when`` hit is a strict ``xfail`` on an assertion.
    ``tryfirst``: the xdist worker reads the groups in a hook of the same name.
    """
    removed, kept = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params if callspec is not None else {}
        if _is_deselected_case(item, params):
            removed.append(item)
            continue
        if "impl" in params and "func" in params and not is_function_available(params["impl"], params["func"]):
            removed.append(item)
            continue
        if (
            "impl" in params
            and "n_values" in params
            and is_purepy(params["impl"])
            and params["n_values"] > SWEEP_SIZES["small"]
        ):
            removed.append(item)
            continue
        for marker in _hit_markers(item, params, "xfail_when"):
            item.add_marker(pytest.mark.xfail(reason=marker.kwargs["reason"], raises=AssertionError, strict=True))
        if "impl" in params and is_numba(params["impl"]) and params.get("n_values", 0) > SWEEP_SIZES["small"]:
            item.add_marker(pytest.mark.mt)
        group = _group_of(item, params)
        if group is not None:
            item.add_marker(pytest.mark.xdist_group(name=group))
        kept.append(item)
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = kept


# the parameters that name the function a test asks for
_FUNCTION_PARAMS = ("func", "kernel_name", "name")


def _group_of(item, params):
    """Group name for xdist: the function asked for, else the module."""
    module = item.module.__name__.removeprefix(__package__ + ".")
    for name in _FUNCTION_PARAMS:
        value = params.get(name)
        if isinstance(value, str):
            return f"fn-{value}"
    return module
