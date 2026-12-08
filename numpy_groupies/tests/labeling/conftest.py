"""The collection of the labelling tests: a backend without a labelling is not asked, and the large columns are marked."""

import pytest

from numpy_groupies.tests.helpers import is_numba, is_purepy, write_protect
from numpy_groupies.tests.labeling.helpers import compose_small_columns
from numpy_groupies.tests.reference import to_labels_ref


@pytest.fixture(scope="module")
def small_columns(rng_mod):
    """The small columns of every dtype, drawn once a module and write protected."""
    columns = compose_small_columns(rng_mod)
    write_protect(*columns.values())
    return columns


@pytest.fixture(scope="module")
def small_column_labels(small_columns):
    """The labelling of a small column as the reference spells it out - once, however many tests ask."""
    answers = {}

    def label(column, sort):
        if (column, sort) not in answers:
            answers[column, sort] = to_labels_ref(small_columns[column], sort)
        return answers[column, sort]

    return label


def pytest_collection_modifyitems(config, items):
    """Deselect the tests of this package that ask the pure python backend.

    It has no labelling at all - the labelling needs numpy - and a function a
    backend does not have is not a test waiting to fail: the tests of the
    functions are deselected the same way, by the collection hook of the suite.

    The tests that ask a column in two scales (the ``scale`` parameter, see
    ``COLUMN_SHAPES`` of the helpers) are marked ``mt`` at the large one, where
    the numba backend takes the threads - a test without a backend of its own
    is one of the numba backend.  The numpy backend has no threads, so its
    large columns stay with the other tests, like the big size of the sweep.
    """
    removed, kept = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None or not item.module.__name__.startswith(__package__ + "."):
            kept.append(item)
            continue
        impl = callspec.params.get("impl")
        if impl is not None and is_purepy(impl):
            removed.append(item)
            continue
        if callspec.params.get("scale") == "large" and (impl is None or is_numba(impl)):
            item.add_marker(pytest.mark.mt)
        kept.append(item)
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = kept
