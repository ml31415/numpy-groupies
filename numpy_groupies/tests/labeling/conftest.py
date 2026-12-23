"""The collection of the labelling tests: a backend without a labelling is not asked, and the large columns are marked."""

import pytest

from numpy_groupies.reference_labels import to_labels_ref
from numpy_groupies.tests.helpers import is_numba, is_purepy, write_protect
from numpy_groupies.tests.labeling.helpers import compose_small_columns


@pytest.fixture(scope="module")
def small_columns(rng_mod):
    """The small columns of every dtype, drawn once a module and write protected."""
    columns = compose_small_columns(rng_mod)
    write_protect(*columns.values())
    return columns


@pytest.fixture(scope="module")
def small_column_labels(small_columns):
    """The labelling of a small column as the reference spells it out - once, however many tests ask."""
    labels_of = {}

    def label(column, sort):
        if (column, sort) not in labels_of:
            labels_of[column, sort] = to_labels_ref(small_columns[column], sort)
        return labels_of[column, sort]

    return label


def pytest_collection_modifyitems(config, items):
    """Deselect the cases of the pure python backend, which has no labelling, and mark
    the large scale of the numba backend ``mt``.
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
