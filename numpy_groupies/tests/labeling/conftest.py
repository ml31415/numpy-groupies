"""The collection of the labeling tests: a backend without a labeling is not asked, and the large columns are marked."""

import pytest

from numpy_groupies.reference_labels import to_labels_ref
from numpy_groupies.tests.helpers import is_numba, is_purepy, write_protect
from numpy_groupies.tests.labeling.helpers import MISSING_ARGUMENTS, compose_small_columns


@pytest.fixture(scope="module")
def small_columns(rng_mod):
    """The small columns of every dtype, drawn once a module and write protected."""
    columns = compose_small_columns(rng_mod)
    write_protect(*columns.values())
    return columns


@pytest.fixture(scope="module")
def small_column_labels(small_columns):
    """The labeling of a small column as the reference spells it out, for a name of ``MISSING_ARGUMENTS`` - once,
    however many tests ask: the labels, or with ``return_uniques`` the labels and the uniques."""
    labels_of = {}

    def label(column, sort, missing="default", return_uniques=False):
        if (column, sort, missing, return_uniques) not in labels_of:
            argument = MISSING_ARGUMENTS[missing]
            # the default of the reference where it is asked for, else the argument as a sequence
            if missing == "default":
                kwargs = {}
            elif argument is None or isinstance(argument, (list, tuple, range)):
                kwargs = {"missing": tuple(argument or ())}
            else:
                kwargs = {"missing": (argument,)}
            labels_of[column, sort, missing, return_uniques] = to_labels_ref(
                small_columns[column], sort, return_uniques=return_uniques, **kwargs
            )
        return labels_of[column, sort, missing, return_uniques]

    return label


def pytest_collection_modifyitems(config, items):
    """Deselect the cases of the pure python backend, which has no labeling, and mark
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
