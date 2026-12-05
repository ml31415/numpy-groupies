"""The collection of the labelling tests: a backend without a labelling is not asked."""

from numpy_groupies.tests.helpers import is_purepy


def pytest_collection_modifyitems(config, items):
    """Deselect the tests of this package that ask the pure python backend.

    It has no labelling at all - the labelling needs numpy - and a function a
    backend does not have is not a test waiting to fail: the tests of the
    functions are deselected the same way, by the collection hook of the suite.
    """
    removed, kept = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        impl = callspec.params.get("impl") if callspec is not None else None
        if impl is not None and is_purepy(impl) and item.module.__name__.startswith(__package__ + "."):
            removed.append(item)
        else:
            kept.append(item)
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = kept
