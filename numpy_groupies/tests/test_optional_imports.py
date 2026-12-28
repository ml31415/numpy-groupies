"""The packages the package can do without: numpy, numba, pandas and polars.

Even importing the package has to work when numpy is missing - that is what
the import guard in ``__init__`` exists for, and it only holds if neither
``npg_purepy`` nor anything it pulls in touches numpy.  Without numba the
numpy implementation is the one of the package, and everything that is no
kernel works as it does with it.  Without pandas and polars the groupby of a
mapping works, its keys checked as the ones of a frame.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from numpy_groupies.tests.helpers import compose_import_blocker

_SCRIPT_WITHOUT_NUMPY = textwrap.dedent(
    """
    import math

    from numpy_groupies import npg_purepy
    from numpy_groupies.fills import default_fill_value

    try:
        import numpy
    except ImportError:
        pass
    else:
        raise AssertionError("numpy should have been blocked")

    assert npg_purepy.aggregate([0, 0, 1], [1, 2, 3], func="sum") == [3, 3]
    # aliases and the dispatch table work without numpy
    assert npg_purepy.aggregate([0, 0, 1], [1, 2, 3], func="add") == [3, 3]
    # a float group missing from group_idx takes the nan default, an integer one takes 0
    assert math.isnan(npg_purepy.aggregate([0], [1.5], func="min", size=2)[1])
    assert npg_purepy.aggregate([0], [1], func="min", size=2)[1] == 0
    # an answer of objects holds a nan, as numpy reads the dtype
    assert math.isnan(default_fill_value(lambda group: group[0], object))
    # a python type as dtype: the answer in the numbers of its kind, the
    # default fill of it, and no float answer in an integer dtype
    largest = npg_purepy.aggregate([0, 0, 2], [1, 2, 3], func="max", dtype=int)
    assert largest == [2, 0, 3] and all(type(value) is int for value in largest)
    try:
        npg_purepy.aggregate([0, 0], [1, 2], func="mean", dtype=int)
    except TypeError:
        pass
    else:
        raise AssertionError("a float answer in an integer dtype should have been refused")
    # complex input refuses a non-complex output dtype
    try:
        npg_purepy.aggregate([0, 0], [1 + 2j, 3 + 4j], func="sum", dtype=float)
    except TypeError:
        pass
    else:
        raise AssertionError("non-complex dtype should have been rejected")
    # a fill of the caller widens the kind of the results of a callable, also where numpy would refuse it
    widened = npg_purepy.aggregate([0, 2], [1, 2], func=lambda group: group[0], fill_value=1j)
    assert widened == [1, 1j, 2] and all(type(value) is complex for value in widened)
    print("ok")
    """
)


_SCRIPT_WITHOUT_NUMBA = textwrap.dedent(
    """
    import numpy as np

    import numpy_groupies as npg

    try:
        import numba
    except ImportError:
        pass
    else:
        raise AssertionError("numba should have been blocked")

    # the names of the numba implementation are there and hold nothing
    assert npg.npg_numba is None and npg.aggregate_nb is None and npg.unpack_into is None
    # the numpy implementation is the one of the package
    assert npg.aggregate is npg.aggregate_np
    group_idx = np.array([0, 0, 1])
    a = np.array([1.0, 2.0, 5.0])
    assert npg.aggregate(group_idx, a, func="mean").tolist() == [1.5, 5.0]
    assert npg.median(group_idx, a).tolist() == [1.5, 5.0]
    assert npg.uaggregate(group_idx, a, func="sum").tolist() == [3.0, 3.0, 5.0]
    # the labeling and the groupby over named columns need no kernel
    labels, uniques = npg.to_labels(np.array(["b", "a", "b"]), return_uniques=True)
    assert labels.tolist() == [0, 1, 0] and uniques.tolist() == ["b", "a"]
    grouped = npg.groupby({"k": np.array([3, 3, 7]), "x": a}, "k").sum()
    assert grouped["k"].tolist() == [3, 7] and grouped["x"].tolist() == [3.0, 5.0]
    # dates and durations are answered by the numpy implementation as well
    dates = np.array(["2020-01-01", "2020-01-03", "2021-01-01"], dtype="M8[D]")
    assert npg.aggregate(group_idx, dates, func="mean")[0] == np.datetime64("2020-01-02")
    print("ok")
    """
)


_SCRIPT_WITHOUT_PANDAS_AND_POLARS = textwrap.dedent(
    """
    import sys

    # python's own mark of a package that cannot be imported
    sys.modules.update(pandas=None, polars=None)

    import numpy_groupies as npg
    from numpy_groupies.validation import GROUPBY_KEY_NOT_TAKEN, LABEL_KEYS_LENGTHS

    for blocked in ("pandas", "polars"):
        try:
            __import__(blocked)
        except ImportError:
            pass
        else:
            raise AssertionError(f"{blocked} should have been blocked")

    # the groupby of a mapping, its keys checked against its rows and refused in the words of the package
    grouped = npg.groupby({"k": [0, 0, 1], "x": [1.0, 2.0, 3.0]}, "k").sum()
    assert grouped["k"].tolist() == [0, 1] and grouped["x"].tolist() == [3.0, 3.0]
    refused = [
        ({"x": [1.0, 2.0]}, [[0, 0, 1]], ValueError, LABEL_KEYS_LENGTHS.format(length=3, n_rows=2)),
        ({"x": [1.0, 2.0]}, ("u", "v"), KeyError, GROUPBY_KEY_NOT_TAKEN.format(key=("u", "v"))),
    ]
    for data, by, error, message in refused:
        try:
            npg.groupby(data, by).size()
        except error as refusal:
            assert message in str(refusal), refusal
        else:
            raise AssertionError(f"{by!r} should have been refused")
    print("ok")
    """
)


@pytest.mark.parametrize(
    ("blocked", "script"),
    [
        pytest.param(("numpy",), _SCRIPT_WITHOUT_NUMPY, id="numpy"),
        pytest.param(("numba",), _SCRIPT_WITHOUT_NUMBA, id="numba"),
        pytest.param(("pandas", "polars"), _SCRIPT_WITHOUT_PANDAS_AND_POLARS, id="pandas and polars"),
    ],
)
def test_import_and_aggregate_without(tmp_path, blocked, script):
    (tmp_path / "sitecustomize.py").write_text(compose_import_blocker(*blocked))
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,  # the returncode is asserted below, with stderr in the message
        cwd=Path(__file__).parents[2],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
