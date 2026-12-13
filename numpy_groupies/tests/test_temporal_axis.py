"""Temporal values along an axis and with labels of more dimensions (#250).

The engine of the temporal values knows one row of labels beside one row of
values: its corrections of the NaT and of the ticks are made on them.  A call
along an axis, or with a row of labels per output dimension, has to answer what
the one-dimensional calls answer - slice by slice, or on the labels combined
into one row - for every function, with the fill and the dtype that send it to
the ticks as well as without them.  The one-dimensional calls are the measure:
they are the ones the rest of the suite pins.
"""

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies.functions import answers_one_per_item
from numpy_groupies.registry import function_names
from numpy_groupies.tests.helpers import is_numba

pytestmark = pytest.mark.usefixtures("skip_purepy")

NAT = np.iinfo(np.int64).min

# without a fill and a dtype the numba kernels take the temporal values as they
# are; a fill that is a number and a dtype send the call to the ticks
CALLS = [
    pytest.param({}, id="default"),
    pytest.param({"fill_value": 5}, id="fill"),
    pytest.param({"fill_value": 0}, id="fill0"),
    pytest.param({"dtype": np.int64}, id="dtype"),
]

# the labels along the axis, the axis and the size - the last with a skipped
# negative label
AXES = [
    (np.array([0, 0, 1, 1]), -1, 3),
    (np.array([0, 1, 1]), 0, 2),
    (np.array([0, -1, 2, 2]), 1, 3),
]


def _values(kind):
    """Values of three rows and four columns, with NaT at the start, the
    middle and the end of a row."""
    ticks = np.arange(12).reshape(3, 4) * 3 % 11
    ticks[1, 0] = ticks[2, 3] = ticks[0, 2] = NAT
    return ticks.view(kind)


def _kwargs(func, call):
    kwargs = dict(call)
    if "quantile" in func:
        kwargs["q"] = 0.3
    elif "percentile" in func:
        kwargs["q"] = 30
    elif func == "topk":
        kwargs["k"] = 2
    return kwargs


def _answer(call, *args, **kwargs):
    """The answer of a call, or its refusal."""
    try:
        return np.asarray(call(*args, **kwargs))
    except Exception as err:  # noqa: BLE001 - the refusal is what is compared, in its words
        return err


def _by_slices(impl, group_idx, a, axis, **kwargs):
    """The answer along the axis, made of the one-dimensional answers of the
    slices beside it."""
    moved = np.moveaxis(a, axis, -1)
    # (contiguous slices, as the flat call hands its kernels - a strided view
    # compiles a kernel of its own)
    rows = [
        np.asarray(impl.aggregate(group_idx, np.ascontiguousarray(moved[index]), **kwargs))
        for index in np.ndindex(moved.shape[:-1])
    ]
    stacked = np.stack(rows).reshape(moved.shape[:-1] + rows[0].shape)
    return np.moveaxis(stacked, -1, axis)


def _assert_same_answer(actual, expected):
    if isinstance(expected, Exception) or isinstance(actual, Exception):
        # the same refusal, in the same words
        assert type(actual) is type(expected), (actual, expected)
        assert str(actual) == str(expected)
        return
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    # (the answers of 'array' are arrays themselves)
    assert repr(actual.tolist()) == repr(expected.tolist())


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("func", [f for f in function_names() if f != "topk"])
def test_along_axis_answers_as_slices(impl, func, call):
    for kind in ("M8[s]", "m8[s]"):
        a = _values(kind)
        for group_idx, axis, size in AXES:
            kwargs = _kwargs(func, call)
            kwargs["skip_negative_idx"] = bool((group_idx < 0).any())
            if not answers_one_per_item(func):
                kwargs["size"] = size
            actual = _answer(impl.aggregate, group_idx, a, func=func, axis=axis, **kwargs)
            expected = _answer(_by_slices, impl, group_idx, a, axis, func=func, **kwargs)
            _assert_same_answer(actual, expected)


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("func", function_names())
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_answer_as_combined_labels(impl, func, call, order, skip):
    # a row of labels per output dimension names the cell of the answer: the
    # same as one row of the cells' flat numbers, reshaped - in either order
    # of the memory, and a row with a negative label in no cell
    labels = np.array([[0, 1, 1, 0, 2, 2, 0], [0, 0, 1, 1, 0, 1, 1]])
    if skip:
        labels[1, 3] = -1
    in_cells = (labels >= 0).all(axis=0)
    combined = np.where(in_cells, np.ravel_multi_index(np.maximum(labels, 0), (3, 2), order=order), -1)
    for kind in ("M8[s]", "m8[s]"):
        a = _values(kind).ravel()[:7]
        kwargs = _kwargs(func, call)
        kwargs["skip_negative_idx"] = skip
        actual = _answer(impl.aggregate, labels, a, func=func, size=(3, 2), order=order, **kwargs)
        if func == "topk":
            # refused in every backend: a matrix of groups has no place for its k
            assert isinstance(actual, ValueError)
            continue
        flat = _answer(impl.aggregate, combined, a, func=func, size=6, **kwargs)
        if answers_one_per_item(func):
            # an answer per value has no place in a matrix of groups: refused
            # as for numbers, where the number of the values is not the one
            # of the cells - unless the values are refused before
            numbers = _answer(impl.aggregate, labels, np.arange(7.0), func=func, size=(3, 2), order=order, **kwargs)
            _assert_same_answer(actual, flat if isinstance(flat, Exception) else numbers)
            continue
        if not isinstance(flat, Exception):
            flat = flat.reshape(3, 2, *flat.shape[1:], order=order)
        _assert_same_answer(actual, flat)


@pytest.mark.parametrize("call", [c for c in CALLS if c.values[0]])
@pytest.mark.parametrize("func", ["cumsum", "nancumsum", "cummax", "cummin", "nancummax", "nancummin"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped labels"])
def test_running_answers_of_ticks_match_native_kernel(impl, func, call, skip):
    # the running answers of the ticks carry the NaT like the kernels that take
    # the temporal values as they are: the plain ones and the running sums
    # from the first NaT of the group on, the running extremes of the nan
    # forms past it, the fill before the first value of the group and in the
    # rows of a skipped label - one row per value, none dropped.  The kernel
    # is asked with the fill as a date or a duration, which it takes as it is
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    if skip:
        group_idx[[1, 5]] = -1
    ticks = np.array([NAT, 30, NAT, 10, 50, NAT, 20, NAT])
    for kind in ("M8[s]", "m8[s]"):
        a = ticks.view(kind)
        native = {"skip_negative_idx": skip}
        if "fill_value" in call:
            native["fill_value"] = np.array(call["fill_value"]).astype(kind)[()]
        expected = _answer(impl.aggregate, group_idx, a, func=func, **native)
        actual = _answer(impl.aggregate, group_idx, a, func=func, skip_negative_idx=skip, **call)
        if isinstance(expected, Exception) or isinstance(actual, Exception):
            _assert_same_answer(actual, expected)
            continue
        assert actual.shape == group_idx.shape
        np.testing.assert_array_equal(actual.view(np.int64), expected.view(np.int64))


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("func", function_names())
def test_along_axis_answers_as_numpy_backend(impl, request, func, call):
    # the numba backend answers what the numpy backend answers, or refuses in
    # its words - along an axis of values of two dimensions and of one; a
    # function the numpy backend has no operation for is left out
    if not is_numba(impl):
        pytest.skip("the numba backend is measured against the numpy one")
    if func == "sort" and "dtype" in call:
        # the skipped row of the ticks: the numpy backend restores it as a zero
        request.applymarker(pytest.mark.xfail(strict=True, reason="#254: numpy fills a skipped row of ticks with 0"))
    for kind in ("M8[s]", "m8[s]"):
        for a, (group_idx, axis, size) in [(_values(kind), axes) for axes in AXES] + [
            (_values(kind)[0], (np.array([0, -1, 2, 2]), 0, 3)),
            (_values(kind)[1], (np.array([1, 1, 0, 0]), -1, 2)),
        ]:
            kwargs = _kwargs(func, call)
            kwargs["skip_negative_idx"] = bool((group_idx < 0).any())
            if not answers_one_per_item(func):
                kwargs["size"] = size
            expected = _answer(npg.aggregate_np, group_idx, a, func=func, axis=axis, **kwargs)
            if isinstance(expected, NotImplementedError):
                continue
            actual = _answer(impl.aggregate, group_idx, a, func=func, axis=axis, **kwargs)
            _assert_same_answer(actual, expected)


def test_along_axis_answers_into_out(impl):
    # the answer of the flat call is written into the array the caller hands
    if not is_numba(impl):
        pytest.skip("out= is an argument of the numba backend")
    a = _values("M8[s]")
    out = np.empty((3, 3), dtype=np.int64)
    got = impl.aggregate(np.array([0, 0, 1, 1]), a, func="nanmax", axis=1, size=3, dtype=np.int64, out=out)
    assert got is out
    np.testing.assert_array_equal(
        out, impl.aggregate(np.array([0, 0, 1, 1]), a, func="nanmax", axis=1, size=3, dtype=np.int64)
    )
