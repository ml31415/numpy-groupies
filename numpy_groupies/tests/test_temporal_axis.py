"""Temporal values along an axis and with labels of more dimensions (#250).

The engine of the temporal values knows one row of labels beside one row of
values: its corrections of the NaT and of the ticks are made on them.  A call
along an axis, or with a row of labels per output dimension, has to answer what
the one-dimensional calls answer - slice by slice, or on the labels combined
into one row - for every function, with the fill and the dtype that send it to
the ticks as well as without them.  The one-dimensional calls are the measure:
they are the ones the rest of the suite pins.

The calls the rule refuses and the calls that answer are parted once, at the
collection, by the tables of the package (``_is_refused``), and each kind is
measured in a test of its own: a refused call has to be refused as the measure
refuses it, in its words, and an answered one answered alike.
"""

from functools import partial

import numpy as np
import pytest

import numpy_groupies as npg
from numpy_groupies import npg_numba
from numpy_groupies.functions import answers_flag, answers_one_per_item
from numpy_groupies.registry import function_names
from numpy_groupies.temporal import TEMPORAL_DATETIME_REJECTED, TEMPORAL_TIMEDELTA_REJECTED
from numpy_groupies.tests.helpers import assert_refuses_alike, impl_name, is_numba
from numpy_groupies.validation import VALUES_DTYPE_FUNCTIONS

pytestmark = pytest.mark.usefixtures("skip_purepy")

NAT = np.iinfo(np.int64).min

# without a fill and a dtype the numba kernels take the temporal values as they
# are; a fill that is a number and a dtype send the call to the ticks
CALLS = {
    "default": {},
    "fill": {"fill_value": 5},
    "fill0": {"fill_value": 0},
    "dtype": {"dtype": np.int64},
}

# the temporal values: dates and durations
KINDS = ["M8[s]", "m8[s]"]

# the labels along the axis, the axis and the size - the last with a skipped
# negative label
AXES = [
    (np.array([0, 0, 1, 1]), -1, 3),
    (np.array([0, 1, 1]), 0, 2),
    (np.array([0, -1, 2, 2]), 1, 3),
]


def _is_refused(func, call, kind):
    """Whether the rule refuses ``func`` with the arguments of the call named
    ``call`` for temporal values of ``kind``, before a label or an axis is
    read: what numpy refuses of dates or of durations, a fill and a dtype of a
    flag that are no flag, and a dtype of the sort and the topk, which take
    none."""
    rejected = TEMPORAL_DATETIME_REJECTED if np.dtype(kind).kind == "M" else TEMPORAL_TIMEDELTA_REJECTED
    if func.removeprefix("nan") in rejected:
        return True
    if answers_flag(func):
        # a dtype of bool alone (validation.check_requested_dtype), and a fill
        # a bool holds (validation.check_fill_of_result)
        return "dtype" in CALLS[call] or CALLS[call].get("fill_value", 0) not in (0, 1)
    return "dtype" in CALLS[call] and func in VALUES_DTYPE_FUNCTIONS


def _sweep(funcs, calls=tuple(CALLS)):
    """The rows of a sweep - a function, a call and a kind of temporal values,
    by their names - parted into the ones the rule refuses and the ones that
    answer."""
    parted = {True: [], False: []}
    for func in funcs:
        for call in calls:
            for kind in KINDS:
                parted[_is_refused(func, call, kind)].append((func, call, kind))
    return parted[True], parted[False]


# the rows of the sweep of every function, parted once: the labels of more
# dimensions and the comparison with the numpy backend ask for all of them
_REFUSED_BY_RULE, _ANSWERED_BY_RULE = _sweep(function_names())


def _values(kind):
    """Values of three rows and four columns, with NaT at the start, the
    middle and the end of a row."""
    ticks = np.arange(12).reshape(3, 4) * 3 % 11
    ticks[1, 0] = ticks[2, 3] = ticks[0, 2] = NAT
    return ticks.view(kind)


def _kwargs(func, call):
    kwargs = dict(CALLS[call])
    if "quantile" in func:
        kwargs["q"] = 0.3
    elif "percentile" in func:
        kwargs["q"] = 30
    elif func == "topk":
        kwargs["k"] = 2
    return kwargs


def _calls_along_axis(func, call, kind, dims="2-D"):
    """The calls of ``func`` along an axis of values of ``kind``: the values,
    the labels, the axis and the keywords - of values of two dimensions along
    every one of ``AXES``, or of values of one dimension, with a skipped label
    and without."""
    a = _values(kind)
    if dims == "2-D":
        setups = [(a, *axes) for axes in AXES]
    else:
        setups = [(a[0], np.array([0, -1, 2, 2]), 0, 3), (a[1], np.array([1, 1, 0, 0]), -1, 2)]
    for values, group_idx, axis, size in setups:
        kwargs = _kwargs(func, call)
        kwargs["skip_negative_idx"] = bool((group_idx < 0).any())
        if not answers_one_per_item(func):
            kwargs["size"] = size
        yield values, group_idx, axis, kwargs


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
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    # (the answers of 'array' are arrays themselves)
    assert repr(actual.tolist()) == repr(expected.tolist())


_REFUSED_ALONG_AXIS, _ANSWERED_ALONG_AXIS = _sweep([f for f in function_names() if f != "topk"])


@pytest.mark.parametrize(("func", "call", "kind"), _ANSWERED_ALONG_AXIS)
def test_along_axis_answers_as_slices(impl, func, call, kind):
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind):
        actual = impl.aggregate(group_idx, a, func=func, axis=axis, **kwargs)
        _assert_same_answer(actual, _by_slices(impl, group_idx, a, axis, func=func, **kwargs))


@pytest.mark.parametrize(("func", "call", "kind"), _REFUSED_ALONG_AXIS)
def test_along_axis_refuses_as_slices(impl, func, call, kind):
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind):
        assert_refuses_alike(
            partial(impl.aggregate, group_idx, a, func=func, axis=axis, **kwargs),
            partial(_by_slices, impl, group_idx, a, axis, func=func, **kwargs),
        )


def _labels(order, skip):
    """A row of labels per output dimension, and the one row of the cells'
    flat numbers they name - in either order of the memory, and a row with a
    negative label in no cell."""
    labels = np.array([[0, 1, 1, 0, 2, 2, 0], [0, 0, 1, 1, 0, 1, 1]])
    if skip:
        labels[1, 3] = -1
    in_cells = (labels >= 0).all(axis=0)
    combined = np.where(in_cells, np.ravel_multi_index(np.maximum(labels, 0), (3, 2), order=order), -1)
    return labels, combined


def _has_no_place_in_matrix(func):
    """Whether a matrix of groups has no place for the answer of ``func``: an
    answer per value, and the topk, whose rows of k values it would need."""
    return func == "topk" or answers_one_per_item(func)


_NO_PLACE_IN_MATRIX = [row for row in _ANSWERED_BY_RULE if _has_no_place_in_matrix(row[0])]
_ANSWERED_BY_LABELS = [row for row in _ANSWERED_BY_RULE if not _has_no_place_in_matrix(row[0])]


@pytest.mark.parametrize(("func", "call", "kind"), _ANSWERED_BY_LABELS)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_answer_as_combined_labels(impl, func, call, kind, order, skip):
    # a row of labels per output dimension names the cell of the answer: the
    # same as one row of the cells' flat numbers, reshaped - in either order
    # of the memory, and a row with a negative label in no cell
    labels, combined = _labels(order, skip)
    a = _values(kind).ravel()[:7]
    kwargs = {**_kwargs(func, call), "skip_negative_idx": skip}
    actual = impl.aggregate(labels, a, func=func, size=(3, 2), order=order, **kwargs)
    flat = np.asarray(impl.aggregate(combined, a, func=func, size=6, **kwargs))
    _assert_same_answer(actual, flat.reshape(3, 2, *flat.shape[1:], order=order))


@pytest.mark.parametrize(("func", "call", "kind"), _REFUSED_BY_RULE)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_refuse_as_combined_labels(impl, func, call, kind, order, skip):
    # the call the rule refuses is refused before its labels are read: as the
    # one with the combined labels is - a dtype of the topk, which it takes
    # none of, as well (#269)
    labels, combined = _labels(order, skip)
    a = _values(kind).ravel()[:7]
    kwargs = {**_kwargs(func, call), "skip_negative_idx": skip}
    assert_refuses_alike(
        partial(impl.aggregate, labels, a, func=func, size=(3, 2), order=order, **kwargs),
        partial(impl.aggregate, combined, a, func=func, size=6, **kwargs),
    )


@pytest.mark.parametrize(("func", "call", "kind"), _NO_PLACE_IN_MATRIX)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_refuse_what_has_no_place_in_matrix(impl, func, call, kind, order, skip):
    # an answer per value has no place in a matrix of groups, nor has the
    # topk a place for its k: refused in every backend as for numbers, where
    # the number of the values is not the one of the cells
    labels, _ = _labels(order, skip)
    a = _values(kind).ravel()[:7]
    kwargs = {**_kwargs(func, call), "skip_negative_idx": skip}
    assert_refuses_alike(
        partial(impl.aggregate, labels, a, func=func, size=(3, 2), order=order, **kwargs),
        partial(impl.aggregate, labels, np.arange(7.0), func=func, size=(3, 2), order=order, **kwargs),
    )


def _running_calls(call, kind, skip):
    """The labels and the values of a running answer of the ticks, and the
    keywords of the call to the ticks and of the one to the native kernel:
    that one is asked with the fill as a date or a duration, which it takes as
    it is."""
    group_idx = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    if skip:
        group_idx[[1, 5]] = -1
    a = np.array([NAT, 30, NAT, 10, 50, NAT, 20, NAT]).view(kind)
    native = {"skip_negative_idx": skip}
    if "fill_value" in CALLS[call]:
        native["fill_value"] = np.array(CALLS[call]["fill_value"]).astype(kind)[()]
    return group_idx, a, {"skip_negative_idx": skip, **CALLS[call]}, native


_REFUSED_RUNNING, _ANSWERED_RUNNING = _sweep(
    ["cumsum", "nancumsum", "cummax", "cummin", "nancummax", "nancummin"], [call for call in CALLS if CALLS[call]]
)


@pytest.mark.parametrize(("func", "call", "kind"), _ANSWERED_RUNNING)
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped labels"])
def test_running_answers_of_ticks_match_native_kernel(impl, func, call, kind, skip):
    # the running answers of the ticks carry the NaT like the kernels that take
    # the temporal values as they are: the plain ones and the running sums
    # from the first NaT of the group on, the running extremes of the nan
    # forms past it, the fill before the first value of the group and in the
    # rows of a skipped label - one row per value, none dropped
    group_idx, a, ticks, native = _running_calls(call, kind, skip)
    expected = impl.aggregate(group_idx, a, func=func, **native)
    actual = impl.aggregate(group_idx, a, func=func, **ticks)
    assert actual.shape == group_idx.shape
    np.testing.assert_array_equal(actual.view(np.int64), expected.view(np.int64))


@pytest.mark.parametrize(("func", "call", "kind"), _REFUSED_RUNNING)
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped labels"])
def test_running_refusals_of_ticks_match_native_kernel(impl, func, call, kind, skip):
    # what numpy refuses of the values is refused on the ticks as by the
    # native kernel, in its words
    group_idx, a, ticks, native = _running_calls(call, kind, skip)
    assert_refuses_alike(
        partial(impl.aggregate, group_idx, a, func=func, **ticks),
        partial(impl.aggregate, group_idx, a, func=func, **native),
    )


# the numba backend against the numpy one, along an axis of values of two
# dimensions and of one
_DIMS = ("2-D", "1-D")
_ANSWERED_AS_NUMPY_BACKEND = [
    (*row, dims) for row in _ANSWERED_BY_RULE for dims in _DIMS if row[0] != "topk" or dims == "1-D"
]
_REFUSED_AS_NUMPY_BACKEND = [
    # what the rule refuses, along an axis of values of any dimensions
    *[(*row, dims) for row in _REFUSED_BY_RULE for dims in _DIMS],
    # the topk needs a flat group index, which an axis of values of two
    # dimensions does not make
    *[(*row, "2-D") for row in _ANSWERED_BY_RULE if row[0] == "topk"],
]
# (the numba backend alone is collected: the numpy one is the measure)
_NUMBA_ALONE = pytest.mark.parametrize("impl", [npg_numba], indirect=True, ids=impl_name)


@_NUMBA_ALONE
@pytest.mark.parametrize(("func", "call", "kind", "dims"), _ANSWERED_AS_NUMPY_BACKEND)
def test_along_axis_answers_as_numpy_backend(impl, func, call, kind, dims):
    # the numba backend answers what the numpy backend answers, along an axis
    # of values of two dimensions and of one
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind, dims):
        expected = npg.aggregate_np(group_idx, a, func=func, axis=axis, **kwargs)
        _assert_same_answer(impl.aggregate(group_idx, a, func=func, axis=axis, **kwargs), expected)


@_NUMBA_ALONE
@pytest.mark.parametrize(("func", "call", "kind", "dims"), _REFUSED_AS_NUMPY_BACKEND)
def test_along_axis_refuses_as_numpy_backend(impl, func, call, kind, dims):
    # the numba backend refuses what the numpy backend refuses, in its words
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind, dims):
        assert_refuses_alike(
            partial(impl.aggregate, group_idx, a, func=func, axis=axis, **kwargs),
            partial(npg.aggregate_np, group_idx, a, func=func, axis=axis, **kwargs),
        )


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
