"""Temporal values along an axis and with labels of more dimensions, against
the group loop slice by slice or cell by cell, in refused and answered
lists parted at collection by the tables of the package (``_is_refused``).
"""

from functools import partial

import numpy as np
import pytest

from numpy_groupies.functions import has_count_result, has_flag_result, has_one_result_per_item, has_position_result
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.registry import function_names
from numpy_groupies.temporal import NAT_TICK as NAT
from numpy_groupies.temporal import TEMPORAL_DATETIME_REJECTED, TEMPORAL_TIMEDELTA_REJECTED
from numpy_groupies.tests.helpers import assert_refuses_alike, not_purepy, numba_only

pytestmark = not_purepy("the pure python backend knows no datetime64 or timedelta64 values")

# without a fill the numba kernels take the temporal values as they are; a
# fill that is a number sends the call to the ticks.  A dtype of numbers is
# one of a position and a count alone: an answer of the values keeps theirs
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
# the dimensions of the values along an axis
_TWO_D, _ONE_D = "2-D", "1-D"


def _is_refused(func, call, kind):
    """Whether the rule refuses ``func`` with the call ``call`` for values of ``kind``:
    what numpy refuses, a fill or dtype of a flag that is no flag, a dtype of numbers
    of an answer of the values (of sort and topk any dtype)."""
    rejected = TEMPORAL_DATETIME_REJECTED if np.dtype(kind).kind == "M" else TEMPORAL_TIMEDELTA_REJECTED
    if func.removeprefix("nan") in rejected:
        return True
    if has_flag_result(func):
        # a dtype of bool alone (validation.check_requested_dtype), and a fill
        # a bool holds (validation.resolve_result_fill_number)
        return "dtype" in CALLS[call] or CALLS[call].get("fill_value", 0) not in (0, 1)
    # (the collecting function answers objects, whatever the dtype)
    return "dtype" in CALLS[call] and not (has_position_result(func) or has_count_result(func) or func == "array")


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
# dimensions and the comparison with the reference ask for all of them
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


def _calls_along_axis(func, call, kind, dims=_TWO_D):
    """The calls of ``func`` along an axis of values of ``kind``: the values,
    the labels, the axis and the keywords - of values of two dimensions along
    every one of ``AXES``, or of values of one dimension, with a skipped label
    and without."""
    a = _values(kind)
    if dims == _TWO_D:
        setups = [(a, *axes) for axes in AXES]
    else:
        setups = [(a[0], np.array([0, -1, 2, 2]), 0, 3), (a[1], np.array([1, 1, 0, 0]), -1, 2)]
    for values, group_idx, axis, size in setups:
        kwargs = _kwargs(func, call)
        kwargs["skip_negative_idx"] = bool((group_idx < 0).any())
        if not has_one_result_per_item(func):
            kwargs["size"] = size
        yield values, group_idx, axis, kwargs


def _assert_same_answer(actual, desired):
    actual, desired = np.asarray(actual), np.asarray(desired)
    assert actual.dtype == desired.dtype
    assert actual.shape == desired.shape
    # (the answers of 'array' are arrays themselves)
    assert repr(actual.tolist()) == repr(desired.tolist())


def _labels(skip):
    """A row of labels per output dimension of a size (3, 2), with a
    negative label in no cell where rows are skipped."""
    labels = np.array([[0, 1, 1, 0, 2, 2, 0], [0, 0, 1, 1, 0, 1, 1]])
    if skip:
        labels[1, 3] = -1
    return labels


def _has_no_place_in_matrix(func):
    """Whether a matrix of groups has no place for the answer of ``func``: an
    answer per value, and the topk, whose rows of k values it would need."""
    return func == "topk" or has_one_result_per_item(func)


_NO_PLACE_IN_MATRIX = [row for row in _ANSWERED_BY_RULE if _has_no_place_in_matrix(row[0])]
_ANSWERED_BY_LABELS = [row for row in _ANSWERED_BY_RULE if not _has_no_place_in_matrix(row[0])]


@pytest.mark.parametrize(("func", "call", "kind"), _ANSWERED_BY_LABELS)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_answer_as_reference(impl, func, call, kind, order, skip):
    # a row of labels per output dimension names the cell of the answer, as
    # the group loop names it - in either order of the cells, and a row with a
    # negative label in no cell
    labels = _labels(skip)
    a = _values(kind).ravel()[:7]
    kwargs = {**_kwargs(func, call), "size": (3, 2), "order": order, "skip_negative_idx": skip}
    actual = impl.aggregate(labels, a, func=func, **kwargs)
    desired = aggregate_ref(labels, a, func=func, **kwargs)
    _assert_same_answer(actual, desired)


@pytest.mark.parametrize(("func", "call", "kind"), _REFUSED_BY_RULE + _NO_PLACE_IN_MATRIX)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("skip", [False, True], ids=["all labels", "skipped label"])
def test_labels_of_more_dimensions_refuse_as_reference(impl, func, call, kind, order, skip):
    # the call the rule refuses is refused as the group loop refuses it, in
    # its words - a dtype of the topk, which it takes none of, as well;
    # so is an answer per value, which has no place in a matrix of groups, and
    # the topk, which has no place for its k there
    labels = _labels(skip)
    a = _values(kind).ravel()[:7]
    kwargs = {**_kwargs(func, call), "size": (3, 2), "order": order, "skip_negative_idx": skip}
    assert_refuses_alike(
        partial(impl.aggregate, labels, a, func=func, **kwargs),
        partial(aggregate_ref, labels, a, func=func, **kwargs),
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


# (the native kernel is asked with the fill alone: a dtype of numbers the
# running answers refuse anyway)
_REFUSED_RUNNING, _ANSWERED_RUNNING = _sweep(
    ["cumsum", "nancumsum", "cummax", "cummin", "nancummax", "nancummin"],
    [call for call in CALLS if CALLS[call] and "dtype" not in CALLS[call]],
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
    desired = impl.aggregate(group_idx, a, func=func, **native)
    actual = impl.aggregate(group_idx, a, func=func, **ticks)
    assert actual.shape == group_idx.shape
    np.testing.assert_array_equal(actual.view(np.int64), desired.view(np.int64))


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


# every backend against the reference, along an axis of values of two
# dimensions and of one - the topk needs a flat group index, which an
# axis of values of two dimensions does not make (refused in ``test_topk``)
_DIMS = (_TWO_D, _ONE_D)
_ANSWERED_AS_REFERENCE = [
    (*row, dims) for row in _ANSWERED_BY_RULE for dims in _DIMS if row[0] != "topk" or dims == _ONE_D
]
_REFUSED_AS_REFERENCE = [(*row, dims) for row in _REFUSED_BY_RULE for dims in _DIMS]


@pytest.mark.parametrize(("func", "call", "kind", "dims"), _ANSWERED_AS_REFERENCE)
def test_along_axis_answers_as_reference(impl, func, call, kind, dims):
    # every backend answers what the group loop answers slice by slice, along
    # an axis of values of two dimensions and of one
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind, dims):
        desired = aggregate_ref_along_axis(group_idx, a, func=func, axis=axis, **kwargs)
        _assert_same_answer(impl.aggregate(group_idx, a, func=func, axis=axis, **kwargs), desired)


@pytest.mark.parametrize(("func", "call", "kind", "dims"), _REFUSED_AS_REFERENCE)
def test_along_axis_refuses_as_reference(impl, func, call, kind, dims):
    # every backend refuses what the group loop refuses, in its words
    for a, group_idx, axis, kwargs in _calls_along_axis(func, call, kind, dims):
        assert_refuses_alike(
            partial(impl.aggregate, group_idx, a, func=func, axis=axis, **kwargs),
            partial(aggregate_ref_along_axis, group_idx, a, func=func, axis=axis, **kwargs),
        )


@numba_only("out= is an argument of the numba backend")
def test_along_axis_answers_into_out(impl):
    # the answer of the flat call is written into the array the caller hands
    a = _values("M8[s]")
    out = np.empty((3, 3), dtype=a.dtype)
    actual = impl.aggregate(np.array([0, 0, 1, 1]), a, func="nanmax", axis=1, size=3, out=out)
    assert actual is out
    np.testing.assert_array_equal(out, impl.aggregate(np.array([0, 0, 1, 1]), a, func="nanmax", axis=1, size=3))
