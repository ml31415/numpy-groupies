"""The gather of a result: the answer of every group, back on the input, alike in every backend."""

from functools import partial

import numpy as np
import pytest
from numba.core.dispatcher import Dispatcher

from numpy_groupies import npg_numba, npg_numpy, npg_purepy
from numpy_groupies.functions import FUNCTIONS
from numpy_groupies.gathering import bind_uaggregate
from numpy_groupies.inputs import check_not_masked
from numpy_groupies.npg_numba import gather, mt
from numpy_groupies.npg_numba.gather import _gather_1d
from numpy_groupies.npg_numpy.gather import (
    check_rows_in_no_group_filled,
    resolve_gather_dtype_and_fill,
    resolve_gather_labels,
)
from numpy_groupies.npg_numpy.labeling import Labeling
from numpy_groupies.reference import aggregate_ref
from numpy_groupies.tests.helpers import assert_refuses_alike, deselect_when, is_numba, is_purepy
from numpy_groupies.validation import DEFAULT_FILL_VALUE, check_indices_in_range


@pytest.mark.parametrize(
    ("groups", "byteorder"),
    # labels and a result of another byte order, gathered as the native ones into the native byte order
    [
        pytest.param(7, "=", id="few groups"),
        pytest.param(1000, "=", id="many groups"),
        pytest.param(7, ">", id="big-endian"),
    ],
)
def test_unpack_is_the_same(impl, rng, groups, byteorder):
    """Every backend gathers the same, over labels in shuffled order and groups of equal size."""
    group_idx = np.repeat(np.arange(groups), 20)
    rng.shuffle(group_idx)
    vals = rng.standard_normal(groups)
    group_idx = group_idx.astype(group_idx.dtype.newbyteorder(byteorder))
    vals = vals.astype(vals.dtype.newbyteorder(byteorder))
    actual = impl.unpack(group_idx, vals)
    np.testing.assert_array_equal(actual, vals[group_idx])
    if is_purepy(impl):
        # the result of the pure python implementation is a list - the gather
        # of a list is a list as well
        assert isinstance(actual, list)
    else:
        assert actual.dtype.isnative


# the doors of the gather, each called with the labels, the result and the keywords of a row below: unpack of every
# backend, the inverse of a labeling (the unpack of its uniques), and the paths of the numba gather beside its jitted
# loop - into the caller's array, fancy indexing for a result compiled code takes no values of, and the chunks of the
# parallel path


def _unpack_purepy(group_idx, ret, **kwargs):
    return npg_purepy.unpack(group_idx, ret, **kwargs)


def _unpack_numpy(group_idx, ret, **kwargs):
    return npg_numpy.unpack(group_idx, ret, **kwargs)


def _unpack_numba(group_idx, ret, **kwargs):
    return npg_numba.unpack(group_idx, ret, **kwargs)


def _inverse(group_idx, ret, **kwargs):
    return Labeling(group_idx, ret).inverse(group_idx, **kwargs)


def _unpack_into(group_idx, ret, **kwargs):
    return npg_numba.unpack_into(group_idx, ret, np.empty(group_idx.shape, ret.dtype), **kwargs)


def _unpack_object_result(group_idx, ret, **kwargs):
    return npg_numba.unpack(group_idx, ret.astype(object), **kwargs)


def _unpack_on_parallel_path(group_idx, ret, **kwargs):
    """The gather of the labels behind enough labels of the group 0 to reach the parallel path, of them alone."""
    padding = np.zeros(4 * mt.GATHER_MT_MIN_VALUES, dtype=group_idx.dtype)
    return npg_numba.unpack(np.r_[padding, group_idx], ret, **kwargs)[padding.size :]


_GATHERS = [
    pytest.param(_unpack_purepy, id="purepy"),
    pytest.param(_unpack_numpy, id="numpy"),
    pytest.param(_unpack_numba, id="numba"),
    pytest.param(_inverse, id="inverse"),
    pytest.param(_unpack_into, id="numba unpack_into"),
    pytest.param(_unpack_object_result, id="numba object result"),
    pytest.param(_unpack_on_parallel_path, id="numba parallel path", marks=pytest.mark.mt),
]

# the labels the fills below are gathered by: a row in no group between two rows of a group
_ONE_ROW_IN_NO_GROUP = np.array([1, -1, 0])


def _gathered(group_idx, ret, desired, *, id, **kwargs):
    """The row of a gather of ``ret`` by ``group_idx`` with the keywords of the call and its result checked by hand:
    the labels, the result and the gathered values positional, the rest by keyword."""
    return pytest.param(group_idx, ret, kwargs, desired, id=id)


# the gather of a row of the fills below, by the labels of a row in no group
_with_a_row_in_no_group = partial(_gathered, _ONE_ROW_IN_NO_GROUP)


# without a fill a row in no group holds the missing value of the result
_DEFAULT_FILLS = [
    _with_a_row_in_no_group(np.array([0.5, 2.0]), np.array([2.0, np.nan, 0.5]), id="floats"),
    _with_a_row_in_no_group(np.array([1 + 1j, 2.0]), np.array([2.0, complex(np.nan, np.nan), 1 + 1j]), id="complex"),
    _with_a_row_in_no_group(np.array(["x", None], dtype=object), np.array([None, np.nan, "x"], dtype=object), id="objects"),
    _with_a_row_in_no_group(
        np.array(["2021-01-02", "2021-03-04"], dtype="M8[D]"),
        np.array(["2021-03-04", "NaT", "2021-01-02"], dtype="M8[D]"),
        id="dates",
    ),
    _with_a_row_in_no_group(np.array([5, 7], dtype="m8[s]"), np.array([7, "NaT", 5], dtype="m8[s]"), id="durations"),
    # the NaT of a result of the other byte order, which unpack_into gathers into an out of that byte order
    _with_a_row_in_no_group(
        np.array([5, 7], dtype=np.dtype("m8[s]").newbyteorder()),
        np.array([7, "NaT", 5], dtype="m8[s]"),
        id="durations of the other byte order",
    ),
]
# the fill of the caller is read as a value of the result: the dtype widens for a fill it does not hold
_FILLS_OF_THE_CALLER = [
    _with_a_row_in_no_group(np.array([5, 7]), np.array([7, -1, 5]), fill_value=-1, id="integers"),
    _with_a_row_in_no_group(np.array([5, 7]), np.array([7.0, np.nan, 5.0]), fill_value=np.nan, id="nan among integers"),
    _with_a_row_in_no_group(
        np.array([5, 7], dtype=np.int8), np.array([7, 300, 5], dtype=np.int32), fill_value=300, id="300 in int8"
    ),
    _with_a_row_in_no_group(np.array([True, False]), np.array([False, True, True]), fill_value=True, id="flags"),
    _with_a_row_in_no_group(np.array(["a", "bb"]), np.array(["bb", "ccc", "a"]), fill_value="ccc", id="a longer string"),
    _with_a_row_in_no_group(
        np.array([5, 7], dtype="m8[s]"),
        np.array([7, 9, 5], dtype="m8[s]"),
        fill_value=np.timedelta64(9000, "ms"),
        id="a duration of another unit",
    ),
    _with_a_row_in_no_group(
        np.array(["2021-01-02", "2021-03-04"], dtype="M8[D]"),
        np.array(["2021-03-04", "1970-01-01", "2021-01-02"], dtype="M8[D]"),
        fill_value=0,
        id="a tick among dates",
    ),
]
# a result without a missing value takes labels without a negative one; the dtype is the one the fill decides,
# whether a row needs the fill or not
_every_row_in_a_group = partial(_gathered, np.array([1, 0, 1]))
_NO_ROW_IN_NO_GROUP = [
    _every_row_in_a_group(np.array([5, 7]), np.array([7, 5, 7]), id="integers without a fill"),
    _every_row_in_a_group(np.array(["a", "bb"]), np.array(["bb", "a", "bb"]), id="strings without a fill"),
    _every_row_in_a_group(np.array([5, 7]), np.array([7.0, 5.0, 7.0]), fill_value=0.5, id="a fill of floats"),
]


@deselect_when(
    lambda gather_labels, ret, desired: (
        (gather_labels is _unpack_purepy and ret.dtype.kind in "mMO")
        or (gather_labels is _unpack_into and desired.dtype != ret.dtype.newbyteorder("="))
    ),
    reason="the pure python backend knows no dates, durations or objects; the out of unpack_into has the dtype of "
    "ret, which refuses a fill it does not hold (test_gather_refuses)",
)
@pytest.mark.parametrize(
    ("group_idx", "ret", "kwargs", "desired"), [*_DEFAULT_FILLS, *_FILLS_OF_THE_CALLER, *_NO_ROW_IN_NO_GROUP]
)
# (the object result answers objects)
@pytest.mark.parametrize("gather_labels", [door for door in _GATHERS if door.id != "numba object result"])
def test_unpack_fills_rows_in_no_group(gather_labels, group_idx, ret, kwargs, desired):
    """A negative index is a row in no group, on every path: it holds the fill, in the dtype of the result widened
    for it."""
    actual = gather_labels(group_idx, ret, **kwargs)
    # (item by item: a nan among objects is equal to a nan here)
    np.testing.assert_equal(list(actual), list(desired))
    if not isinstance(actual, list):
        # (unpack_into keeps the byte order of the caller's out)
        assert actual.dtype.newbyteorder("=") == desired.dtype


# the result the refused gathers below gather from: two groups
_RET = np.array([10.0, 20.0])


def _refused_index(group_idx, *, id):
    """A row of labels of which one is beyond the rows of ``_RET``, refused as the package's check refuses it."""
    return pytest.param(group_idx, _RET, {}, partial(check_indices_in_range, group_idx, _RET.size), id=id)


def _refused_fill(group_idx, ret, fill_value, *, id, requested=False):
    """A row of a fill the result does not hold, refused as the fill of the gather is resolved."""
    measure = partial(resolve_gather_dtype_and_fill, ret.dtype, fill_value, requested=requested)
    return pytest.param(group_idx, ret, {"fill_value": fill_value}, measure, id=id)


# an index at or beyond the number of groups of the result names no row of it
_INDICES_OUT_OF_RANGE = [
    _refused_index(np.array([0, 2]), id="at the number of groups"),
    _refused_index(np.array([5, 0]), id="beyond the number of groups"),
    _refused_index(np.array([-3, 5]), id="beyond the number of groups, a row in no group before it"),
    _refused_index(np.array([0, 2], dtype=np.int8), id="int8"),
    _refused_index(np.array([0, 2**63], dtype=np.uint64), id="uint64 beyond int64"),
    _refused_index(np.array([2**64 - 1], dtype=np.uint64), id="the largest uint64"),
]


def _refused_without_fill(group_idx, ret, *, id):
    """A row of a result without a missing value gathered by labels with a row in no group, and no fill."""
    measure = partial(check_rows_in_no_group_filled, DEFAULT_FILL_VALUE, ret.dtype)
    return pytest.param(group_idx, ret, {}, measure, id=id)


# a result without a missing value refuses a negative index without a fill: a row in no group between the groups 0
# and 1
_A_ROW_BETWEEN_GROUPS_0_AND_1 = np.array([0, -1, 1])
_ROWS_IN_NO_GROUP_WITHOUT_FILL = [
    _refused_without_fill(_A_ROW_BETWEEN_GROUPS_0_AND_1, np.array([10, 20]), id="integers"),
    _refused_without_fill(_A_ROW_BETWEEN_GROUPS_0_AND_1, np.array([True, False]), id="flags"),
    _refused_without_fill(_A_ROW_BETWEEN_GROUPS_0_AND_1, np.array(["a", "bb"]), id="strings"),
]
# a fill of the wrong kind, and one out of the range of flags, which do not widen: a row in no group after the group 0
_A_ROW_AFTER_GROUP_0 = np.array([0, -1])
_FILLS_REFUSED = [
    _refused_fill(_A_ROW_AFTER_GROUP_0, _RET, np.datetime64(1, "s"), id="a date among floats"),
    _refused_fill(_A_ROW_AFTER_GROUP_0, np.array([10, 20]), None, id="None among integers"),
    _refused_fill(_A_ROW_AFTER_GROUP_0, np.array(["a", "bb"]), 1, id="a number among strings"),
    _refused_fill(_A_ROW_AFTER_GROUP_0, np.array([True, False]), 3, id="3 among flags"),
]
# the out of unpack_into holds the dtype of the result: a fill the others widen for is refused there
_FILLS_OUT_DOES_NOT_HOLD = [
    _refused_fill(_A_ROW_AFTER_GROUP_0, np.array([10, 20]), np.nan, requested=True, id="nan in the out of integers")
]
# labels that are no integers name no row: a float or a flag is no label, a flag no mask
_LABELS_REFUSED = [
    pytest.param(labels, _RET, {}, partial(resolve_gather_labels, labels), id=id)
    for labels, id in [(np.array([0.0, 1.0]), "floats"), (np.array([True, False]), "flags")]
]
# a masked array, also without a masked item, as the labels or as the result
_MASKED_REFUSED = [
    pytest.param(group_idx, ret, {}, partial(check_not_masked, group_idx, ret), id=id)
    for group_idx, ret, id in [
        (np.ma.array([0, 1], mask=[False, True]), _RET, "masked labels"),
        (np.array([0, 1]), np.ma.array(_RET), "masked result"),
    ]
]


def _is_answered_by_the_door(gather_labels, measure):
    """Whether a door answers a refused row: a result of objects holds any fill, a fill a dtype does not hold is
    refused by the out of unpack_into alone, where the others widen for it, and the labels the door of the parallel path
    puts others in front of are masked no more."""
    if measure.func is check_not_masked:
        return gather_labels is _unpack_on_parallel_path
    if measure.keywords.get("requested"):
        return gather_labels is not _unpack_into
    is_fill_refused = measure.func in (check_rows_in_no_group_filled, resolve_gather_dtype_and_fill)
    return gather_labels is _unpack_object_result and is_fill_refused


@deselect_when(_is_answered_by_the_door, reason="the door answers the call")
@pytest.mark.parametrize(
    ("group_idx", "ret", "kwargs", "measure"),
    [
        *_INDICES_OUT_OF_RANGE,
        *_ROWS_IN_NO_GROUP_WITHOUT_FILL,
        *_FILLS_REFUSED,
        *_FILLS_OUT_DOES_NOT_HOLD,
        *_LABELS_REFUSED,
        *_MASKED_REFUSED,
    ],
)
@pytest.mark.parametrize("gather_labels", _GATHERS)
def test_gather_refuses(gather_labels, group_idx, ret, kwargs, measure):
    """Every backend and every path of the numba gather refuses what the checks of the package refuse: an index
    beyond the rows of the result, a negative one without a fill, a fill the result does not hold, labels that are
    no integers, a masked array."""
    assert_refuses_alike(lambda: gather_labels(group_idx, ret, **kwargs), measure)


def _bind_uaggregate_of(impl):
    """The ``uaggregate`` of the backend, bound as the package binds its own."""
    return bind_uaggregate(impl.aggregate, impl.unpack, gather.gather_into if is_numba(impl) else None)


# the functions of a value per item, by name and by an alias; uaggregate answers their result as aggregate does
_FUNCTIONS_OF_A_VALUE_PER_ITEM = [
    *(name for name, spec in FUNCTIONS.items() if spec.one_per_item),
    "nancumsum",
    pytest.param(np.cumsum, id="np.cumsum"),
]


@pytest.mark.parametrize("func", _FUNCTIONS_OF_A_VALUE_PER_ITEM)
@pytest.mark.parametrize(
    "group_idx",
    # labels beyond the number of items included: the result has a row per item, not per group
    [np.array([0, 1, 0, 1]), np.array([5, 5, 7, 5])],
    ids=["labels of the items", "labels beyond the items"],
)
def test_uaggregate_answers_value_per_item_as_aggregate(impl, func, group_idx):
    """A function of a value per item has answered every item: uaggregate gives the result of aggregate, which
    the reference computes."""
    a = np.array([3.0, 1.0, 4.0, 2.0])
    actual = _bind_uaggregate_of(impl)(group_idx, a, func=func)
    np.testing.assert_array_equal(actual, aggregate_ref(group_idx, a, func=func))


@pytest.mark.mt
def test_parallel_path_is_the_same(rng):
    """The plain loop and the parallel path of the numba gather answer the same: every
    value writes one position of its own.
    """

    for n in (mt.GATHER_MT_MIN_VALUES - 1, mt.GATHER_MT_MIN_VALUES, 4 * mt.GATHER_MT_MIN_VALUES):
        group_idx = rng.integers(0, 7, size=n)
        vals = rng.standard_normal(7)
        np.testing.assert_array_equal(npg_numba.unpack(group_idx, vals), vals[group_idx])


@pytest.mark.mt
def test_parallel_path_keeps_shape_of_out(rng):
    """The gather fills every position of the caller's array and nothing beside it."""

    n = 3 * mt.GATHER_MT_MIN_VALUES + 7
    group_idx = rng.integers(0, 1000, n)
    ret = rng.random(1000)
    out = np.empty(n)
    actual = gather.unpack_into(group_idx, ret, out)
    assert actual is out
    np.testing.assert_array_equal(out, ret[group_idx])


def test_unpack_into_gathers_into_byte_order_of_out():
    """The caller's array keeps its byte order: labels and a result of another one are gathered all the same."""
    group_idx = np.array([1, 0, 1], dtype=">i8")
    ret = np.array([1.5, 2.5], dtype=">f8")
    out = np.empty(3, dtype=ret.dtype)
    assert gather.unpack_into(group_idx, ret, out) is out
    assert out.dtype == ret.dtype
    np.testing.assert_array_equal(out, ret[group_idx])


def test_parallelism_follows_model(rng):
    """The floor of the gather is within the model's margin; below it the result is the same."""
    n_threads = mt.mt_thread_count()
    if n_threads < 2:
        pytest.skip("the machine has no second thread to compare against")
    # the model of the reductions with no groups and no partial matrix: the
    # gather moves the bytes and holds no state
    ratio = mt.estimate_mt_ratio(0, n_threads, mt.GATHER_MT_MIN_VALUES, 0)
    assert ratio <= mt.MT_MAX_RATIO, "the floor of the gather is above the size the model pays for"

    # below the floor the plain loop runs - and the result is the same either
    # way, because every value writes the one position of its own
    group_idx = rng.integers(0, 10, 1000)
    vals = rng.standard_normal(10)
    out = np.empty(1000)
    gather.unpack_into(group_idx, vals, out)
    np.testing.assert_array_equal(out, vals[group_idx])


def test_gather_is_jitted():
    """The gather of the results stays jitted, as the docstring of ``unpack_into`` promises."""
    assert isinstance(_gather_1d, Dispatcher)


def test_uaggregate_gathers_collected_groups():
    """The collecting function answers an object array, whose values no
    compiled loop takes - it is gathered all the same."""
    group_idx = np.array([0, 1, 0])
    actual = npg_numba.unpack(group_idx, npg_numba.aggregate(group_idx, np.array([1.0, 2.0, 3.0]), func="array"))
    assert actual.dtype == object
    for values, desired in zip(actual, ([1.0, 3.0], [2.0], [1.0, 3.0]), strict=True):
        np.testing.assert_array_equal(values, desired)
    out = np.empty(3, dtype=object)
    assert npg_numba.unpack_into(group_idx, npg_numba.aggregate(group_idx, np.arange(3.0), func="array"), out) is out
