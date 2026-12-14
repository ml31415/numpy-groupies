"""The rule of the fill value and the dtype, the same in every backend (#249),
and the fill checked before the input (#256).

Every call of the sweep is measured against the group loop of the reference:
where the loop refuses it, every backend refuses it with the same exception in
the same words; where the loop answers, every backend gives the same answer.
The loop and the backends share the rule book of the package
(``numpy_groupies.validation``), whose rules and words are pinned in
``test_validation``, so no word of a refusal is written down here.

Without ``dtype=`` the dtype of the answer is derived from the values and the
fill: a fraction takes the integers of a sum or of a value handed out to
floats.  With ``dtype=`` the fill is a value of that dtype, and the dtype one
of the kind of the answer, refused before anything is computed.  The fill, the
dtype and the arguments of a function of its own come before the input.
"""

import numpy as np
import pytest

from numpy_groupies import npg_numba, npg_numpy
from numpy_groupies.reference import aggregate_ref, aggregate_ref_along_axis
from numpy_groupies.tests.helpers import is_numba, is_purepy

GROUP_IDX = np.array([0, 0, 2])
INTS = np.array([1, 2, 3])
INTS8 = INTS.astype(np.int8)
FLOATS = np.array([1.0, 2.0, 3.0])
DATES = INTS.astype("M8[D]")
DURATIONS = INTS.astype("m8[s]")
STRINGS = np.array(["a", "bb", "c"])
NEGATIVE = np.array([0, -1, 2])


def _calls(values, group_idx=GROUP_IDX, **common):
    """Calls of every set of keywords handed over, on the same labels and values."""

    def calls(*keywords):
        return [(group_idx, values, {**common, **kw}) for kw in keywords]

    return calls


# the calls of the sweep - labels, values and keywords, nothing about the
# answer: the reference says what it is
_CALLS = [
    # a fill of another type than the dtype asked for, or out of its range
    *_calls(INTS)(
        {"func": "sum", "fill_value": 1.5, "dtype": np.int64},
        {"func": "sum", "fill_value": 300, "dtype": np.int8},
        {"func": "sum", "fill_value": -1, "dtype": np.uint8},
        {"func": "nansum", "fill_value": 300, "dtype": np.int8},
        {"func": "sum", "fill_value": 100, "dtype": np.int8},
        {"func": "sum", "fill_value": 1, "dtype": np.float32},
        {"func": "max", "fill_value": -128, "dtype": np.int8},
        # a dtype in another spelling is named as numpy names it
        {"func": "sum", "fill_value": 300, "dtype": "i1"},
        {"func": "sum", "fill_value": 1j, "dtype": "f4"},
        # None fills the collecting function alone
        {"func": "sum", "fill_value": None},
    ),
    *_calls(FLOATS)(
        {"func": "mean", "fill_value": 1j, "dtype": np.float32},
        {"func": "mean", "fill_value": 1.5, "dtype": np.complex128},
        {"func": "max", "fill_value": "x"},
        {"func": "max", "fill_value": b"1.5"},
        {"func": "sum", "fill_value": 5 + 0j},
    ),
    # the derived dtype: a nan holds no integer, 300 no int8, a fraction
    # takes the integers to floats
    *_calls(INTS)({"func": "sum", "fill_value": np.nan}),
    *_calls(INTS8)({"func": "max", "fill_value": 300}),
    *[
        (GROUP_IDX, values, {"func": func, "fill_value": fill_value})
        for func in ("sum", "prod", "first", "last", "min", "max", "nansum", "nanmax")
        for values in (INTS, INTS8)
        for fill_value in (1.5, 0.1)
    ],
    # a python integer beyond 64 bits fills floats as the float it is
    *[(GROUP_IDX, FLOATS, {"func": func, "fill_value": 2**70}) for func in ("mean", "median", "var", "sum", "max")],
    # the dtype against the kind of the answer, and the default of a position
    *_calls(INTS)(
        {"func": "argmax", "dtype": np.uint8},
        {"func": "argmax", "dtype": np.float64},
        {"func": "argmax", "dtype": np.int32},
        {"func": "argmin", "fill_value": 255, "dtype": np.uint8},
        {"func": "nanargmin", "dtype": "m8[s]"},
        {"func": "len", "dtype": "m8[s]"},
        {"func": "len", "fill_value": True, "dtype": np.int16},
        {"func": "nunique", "dtype": np.float64},
        {"func": "nanlen", "dtype": np.float32},
        {"func": "any", "dtype": np.int64},
        {"func": "nanany", "dtype": np.int8},
        {"func": "sum", "dtype": bool},
        {"func": "sum", "dtype": "U3"},
        {"func": "sum", "dtype": "M8[D]"},
    ),
    *_calls(FLOATS)({"func": "max", "dtype": "m8[s]"}),
    # the fill of a flag
    *_calls(INTS)(
        {"func": "any", "fill_value": 2.0},
        {"func": "allnan", "fill_value": 1.0},
        {"func": "any", "fill_value": -1},
        {"func": "nanall", "fill_value": 2},
        {"func": "all", "fill_value": 0.5, "dtype": bool},
        {"func": "any", "fill_value": 1},
        {"func": "all", "fill_value": np.True_, "dtype": bool},
        {"func": "anynan", "fill_value": False},
    ),
    # dates and durations
    *_calls(DATES)(
        {"func": "argmax", "dtype": np.uint8},
        {"func": "len", "dtype": "M8[D]"},
        {"func": "max", "fill_value": 1.5, "dtype": np.int64},
    ),
    *_calls(DATES)(
        {"func": "max", "fill_value": np.datetime64(5, "D")},
        {"func": "max", "fill_value": np.timedelta64(5, "s")},
        {"func": "argmax", "dtype": np.int32},
        {"func": "len", "dtype": np.int16},
        {"func": "any", "fill_value": 2.0},
    ),
    *_calls(DURATIONS)(
        {"func": "max", "dtype": "M8[s]"},
        {"func": "sum", "fill_value": np.timedelta64(5, "s")},
        {"func": "argmax", "fill_value": np.timedelta64(5, "s")},
    ),
    # (the loop answers a group of dates without a value with the epoch where
    # the backends say NaT, and writes no tick of a date into a dtype of
    # numbers (#278); it reads no number as the fill of dates (#263), seeds no
    # running extreme of dates (#264) and holds no date in an object dtype
    # (#265) - those calls are left out)
    # strings: handed out in a dtype of strings as wide as they are
    *_calls(STRINGS)(
        {"func": "first", "fill_value": 0},
        {"func": "first", "dtype": "U1"},
        {"func": "first", "dtype": "U5", "fill_value": "zz"},
        {"func": "first", "dtype": np.float64},
        {"func": "len", "dtype": "U5"},
    ),
    # (the loop orders no strings: no min and no max of them (#279))
    # a call wrong twice: the fill, the dtype and the arguments of the
    # function come before the input
    *_calls(FLOATS[:2])(
        {"func": "argmax", "fill_value": 2.0},
        {"func": "len", "fill_value": 2.0},
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
        {"func": "any", "dtype": np.int64},
        {"func": "quantile", "q": 2},
        {"func": "nanpercentile", "q": 200},
        {"func": "topk", "k": -1},
        {"func": "argmax", "fill_value": 2.0, "skip_negative_idx": True},
        {"func": np.ptp, "fill_value": 1.5, "dtype": np.int64},
        {"func": lambda values: values.max(), "fill_value": 1.5, "dtype": np.int64},
        {"func": "array", "fill_value": 1.5, "dtype": np.int64},
        # the input alone
        {"func": "sum"},
    ),
    *_calls(FLOATS, NEGATIVE)(
        {"func": "argmax", "fill_value": 2.0},
        {"func": "quantile", "method": "cubic"},
        {"func": "sum"},
    ),
    *_calls(INTS, NEGATIVE)(
        {"func": "sum", "fill_value": 300, "dtype": np.int8},
        {"func": lambda values: values.max(), "fill_value": 1.5, "dtype": np.int8, "skip_negative_idx": True},
    ),
    *_calls(FLOATS, np.array([0, 1, 5]))(
        {"func": "argmax", "fill_value": 2.0, "size": 3},
        {"func": "sum", "size": 3},
    ),
    *_calls(np.array([], dtype=float), np.array([], dtype=int))({"func": "argmax", "fill_value": 2.0}),
    *_calls(FLOATS, np.array([[0, -1, 1], [0, 0, 1]]))({"func": "argmax", "fill_value": 2.0, "size": (2, 2)}),
    # a list of values has no dtype before its validation: the kind of a fill
    # is asked after its length
    *_calls([1.0, 2.0])(
        {"func": "argmax", "fill_value": 2.0},
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
    ),
    *_calls([1.0, 2.0, 3.0])(
        {"func": "sum", "fill_value": np.datetime64(1, "D")},
        {"func": "argmax", "fill_value": np.datetime64(1, "D")},
    ),
    *_calls(["a", "bb", "c"])({"func": "first", "dtype": "U1"}),
]

# the calls along an axis, measured against the loop of the slices
_CALLS_ALONG_AXIS = [
    (GROUP_IDX, np.ones((2, 4)), {"func": "argmax", "fill_value": 2.0, "axis": 1}),
    (GROUP_IDX, np.ones((4, 2)), {"func": "len", "dtype": np.float64, "axis": 0}),
    (GROUP_IDX, np.ones((2, 3)), {"func": "sum", "fill_value": 1.5, "axis": 1}),
]


def _named(value):
    """The id of a parameter: values by their dtype, a function by its name."""
    if isinstance(value, np.ndarray):
        return f"{value.dtype}{list(value.shape)}"
    return str(getattr(value, "__name__", value))


def _call_id(call):
    group_idx, values, kwargs = call
    words = [f"{key}={getattr(value, '__name__', value)!r}" for key, value in kwargs.items()]
    values_word = f"list{len(values)}" if isinstance(values, list) else f"{values.dtype}{values.shape}"
    return f"{values_word}-{np.shape(group_idx)}-" + ",".join(words)


def _outcome(call):
    """The answer of a call, or the exception it raises."""
    try:
        return call(), None
    except NotImplementedError:
        raise
    except Exception as err:  # noqa: BLE001 - the refusal is what is measured
        return None, err


def _assert_does_what_the_reference_does(impl, measure, backend):
    """The backend refuses what ``measure`` refuses, in the same words, and
    answers what it answers."""
    want, want_error = _outcome(measure)
    if want_error is not None:
        with pytest.raises(type(want_error)) as raised:
            backend()
        assert type(raised.value) is type(want_error)
        assert str(raised.value) == str(want_error)
        return
    got = backend()
    np.testing.assert_array_equal(np.asarray(got, dtype=want.dtype), want)
    if not is_purepy(impl):
        assert np.asarray(got).dtype == want.dtype


@pytest.mark.parametrize("call", _CALLS, ids=_call_id)
def test_backend_does_what_the_reference_does(impl, call):
    """Every backend refuses what the group loop refuses, with the same
    exception in the same words, and answers what it answers."""
    group_idx, values, kwargs = call
    _assert_does_what_the_reference_does(
        impl,
        lambda: aggregate_ref(group_idx, values, **kwargs),
        lambda: impl.aggregate(group_idx, values, **kwargs),
    )


@pytest.mark.parametrize("call", _CALLS_ALONG_AXIS, ids=_call_id)
def test_backend_along_an_axis_does_what_the_reference_does(impl, call):
    """The same along an axis, against the loop of the slices."""
    group_idx, values, kwargs = call
    _assert_does_what_the_reference_does(
        impl,
        lambda: aggregate_ref_along_axis(group_idx, values, **kwargs),
        lambda: impl.aggregate(group_idx, values, **kwargs),
    )


@pytest.mark.parametrize(
    ("values", "kwargs", "error"),
    [
        (INTS, {"func": "sum", "fill_value": 1.5, "dtype": np.int64}, TypeError),
        (INTS, {"func": "sum", "fill_value": 300, "dtype": np.int8}, ValueError),
        (INTS, {"func": "argmax", "dtype": np.float64}, TypeError),
        (INTS, {"func": "any", "fill_value": 2}, ValueError),
        (FLOATS[:2], {"func": "argmax", "fill_value": 2.0}, TypeError),
    ],
    ids=_named,
)
def test_reference_refuses_at_all(values, kwargs, error):
    """The sweep measures against the loop: a loop that took every call would
    let it pass for nothing.  A few calls it has to refuse."""
    with pytest.raises(error):
        aggregate_ref(GROUP_IDX, values, **kwargs)


# the functions whose result the derivation widens for a fill it does not
# hold - a result of flags holds a flag: the values handed out are bools
_WIDENED_CALLS = [
    (func, values)
    for func in ("sum", "prod", "first", "last", "min", "max", "nansum", "nanprod", "nanfirst", "nanlast", "nanmin")
    for values in (INTS, INTS8, INTS.astype(np.uint64), np.array([True, False, True]))
    if values.dtype != bool or func.removeprefix("nan") in ("sum", "prod")
]


@pytest.mark.parametrize(("func", "values"), _WIDENED_CALLS, ids=_named)
@pytest.mark.parametrize("fill_value", [1.5, 0.1, 2.0, True, 7])
def test_derived_dtype_widens_for_fill_alike(impl, func, values, fill_value):
    """Without ``dtype=`` a fraction takes a result of integers to floats in
    every backend - the numba backend used to cut it to an integer.  The
    values are the ones of the group loop; the dtype is the one of the numpy
    backend, which climbs the ladder of the sums the loop knows nothing of."""
    want = aggregate_ref(GROUP_IDX, values, func=func, fill_value=fill_value)
    got = impl.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value)
    np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), want.astype(np.float64))
    if not is_purepy(impl):
        assert np.asarray(got).dtype == npg_numpy.aggregate(GROUP_IDX, values, func=func, fill_value=fill_value).dtype


def test_widened_answer_into_out():
    """The widened answer of the numba backend is the one its ``out=`` takes."""
    out = np.empty(3)
    got = npg_numba.aggregate(GROUP_IDX, INTS, func="sum", fill_value=1.5, out=out)
    assert got is out
    np.testing.assert_array_equal(out, aggregate_ref(GROUP_IDX, INTS, func="sum", fill_value=1.5))


@pytest.mark.parametrize("fill_value", [100, 200])
def test_derived_dtype_counts_the_rows_in_groups(request, impl, fill_value):
    """The sum of flags climbs its ladder with the number of the rows in
    groups - the skipped ones are in none - and refuses a fill the dtype it
    climbed to does not hold, as the numpy backend does: 120 rows hold in
    int8, 130 would not.  The ladder is the package's own, so the numpy
    backend is the measure here, not the loop."""
    if is_numba(impl):
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="numba counts the skipped rows for the ladder (#274)")
        )
    group_idx = np.r_[np.zeros(120, int), -np.ones(10, int)]
    values = np.ones(130, bool)
    kwargs = {"func": "sum", "size": 2, "skip_negative_idx": True, "fill_value": fill_value}
    _assert_does_what_the_reference_does(
        impl,
        lambda: npg_numpy.aggregate(group_idx, values, **kwargs),
        lambda: impl.aggregate(group_idx, values, **kwargs),
    )
