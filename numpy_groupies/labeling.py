"""The labelling of values: the way to the integer group labels the aggregations take.

The aggregations of the package group by non-negative integer labels: the group
of a value is the label at its position.  Real data rarely carries such labels -
it carries strings, floats, dates - so it has to be labelled first.  This module
holds that labelling:

- :func:`factorize` labels the values by their equality, densely and in the
  order of their sorted values, and answers the values of the labels as well.
- :func:`relabel_dense` relabels an already labelled vector densely, by the
  ascending order of the labels.
- :func:`combine_labels` combines several label vectors into one, every
  distinct combination getting its own id.
- :func:`label_datetime` groups the datetimes into the periods of a calendar -
  the year, the quarter, the month, the week, the day and the smaller ones.

The labelling by the *patterns* - the bytes of a string, the bits of a float -
without a sorting pass is the business of the numba backend
(:mod:`numpy_groupies.npg_numba.labeling`); it is the labelling to reach for
where the values are many and the distinct ones few.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

__all__ = ["Factorization", "combine_labels", "factorize", "label_datetime", "relabel_dense"]


class Factorization(NamedTuple):
    """The labels of the values and the values of the labels.

    ``labels`` holds the label of every value, ``uniques`` the value of every
    label - so ``uniques[labels]`` gives the original values back.
    """

    labels: npt.NDArray[np.intp]
    uniques: npt.NDArray[Any]

    @property
    def inverse(self) -> npt.NDArray[Any]:
        """The value of every label - the inverse of the labelling.

        The same array as :attr:`uniques`: the labelling maps the values to the
        labels, the inverse maps the labels back to the values.
        """
        return self.uniques


def factorize(values: npt.ArrayLike) -> Factorization:
    """Label the values densely, by their sorted order.

    The labels are the group labels the aggregations of the package take: they
    are non-negative integers, every distinct value has one of its own, and the
    values of the labels are the values themselves.

        >>> factorize(["b", "a", "b"]).labels
        array([1, 0, 1])
        >>> factorize(["b", "a", "b"]).uniques
        array(['a', 'b'], dtype='<U1')

    The values are sorted, so the labels of the values are not the order of their
    appearance - and, unlike ``pandas.factorize``, the missing values are no
    exception: a nan is a value like any other and gets a label of its own
    (numpy collapses the nans of a float array into one value, so they share
    that label).

    The values must be comparable, as they are sorted; an array of objects
    therefore needs a comparable content.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError("the values must be a 1d array.")
    uniques, labels = np.unique(arr, return_inverse=True)
    return Factorization(labels=labels.astype(np.intp, copy=False), uniques=uniques)


def relabel_dense(strata: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Relabel the strata densely, by the ascending order of their values.

        >>> relabel_dense([3, 1, 3, 2])
        array([2, 0, 2, 1])

    The labels of the answer are the positions of the strata in the sorted array
    of the distinct ones, so the labelling is dense and ordered - the order the
    aggregations of the package expect of a group index.
    """
    arr = np.asanyarray(strata)
    if arr.ndim != 1:
        raise ValueError("the strata must be a 1d array.")
    return np.unique(arr, return_inverse=True)[1].astype(np.intp, copy=False)


def combine_labels(label_arrays: Sequence[npt.ArrayLike]) -> npt.NDArray[np.int64]:
    """Combine several label vectors into a single one.

    Every distinct combination of the input labels gets its own non-negative id,
    laid out as mixed radix code over the per-column factorizations.  The ids are
    only ever used for equality and grouping, so they need neither the
    lexicographic order nor the density of a second pass over the tuples.

        >>> combine_labels([[0, 0, 1, 1], [0, 1, 0, 1]])
        array([0, 1, 2, 3])

    The columns are factorized by their sorted values, so the ids of the
    combinations are ordered by the columns - the first one the most
    significant, as the rows of a multi index are.
    """
    if len(label_arrays) == 0:
        raise ValueError("at least one label vector is needed.")
    columns: list[tuple[npt.NDArray[np.int64], int]] = []
    length: int | None = None
    for labels in label_arrays:
        arr = np.asanyarray(labels)
        if arr.ndim != 1:
            raise ValueError("the label vectors must be 1d arrays.")
        if length is None:
            length = arr.shape[0]
        elif arr.shape[0] != length:
            raise ValueError("the label vectors must have the same lengths.")
        columns.append(_dense_codes(arr))
    combined = np.zeros(length if length is not None else 0, dtype=np.int64)
    stride = 1
    # the last column is the least significant, so the ids are ordered by the
    # columns as they are given
    for codes, radix in reversed(columns):
        if radix > 1 and stride > np.iinfo(np.int64).max // radix:
            raise OverflowError("the combined labels do not fit into an int64.")
        combined += codes * stride
        stride *= radix
    return combined


def label_datetime(values: npt.ArrayLike, freq: str = "day") -> Factorization:
    """Group the datetimes into the periods of a calendar.

    The period is the one the frequency names - ``"year"``, ``"quarter"``,
    ``"month"``, ``"week"``, ``"day"``, ``"hour"``, ``"minute"``, ``"second"``,
    ``"millisecond"``, ``"microsecond"`` or ``"nanosecond"`` (``"date"`` is an
    alias of ``"day"``).  The labels are the group labels of the aggregations of
    the package, the values of the labels are the starts of the periods.

        >>> dates = np.array(["2021-05-03", "2021-05-17", "2021-06-01"], dtype="datetime64[D]")
        >>> label_datetime(dates, "month").uniques
        array(['2021-05', '2021-06'], dtype='datetime64[M]')

    The quarter starts in january, april, july and october, the week on the
    monday of the ISO week - the labels of a week are therefore the mondays,
    and a year holds 53 of them at most.

    The datetimes must be of a datetime dtype; the values of a timezone
    aware array are taken as they are, without a conversion of the zone.
    """
    arr = np.asanyarray(values)
    if arr.ndim != 1:
        raise ValueError("the datetimes must be a 1d array.")
    if arr.dtype.kind != "M":
        raise ValueError(f"the datetimes must be of a datetime dtype, got {arr.dtype!r}.")
    periods = _period_start(arr, freq)
    uniques, labels = np.unique(periods, return_inverse=True)
    return Factorization(labels=labels.astype(np.intp, copy=False), uniques=uniques)


def _dense_codes(values: npt.NDArray[np.generic]) -> tuple[npt.NDArray[np.int64], int]:
    """The dense codes of the values by their sorted order, and the number of the distinct ones.

    The codes count from zero, so the mixed radix code of the combinations
    counts from zero as well.  The numba backend codes its columns positively
    instead (:func:`numpy_groupies.npg_numba.labeling._column_codes`), which
    leaves room for a zero meaning "no code".
    """
    uniques, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.int64, copy=False), uniques.shape[0]


# the periods a datetime can be grouped into, and the unit they are floored to
_PERIOD_UNITS = {
    "year": "Y",
    "month": "M",
    "day": "D",
    "hour": "h",
    "minute": "m",
    "second": "s",
    "millisecond": "ms",
    "microsecond": "us",
    "nanosecond": "ns",
}

# the names the callers use for the periods above
_PERIOD_ALIASES = {
    "date": "day",
}


def _period_start(values: npt.NDArray[np.generic], freq: str) -> npt.NDArray[np.generic]:
    """The start of the period of every datetime."""
    name = _PERIOD_ALIASES.get(freq, freq)
    if name == "quarter":
        return _quarter_start(values)
    if name == "week":
        return _week_start(values)
    unit = _PERIOD_UNITS.get(name)
    if unit is None:
        raise ValueError(f"unknown frequency {freq!r}, known are: {', '.join(sorted(_PERIOD_UNITS))}.")
    return values.astype(f"datetime64[{unit}]")


def _quarter_start(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The first month of the quarter of every datetime."""
    months = values.astype("datetime64[M]").astype(np.int64)
    # the months since the epoch, the month of the year counted from january
    month_of_year = months % 12
    # the first month of the quarter, counted from january
    quarter_start = (month_of_year // 3) * 3
    return (months - month_of_year + quarter_start).astype("datetime64[M]")


def _week_start(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """The monday of the ISO week of every datetime."""
    days = values.astype("datetime64[D]").astype(np.int64)
    # the days since the epoch, the epoch itself a thursday
    weekday = (days + 3) % 7
    # the monday of the week, the days since the epoch
    monday = days - weekday
    return monday.astype("datetime64[D]")
