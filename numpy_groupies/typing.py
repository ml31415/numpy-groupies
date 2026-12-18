"""The types the implementations of the package speak in.

The aliases name the values that travel through the dispatchers in one
place, so modules that only need a type can import it under
``TYPE_CHECKING`` without pulling in numpy. The one value without a type of
its own - the default-fill marker - lives in ``validation``.

Despite the name this module does not shadow the stdlib ``typing``: the
imports of the package are absolute.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from numpy_groupies.validation import DefaultFillMarker

# an array of any dtype, or the one python scalar standing for that value
# repeated over every label
AValue: TypeAlias = npt.NDArray[np.generic] | int | float | complex | np.bool_

# numbers mostly, bools for 'all'/'any', objects for 'array'
AResult: TypeAlias = npt.NDArray[np.generic]

# a bool is an int, a np.bool_ is neither an int nor an np.number
AScalar: TypeAlias = float | int | complex | np.number | np.bool_

# what a group without a value is filled with: a number, a date or a duration
# (which numpy types as no number), or a string for a result of strings
AFillScalar: TypeAlias = AScalar | np.datetime64 | np.timedelta64 | str

# a scalar fill, the default-fill marker, None, or a sequence for object results
AFillValue: TypeAlias = "AFillScalar | None | Sequence[AScalar] | DefaultFillMarker"

# the memory layout of the output, as every signature spells it
RavelOrder: TypeAlias = Literal["C", "F"]


class ValidatedInput(NamedTuple):
    """The input of a call, validated and flattened for an operation."""

    # the raveled labels
    group_idx: npt.NDArray[np.integer]
    # the values - possibly the one python scalar that stands for all of them
    a: AValue
    # the number of the groups of the flat result
    flat_size: int
    # the number of dimensions of the labels (along an axis: of the values)
    ndim_idx: int
    # the size of the result, shaped where the result is
    size: int | tuple[int, ...] | npt.NDArray[np.integer]
    # the shape an arg reduction along an axis unravels its positions with
    unravel_shape: tuple[int, ...] | None
