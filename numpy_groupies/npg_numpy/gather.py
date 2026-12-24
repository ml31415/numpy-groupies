"""Gather aggregated results back onto the input positions."""

from typing import Any

import numpy as np
import numpy.typing as npt

from numpy_groupies.inputs import cast_into_native_order
from numpy_groupies.typing import AResult
from numpy_groupies.validation import INTEGER_KINDS, check_indices_in_range


def gather_rows(ret: npt.NDArray[np.generic], group_idx: npt.NDArray[np.integer]) -> npt.NDArray[np.generic]:
    """``ret[group_idx]``, with an index that names no row of ``ret`` refused in the words of the package
    (``check_indices_in_range``) instead of numpy's ``IndexError``."""
    try:
        # fancy indexing is unannotated in numpy, the result is the same dtype as ret
        gathered: npt.NDArray[np.generic] = ret[group_idx]
    except IndexError as error:
        index_error = error
    else:
        return gathered
    # numpy checks the bounds as it gathers: the labels are read again only on the way to the refusal, and an
    # IndexError of another cause (labels that are no integers, a result of no dimension) stays numpy's
    labels = np.asarray(group_idx)
    if ret.ndim and labels.dtype.kind in INTEGER_KINDS:
        check_indices_in_range(labels, ret.shape[0])
    raise index_error


def unpack(group_idx: npt.NDArray[np.integer], ret: AResult | list[Any]) -> AResult:
    """Uncompress an aggregate to the size of group_idx, equivalent to
    ret[group_idx]; an index that names no group of ``ret`` is refused (``check_indices_in_range``)."""
    # the pure python result is a list, gathered like any other sequence
    ret_array = ret if isinstance(ret, np.ndarray) else np.asarray(ret)
    # the result in native byte order, as the values of aggregate()
    return gather_rows(cast_into_native_order(ret_array), group_idx)
