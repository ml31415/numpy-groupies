# Rules and decisions

The rules every implementation of `aggregate()` follows, and the decisions behind them. The [function reference](functions.md) describes what each function does; this page states what holds across all of them, so a new function, backend or fix can be measured against it.

Each rule names the issue or pull request that decided it. **Status** says whether the code follows the rule already:

- *in force*: master behaves like this.
- *decided*: the rule is settled, the change is tracked in the issue named.

## Principles

1. **Correctness first.** A call answers the right value or is refused. It never answers a value that only looks like one (a cut fill, a wrapped position, `INT_MIN` for a nan).
2. **Nothing is cut silently.** A conversion that loses information is the caller's: the caller casts the values before the call or the answer after it.
3. **A refusal comes before the computation** and, wherever possible, depends on the dtypes and the arguments of the call alone, not on the data.
4. **One rule for every implementation.** NumPy, Numba and pure Python answer alike; the group loop of `aggregate_ref` is the yardstick they are measured against. Where an implementation cannot follow, the exception is named on this page.
5. **Rather uniform than documented.** A behaviour that explains itself is preferred over one that needs a paragraph.
6. **A `TypeError` for the wrong kind, a `DtypeValueError` for a value the dtype does not hold.** A string as the fill of numbers is a `TypeError`. A number the dtype does not hold is one of two subclasses of `numpy_groupies.DtypeValueError`, itself a `ValueError`: out of the range of the dtype (`300` in `int8`, an infinity among integers, a tick beyond `int64`, an answer beyond a narrower integer dtype, more labels than the dtype of the labels counts, a result larger than the memory of the machine) an `OutOfRangeError`, which is an `OverflowError` as well, so that either `except` catches it; inside the range but held only with a loss (`3.5` or a nan among integers, `-1500 ms` among seconds, a string fill longer than the strings of an answer that does not widen) a `LossyConversionError`. All three are public from `numpy_groupies` (#357). The exactness checks of the integer `mean` and variance stay a plain `OverflowError`: a limit of the exact computation, no value a dtype does not hold.

## Arguments

| Rule | Decided in | Status |
|---|---|---|
| A keyword that is no argument of `aggregate` and none of the function is a `TypeError`, in every implementation: `sum` refuses `fill_valeu=-1`, `mean` refuses `q=0.5`. A callable of the caller takes no keyword at all; it is called with the values of a group alone. | #374, #378 | in force |

## Labels and skipped rows

| Rule | Decided in | Status |
|---|---|---|
| `skip_negative_idx` is a bool; the marker of a missing label is `-1`. A skipped row leaves the call as if it had never been there. | #236 ff. | in force |
| The one exception: the sum ladder (below) counts all rows of the call, skipped rows included. | #274 | in force |
| `uaggregate` refuses `skip_negative_idx`. | | in force |
| **A result larger than the memory of the machine is refused before anything is allocated**: its groups (the largest label + 1, or `size`, times the other dimensions of the result) times the bytes of its dtype (times `k` for the rows of a `topk`), against the memory read once at import (`numpy_groupies.machine`): the smaller of the physical memory and the limit of the cgroup of the process, the bytes an `int64` counts where the system names neither. An `OutOfRangeError` in one sentence that points to `npg.to_labels`, the same in every implementation, the kernels and the reference; a `uint64` label beyond `int64` is one of them. A label beyond a size that is beyond the memory is refused as a label beyond the size, in every implementation. Pure Python counts the reference its list holds per group, 8 bytes. A result per row (`cumsum`, `sort`) has no cell per group and is not refused by the rule; the kernels of Numba, which keep a state of a cell per group for it, refuse it alike. | #376 | in force |
| Empty labels answer, an empty list of labels as well: with `size=n` the fill of `n` groups, without a size an answer of no group, a function that answers per row an empty array - in every implementation, the reference and the kernels. | #364 | in force |
| Labels of two dimensions with no column (shape `(k, 0)`) answer as well: with `size=(n, m)` the fill of its cells, without a size an answer of a dimension of length 0 per row of labels (shape `(0, 0)` for two rows). A function that answers per row answers an empty array of that shape without a size and refuses a size, as for any labels of two dimensions. NumPy, Numba and the reference; pure Python takes no labels of two dimensions. | #343 | in force |
| Labels of two dimensions with no row (shape `(0, m)`) name no dimension of the result: a call without an axis refuses them with a `ValueError`, with a size (`size=()`) or without, in every implementation (pure Python as well, before it refuses labels of two dimensions) and the reference. | #405 | in force |

## The dtype of the answer

| Rule | Decided in | Status |
|---|---|---|
| Without `dtype=` the answer has the dtype derived from the function and the values. A sum of small integers widens by the number of rows of the call (the sum ladder), so it cannot overflow where a wider integer exists. | #274 | in force |
| A sum of flags is an integer, never `bool`. | #302 | in force |
| An overflow inside the derived dtype itself (a sum beyond `int64`) wraps silently, as in numpy. This is a design decision; the pure Python implementation computes with Python integers and stays exact. | #318 | in force |
| **A wider dtype is computed in.** Where `dtype=` is wider than the derived dtype, the call computes in it from the start: `sum` of `int8` in `int64`, of `float32` in `float64`, real values in a complex dtype. | #294 | in force |
| **A narrower integer dtype is cast into with a range check.** The call computes in the derived dtype; an answer the requested dtype cannot hold is an `OutOfRangeError`. `sum` of `[100, 100, 100]` in `int8` is refused, `sum` of `[1, 2, 3]` in `int8` is `6`. Positions and counts are checked on the answer, not on the number of rows. | #318, #357 | in force |
| **A float answer takes no integer dtype**: a `TypeError`. That holds for float values in any function, and for `mean`, `var`, `std`, `median`, `quantile` and their relatives of integers. (This takes back the cut towards zero of #284.) | #344 | in force |
| A float answer in a narrower float dtype is rounded to it (`float64` values, `dtype=float32`): the same kind. An exact integer mean asked for in `float32` is rounded twice, through `float64`. | #312 | in force |
| `dtype=object` is a `TypeError`, except for `array` and callables. | #265 | in force |
| **A callable of the caller answers the dtype of its answers.** Without `dtype=` the answer has the dtype the callable returns (NumPy: the dtype numpy gives its answers together; Numba: the return type Numba infers for the values). Where no group answers, NumPy asks the callable for no values of their dtype, as Numba infers it from that dtype; where the callable refuses them (`x[0]`), float and complex values keep their dtype and other values answer `float64`. The fill follows the rule of a named function whose default is a nan: the default fill is the one of the answer (a nan of a float or a complex answer, `0` of an integer one, `False` of a flag), so `np.sum(x)` of integers answers `int64`; a fill of the caller the answer does not hold widens it as for the named functions (`fill_value=np.nan` answers `float64`) or is refused where they refuse it (a complex fill of real answers, a nan among flags: in the NumPy implementation after the callable has run, as only its answers tell the dtype). `float16` values: Numba computes on `float32` and rounds a `float32` answer back. A `dtype=` asked for is taken. Pure Python answers the python numbers of the Python type asked for and, where NumPy is installed, refuses a fill where NumPy refuses it (without NumPy the fill widens the kind). Known gap: where no group answers, the pure Python implementation does not ask the callable for no values: every group holds the fill, by default of numbers a nan (of complex values a complex one). | #364, #373 | in force |
| `sort` and `topk` take no `dtype`. | #269 | in force |
| **A column of another byte order answers as the native one.** Every implementation casts values of a non-native byte order (`>f8`, `>U5`, `>M8[s]` on a little-endian machine) into the native one at the input, so the answer is the one of the native column; an array answers in the native dtype. | #404, #405 | in force |
| Positions and counts (`argmin`, `argmax`, `len`, `count`, `nunique`) answer integers and take an integer dtype only. | #249 | in force |

## Fill values

| Rule | Decided in | Status |
|---|---|---|
| The fill is checked first, before the input, in every implementation. | #256 | in force |
| **A fill is never cut.** | #268 | in force |
| **The fill is decided by its value.** A number is taken if the dtype of the answer holds its value exactly: `3.0` among integers is the integer `3`. | #344 | in force |
| Where the answer does not hold the fill: without `dtype=` the answer widens for it (`3.5` among integers answers `float64`; `300` among `int8` answers `int32`); with `dtype=` the call is refused: a number out of the range of the dtype with an `OutOfRangeError`, one inside it that the dtype holds only with a loss with a `LossyConversionError`. | #268, #344, #357 | in force |
| A fill that is no number (a string, a date among numbers) is a `TypeError`. | #249 | in force |
| A fill is one value: a sequence is no fill of an answer of one number or flag per group, and a date or a duration no fill of a flag - a `TypeError` in every implementation. `array`, `sort` and `topk` have rules of their own. | #328 | in force |
| "Exactly" is asked where the answer is an integer or a flag. A float fill of a float answer is rounded to its precision and checked for the range only. | #275 | in force |
| Positions and counts take a fill by the same rule: `3.0` is taken, `3.5` is a `LossyConversionError`, an infinity an `OutOfRangeError`. | #344, #357 | in force |
| A complex fill with a zero imaginary part is the real number it holds. | #344 | in force |
| A 0-d array as fill is the scalar it holds. | #304 | in force |
| A string fill longer than the strings widens the answer, for `sort` as for `topk` and `first`. | #268, #325 | in force |
| An answer widened for a fill is computed in its widened dtype (one rule with "a wider dtype is computed in"). | #305 | in force |

## Dates and durations

| Rule | Decided in | Status |
|---|---|---|
| NaT behaves like the NaN of floats, also in `all` and `any` (NaT is truthy). | #281 | in force |
| `mean`, `median` and interpolating quantiles are exact on the ticks and cut towards zero. `median` equals `quantile(0.5)`; this deviates from numpy on purpose, as pandas does (numpy/numpy#33692). | #282 | in force |
| The mean of dates is supported (numpy's `np.mean` refuses it). | #340 | in force |
| **The answer keeps the dtype of the values.** A `dtype=` other than that is a `TypeError`: no ticks in a numeric dtype, no other unit. Positions, counts and flags keep their own rule. | #340 | in force |
| **A fill of another unit is decided by its value**, like a number: it is read in the unit of the values where that unit holds it exactly (`5000 ms` among seconds), and refused with a `LossyConversionError` where not (`-1500 ms` among seconds), from `@njit` as well. | #335, #357 | in force |
| Also taken as fill: a plain integer as a tick of the unit, NaT of any unit, a nan as "no fill". A fraction, an infinity, a string are a `TypeError`. A tick beyond `int64` is an `OutOfRangeError`, and so is a fill of a position or a count beyond `int64`, in every implementation. | #263, #264, #338, #357 | in force |
| NaT in a plain `argmin` / `argmax` answers the `fill_value`. | #251 | in force |
| The skipped row of a per-row answer holds the NaT tick. | #254 | in force |

## NaN, zeros, warnings, complex values

| Rule | Decided in | Status |
|---|---|---|
| The running functions seed with the first value of a group, and a NaN carries. | #257, #259 | in force |
| Which of `0.0` and `-0.0` an extreme answers on a tie is unspecified. | #288 | in force |
| No implementation warns about a nan or an infinity the arithmetic of a group produces: it is the answer, not a fault of the call. | #291 | in force |
| Complex products use numpy's plain formula in every implementation, on every Python version. | #287, #306 | in force |

## Object columns

| Rule | Decided in | Status |
|---|---|---|
| An `object` column of values is taken as a column of strings only: every implementation and the reference cast it into NumPy's strings before anything else, and handle it as a column of strings from then on - the Numba implementation as well. | #370 | in force |
| Any other value in an `object` column (a number, a `bool`, `None`, a `nan`, a `Decimal`, `bytes`) is a `TypeError` naming the type of the first one, before anything is computed. No special case: a caller casts numbers into a numeric dtype and replaces a missing string first. | #370 | in force |
| `npg.groupby` skips the rows of a missing string (`None`, a `nan`, the `null` of polars) in a column of strings, for that column alone, as it skips a nan with `skipna`; a group without a string answers a missing value: the answer stays one of NumPy's strings, masked there (`np.ma.MaskedArray`), and pandas and polars read the mask as their missing value. Without `skipna` `first` and `last` answer it where the first or the last string of the group is missing, `min` and `max` where any is, and `nunique` counts it as one more value. `aggregate` itself keeps refusing it. | #398 | in force |

## The kernels of the Numba implementation

| Rule | Decided in | Status |
|---|---|---|
| A bare kernel checks its fill as `aggregate()` does, through one shared check. | #292 | in force |
| Kernels stay callable from `@njit`; no Python call in a compiled path. | #272 | in force |
| **From `@njit` the type of the fill decides, not its value**: a float fill among integers answers `float64`, also `5.0`. The dtype of the answer is fixed when the caller is compiled. This exception cannot be removed. | #292 | in force |
| From `@njit` an integer fill, and a `float64` fill of `float32` values, keep the dtype of the answer and are range-checked when the call runs (an `OutOfRangeError`). A string fill longer than the values is a `LossyConversionError`. | #292, #268, #357 | in force |
| Known gap: a bare kernel computes straight into its output dtype and does not run the range check of a narrower integer dtype. | #318 | open |

## The pure Python implementation

| Rule | Decided in | Status |
|---|---|---|
| It answers Python numbers: of the Python type asked for as `dtype=` (`bool`, `int`, `float`, `complex`), by the rules above (a float answer takes no `int`, a fill is checked against the type), and without a dtype the Python numbers of the kind of the answer, never a NumPy scalar. It has no width and computes exactly, nor does it compute in a wider type asked for or widened for a fill. | #276, #389 | in force |
| **`dtype=` takes the Python number types alone.** Any other dtype - one of NumPy in any spelling (`np.float32`, `np.dtype("f8")`, `"int64"`), `object` or `str` - is a `TypeError` before anything is computed: Python numbers have no width. The caller casts the answer after the call. | #389 | in force |
| Dates, durations and compiled kernels are not part of it. | | in force |

## For contributors

### Code

- A regression makes a pull request not mergeable: run time must not get worse by more than 5 %, measured per backend against master.
- An optimization that is hard to read needs a clear win (more than 5 % for the function, or a large saving of memory).
- Names: `n_groups` for the number of groups (`n_groups_requested`, `n_groups_counted`); functions start with a verb, checks with `is_` / `has_` / `should_`.
- `check_<what>` checks and returns nothing; a check that hands back what it decided is `resolve_<what>`, and the name says what is resolved (`resolve_topk_count`, not `resolve_topk`) (#337).
- The suffix `_c` is for one place only: inside a build function, where a compiled object needs a name apart from the Python function it is built from (`init_c = njit_stable(init)`). A function decorated where it is defined carries no suffix.
- One central function per formula; preconditions are stated and held.
- Docstrings: the first sentence says what the function returns, then the cases, then an example with numbers. No issue numbers in docstrings.
- Message texts live in `validation.py`.

### Tests

- Add a row, not a function: one test per rule and per path that can really differ; the paths are parameters.
- The reference (`aggregate_ref`) is the yardstick; no hand-written expected values where it answers.
- Refused calls and answering calls stand in separate lists with a parametrized test each.
- Message strings are pinned in `tests/test_validation.py` only.
- The two sides of a comparison are `actual` and `desired`, in that order, as in `numpy.testing` (#337).
- A test for some backends alone is marked `@numba_only`, `@numpy_only`, `@not_purepy` or `@not_numba` (`tests/helpers.py`), a whole module by `pytestmark = not_purepy`: it is collected for those backends, not skipped in the others; the mark of a test wins over the one of its module. The reason goes into the mark as its optional argument (`@not_numba("numba compiles no callable over strings")`), not into a comment above it.
- A case that can never exist (a dtype of numpy for the pure Python backend, an axis it does not take) is not collected or deselected, not skipped: `@deselect_when(<predicate of its parameters>, reason=...)` (`tests/helpers.py`). What depends on the environment (an optional package, the number of threads) keeps pytest's usual `importorskip` / `skipif`.
- Small findings without an issue of their own are collected in #343.
