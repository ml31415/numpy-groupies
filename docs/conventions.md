# Conventions

What the code of this package holds to, in three parts: the [behaviour](#behaviour) every implementation of
`aggregate()` has in common, and how [code](#code) and [tests](#tests) are written. The
[function reference](functions.md) describes each function; this page states what holds across all of them, so that a
new function, implementation or fix can be checked against it.

## Behaviour

The rules every implementation follows, and the decisions behind them. The code follows every rule except the one
marked *Open*.

They stand in the order of a call: what goes in (arguments, labels, values), what comes out (the size, the dtype and
the fill of the result), what holds for a kind of values (nan and zeros, complex values, dates and durations), the
callables of the caller, and what holds for one implementation alone. Inside a section the main rule comes first and
the edge cases come last.

### Principles

1. **Correct or refused.** A call returns the right value or raises. It never returns a value that only looks right,
   such as a cut fill, a wrapped position or `INT_MIN` for a nan.
2. **Nothing is lost silently.** A conversion that loses information is left to the caller, who casts the values before
   the call or the result after it.
3. **Refuse before computing.** A refusal comes before the computation and, wherever possible, depends only on the
   dtypes and the arguments of the call, not on the data.
4. **One rule for every implementation.** NumPy, Numba and pure Python return the same results; the group loop of
   `aggregate_ref`, the reference, is the yardstick they are measured against. Where an implementation cannot follow a
   rule, this page names the exception.
5. **Uniform rather than documented.** A behaviour that explains itself is preferred over one that needs a paragraph.
6. **The error says what is wrong:** a `TypeError` for a value of the wrong kind, a `DtypeValueError` for a value the
   dtype does not hold (see [Errors](#errors)).

### Errors

| Error | Raised for | Examples |
| --- | --- | --- |
| `TypeError` | a value of the wrong kind | a string as the fill of numbers |
| `OutOfRangeError` | a value out of the range of the dtype | `300` in `int8`, an infinity among integers, a tick beyond `int64`, a result beyond a requested narrower integer dtype, more labels than the dtype of the labels can count, a result larger than the memory of the machine |
| `LossyConversionError` | a value inside the range that the dtype holds only with a loss | `3.5` or a nan among integers, `-1500 ms` among seconds, a string fill longer than the strings of a result that does not widen |

`OutOfRangeError` and `LossyConversionError` are the two subclasses of `numpy_groupies.DtypeValueError`, which is a
`ValueError`. `OutOfRangeError` is an `OverflowError` as well, so either `except` catches it. All three are public from
`numpy_groupies`.

The exactness checks of the integer variance, standard deviation, skewness and kurtosis raise a plain `OverflowError`:
they mark a limit of the exact computation, not a value a dtype does not hold.

### Arguments

- A keyword that is neither an argument of `aggregate` nor one of the function is a `TypeError` in every implementation:
  `sum` refuses `fill_valeu=-1`, `mean` refuses `q=0.5`. A callable of the caller takes no keywords; it is called with
  the values of a group only.

### Labels and skipped rows

- `-1` marks a missing label, and `skip_negative_idx` is a bool. With `skip_negative_idx=True` the row of a negative
  label is skipped: the call behaves as if the row were not there, except for the widening of integer sums by the
  number of rows ([below](#the-derived-dtype)), which counts the skipped rows too. `uaggregate` refuses
  `skip_negative_idx`.
- With labels of two dimensions, a function that returns one value per row (`cumsum`, `sort`) fills the cells of the
  size (the one given, or the one the labels ask for) with its values, one per row of the call. More or fewer values
  than cells are refused with a `ValueError` that names both counts, in NumPy, Numba and the reference.

Edge cases:

- Empty labels, an empty list included, are not refused, in every implementation, the reference and the kernels: with
  `size=n` the result is the fill of `n` groups, without a size it has no group, and a function that returns one value
  per row returns an empty array.
- Labels of two dimensions with no column (shape `(k, 0)`) are not refused either, in NumPy, Numba and the reference
  (pure Python takes no labels of two dimensions): with `size=(n, m)` the result is the fill of its cells, without a
  size it has a dimension of length 0 per row of labels (shape `(0, 0)` for two rows). A function that returns one
  value per row returns an empty array of that shape without a size, and with a size follows the rule above.
- Labels of two dimensions with no row (shape `(0, m)`) name no dimension of the result: without an axis they are a
  `ValueError`, with a size (`size=()`) or without, in every implementation and the reference; pure Python refuses them
  so before it refuses labels of two dimensions.

### Values: byte order, object columns, missing strings

- An `object` column of values is taken as a column of strings only: every implementation and the reference, Numba
  too, cast it into NumPy strings before anything else and treat it as strings from then on.
- Any other value in an `object` column (a number, a `bool`, `None`, a `nan`, a `Decimal`, `bytes`) is a `TypeError`
  naming the type of the first one, before anything is computed. There is no special case: the caller casts numbers into
  a numeric dtype and replaces a missing string first. A list NumPy reads as objects follows this rule in every
  implementation, the pure Python one included.
- `aggregate` refuses a missing string, but `npg.groupby` skips the rows of a missing string (`None`, a `nan`, the
  `null` of polars) in a column of strings, for that column alone, as it skips a nan with `skipna`. A group without a
  string gives a missing value: the result stays NumPy strings, masked there (`np.ma.MaskedArray`), and pandas and
  polars read the mask as their missing value.
- Without `skipna`, `npg.groupby` gives a missing value for `first` and `last` where the first or the last string of
  the group is missing, for `min` and `max` where any is, and `nunique` counts it as one more value.

Edge cases:

- In a list NumPy reads as objects, the pure Python implementation keeps a Python integer beyond `int64`, which it
  computes exactly.
- Values of a non-native byte order (`>f8`, `>U5`, `>M8[s]` on a little-endian machine) are cast into the native byte
  order at the input of every implementation, so the result is the one of the native column, and a result that holds the
  values has the native dtype. The same holds for the labels, the result `unpack` takes and the values of `to_labels`
  (and so the keys of `npg.groupby`); `unpack_into` gathers into the caller's `out` in its byte order.
- A `dtype=` of a non-native byte order (`">f8"`) is read in the native one: the result has the native dtype in NumPy
  and Numba alike.

### Results larger than the memory

- A result larger than the memory of the machine is refused with an `OutOfRangeError` before anything is allocated. The
  message is one sentence that points to `npg.to_labels`, the same in every implementation, the kernels and the
  reference.
- Its size is the number of its groups (the largest label + 1, or `size`, times the other dimensions of the result)
  times the bytes of its dtype, times `k` for the rows of a `topk`; pure Python counts 8 bytes per group, the reference
  its list holds.
- The memory is read once at import (`numpy_groupies.machine`): the smaller of the physical memory and the limit of the
  cgroup of the process, or the largest `int64` as the number of bytes where the system names neither.
- A result with one value per row (`cumsum`, `sort`) has no cell per group and is not refused by this rule; the Numba
  kernels, which keep a state with a cell per group for it, refuse it the same way. Where its labels are numbered in
  cells (labels of two dimensions, labels along an axis), more cells than `int64` numbers are refused by this rule as
  well.

Edge cases:

- A `uint64` label beyond `int64` is refused by this rule.
- A label beyond a size that is itself beyond the memory is refused as a label beyond the size, in every implementation.
  A row of labels of two dimensions beyond its dimension of the size is refused in the same words, with the dimension
  named.

### The dtype of the result

#### The derived dtype

- Without `dtype=` the result has the dtype derived from the function and the values.
- **Integer sums widen by the number of rows.** A `sum`, `nansum`, `cumsum` or `nancumsum` of flags or of integers
  narrower than 64 bits returns the narrowest of the dtype of the values, `int32` and `int64` (`uint32` and `uint64` for
  unsigned values, `int8` upward for flags) that holds the number of rows of the call times the smallest and times the
  largest value of the dtype of the values (for flags: the number of rows). A sum therefore cannot overflow where a
  wider integer exists, and a sum of flags is an integer, never `bool`.
- Positions and counts (`argmin`, `argmax`, `len`, `count`, `nunique`) are integers and take an integer dtype only.

Edge cases:

- Where no integer dtype holds it, the sum is `float64`, never `float32`.
- An overflow inside the derived dtype itself (a sum beyond `int64`, the integer samples a `trapezoid` adds in it)
  wraps silently, as in numpy. This is a design decision; the pure Python implementation computes with Python integers
  and stays exact.

#### A requested dtype

- **A wider dtype is computed in.** Where `dtype=` is wider than the derived dtype, the call computes in it from the
  start: a `sum` of `int8` in `int64`, of `float32` in `float64`, of real values in a complex dtype whose parts hold
  them. A result widened for a fill is computed in its widened dtype by the same rule.
- **A narrower integer dtype is a cast with a range check.** The call computes in the derived dtype, and a result the
  requested dtype cannot hold is an `OutOfRangeError`: a `sum` of `[100, 100, 100]` in `int8` is refused, a `sum` of
  `[1, 2, 3]` in `int8` is `6`. Positions and counts are checked on the result, not on the number of rows.
- **A float result takes no integer dtype**: a `TypeError`. This holds for float values in any function, and for the
  `mean`, `var`, `std`, `median`, `quantile` and their relatives of integers.
- A float result asked for in a narrower float dtype is rounded to it once, in every function, as it is of the same
  kind (`float64` values, `dtype=float32`); so is a result asked for in a narrower complex dtype. Real values in it are
  computed in the complex dtype whose parts hold their result (`float64` values with `dtype=complex64` in
  `complex128`), their products in the float dtype of those parts (in `float64`); what they give is in
  [Complex values](#complex-values).
- `dtype=object` is a `TypeError`, except for `array` and callables. `sort` and `topk` take no `dtype`.
- An extreme of floats (`min`, `max`, their running and nan forms) is one of the values, exact in their dtype: Numba
  computes it there and casts it once where that dtype holds the fill exactly, with the same result.

Edge cases:

- An integer result asked for in a narrower float or complex dtype is rounded twice: a `sum` of `int64` in `float32` or
  `complex64` is computed in `float64` or `complex128` and rounded into it, and an exact integer mean asked for in
  `float32` is rounded through `float64`. This shows beyond 2**53 alone.
- Where `longdouble` is wider than `float64`, it is computed in: NumPy sums, averages and squares `longdouble` and
  `clongdouble` values, or a result asked for in one of them, in that dtype. Numba hands such a call to NumPy
  ([below](#the-kernels-of-the-numba-implementation)).

### Fill values

- **A fill is never cut. It is decided by its value**: a number is taken where the dtype of the result holds its value
  exactly, so `3.0` among integers is the integer `3`, and a complex fill with a zero imaginary part is the real number
  it holds. A 0-d array is the scalar it holds.
- Where the result does not hold the fill, it widens for it without `dtype=` (`3.5` among integers gives `float64`,
  `300` among `int8` gives `int32`), and the call is refused with `dtype=`: a number out of the range of the dtype with
  an `OutOfRangeError`, one inside it that the dtype holds only with a loss with a `LossyConversionError`.
- "Exactly" applies to an integer or flag result. A float fill of a float result is rounded to its precision and
  checked for the range only.
- Positions and counts take a fill by the same rule: `3.0` is taken, `3.5` is a `LossyConversionError`, an infinity an
  `OutOfRangeError`.
- A fill of the wrong kind is a `TypeError` in every implementation: one that is not a number (a string, a date among
  numbers); a sequence, as a fill is one value, for a result with one number or flag per group; a date or a duration
  for a flag, a position or a count, whatever the values. `array`, `sort` and `topk` have rules of their own.
- A string fill longer than the strings widens the result, for `sort` as for `topk` and `first`.
- The fill is checked first, before the input, in every implementation.
- [Dates and durations](#dates-and-durations), [callables](#callables-of-the-caller) and
  [kernels called from `@njit`](#the-kernels-of-the-numba-implementation) read the fill by the rules of their sections.

### NaN, zeros and warnings

- The running functions start from the first value of a group, and a NaN carries.
- No implementation warns about a nan or an infinity the arithmetic of a group produces: it is the result, not a fault
  of the call.
- Which of `0.0` and `-0.0` an extreme returns on a tie is unspecified, and so is whether a `fill_value` of `-0.0`
  comes out as `-0.0` or `0.0`.

### Complex values

- Products of complex values use numpy's plain formula `(ac - bd) + (ad + bc)j` in every implementation, on every
  Python version.
- A complex number multiplied, divided or interpolated with a real one is computed part by part, as the C standard has
  it (C99 Annex G, mixed-mode arithmetic) and Python since 3.14 (python/cpython#124829), so a nan or an infinity stays
  in its part: the `mean` and the `trapezoid` of `[nan+1j, 2+1j]` are `nan+1j`, the `median` of `[1+infj, 3+infj]` is
  `2+infj`. numpy and numba's own arithmetic turn the real number into a complex one first (numpy/numpy#20332,
  numba/numba#10780).
- The default fill of a complex result stays `nan+nanj`.
- Real values asked for in a complex dtype are real values in every function, with the imaginary part 0: the `mean` of
  `[nan, 2.]` is `nan+0j`, their products (`prod`, `cumprod` and their nan forms) are the real product cast once
  (`nan+0j` and `inf+0j` of `[nan, 2.]` and `[inf, 2.]`), and a complex fill fills the groups without a value. The dtype
  they are computed in: [A requested dtype](#a-requested-dtype).
- The one exception to the part-by-part rule is the NumPy implementation, whose `mean` and `trapezoid` of complex values
  give what numpy gives.

### Dates and durations

- **The result keeps the dtype of the values.** Any other `dtype=` is a `TypeError`: no ticks in a numeric dtype, no
  other unit. Positions, counts and flags follow their own rules.
- NaT behaves like the NaN of floats, in `all` and `any` too (NaT is truthy). In a plain `argmin` or `argmax` a NaT
  gives the `fill_value`.
- `mean`, `median` and the interpolating quantiles are exact on the ticks and cut the fraction of a tick towards zero.
  `median` equals `quantile(0.5)`; this deviates from numpy on purpose, as pandas does (numpy/numpy#33692). The mean of
  dates is supported, although `np.mean` refuses it.
- **A fill of another unit is decided by its value**, like a number: it is read in the unit of the values where that
  unit holds it exactly (`5000 ms` among seconds), and refused with a `LossyConversionError` where it does not
  (`-1500 ms` among seconds), from `@njit` as well.
- Also taken as fill: a plain integer as a tick of the unit, a NaT of any unit, and a nan as "no fill". A fraction, an
  infinity or a string is a `TypeError`.

Edge cases:

- A fill of a tick beyond `int64` is an `OutOfRangeError`, and so is a fill of a position or a count beyond `int64`, in
  every implementation.
- A skipped row of a result with one value per row holds the NaT tick.
- A unit with a count (`M8[2s]`, `m8[7s]`) is taken like a plain unit. Numba hands such a call to NumPy
  ([below](#the-kernels-of-the-numba-implementation)).

### Callables of the caller

- **A callable decides the dtype of its result.** Without `dtype=` the result has the dtype the callable returns: in
  NumPy the dtype numpy gives its results together, in Numba the return type Numba infers for the values. A `dtype=`
  asked for is taken.
- The fill follows the rule of a named function whose default is a nan: the default fill is the one of the result (a nan
  for a float or complex result, `0` for an integer one, `False` for a flag, `""` for strings, `NaT` for dates and
  durations), so `np.sum(x)` of integers returns `int64`. A fill of the caller that the result does not hold widens it
  as for the named functions ([Fill values](#fill-values); `fill_value=np.nan` gives `float64`), or is refused where
  they refuse it (a complex fill of real results, a nan among flags); the NumPy implementation refuses it after the
  callable has run, as only its results tell the dtype.
- **A result of strings follows the rules of `first` of strings**: a callable that returns strings gives a dtype of
  strings as wide as the longest result and the fill, the empty string as the default fill, also in a `dtype=` of
  strings asked for; a fill that is no string is a `ValueError`. A string for one group and a number for another is a
  `TypeError`.
- **A result of dates or durations follows the rules of `first` of them**: a callable that returns dates (durations)
  gives a result of dates (durations) in the dtype of its results, `NaT` as the default fill, also in a `dtype=` of
  dates or durations asked for. The fill is read as the one of `first` ([Dates and durations](#dates-and-durations)), in
  the unit of the result and a nan as `NaT`; any other fill is a `TypeError`. A date for one group and a number, a
  duration or a date of another unit for another is a `TypeError`, and so for durations.
- A callable Numba cannot compile (a callable object, a `functools.partial`, `np.ptp`, a function it fails to compile
  for the values), and a call whose result its loop cannot store (no number or flag, a `dtype=` of no number or
  `float16`, a complex result in a real dtype), Numba hands to NumPy with every argument of the call, so the rules of
  NumPy apply to it; `out=` is refused for it as for every callable.
- Pure Python returns Python numbers of the Python type asked for ([below](#the-pure-python-implementation)) and, where
  NumPy is installed, refuses a fill where NumPy refuses it; without NumPy the fill widens the kind.

Edge cases:

- Where no group has a result, NumPy calls the callable on no values of their dtype, as Numba infers the type from that
  dtype; where the callable refuses no values (`x[0]`), float and complex values keep their dtype and other values give
  `float64`. Pure Python calls the callable on an empty list instead: `lambda x: np.sum(x)` of integers fills with a
  nan there, with `0` in NumPy.
- For `float16` values Numba computes on `float32` and rounds a `float32` result back.

### The kernels of the Numba implementation

- Kernels stay callable from `@njit`; a compiled path makes no Python call.
- A bare kernel checks its fill as `aggregate()` does, through one shared check.
- **From `@njit` the type of the fill decides, not its value**: a float fill among integers gives `float64`, `5.0` as
  well, because the dtype of the result is fixed when the caller is compiled. This exception cannot be removed.
- From `@njit` an integer fill, and a `float64` fill of `float32` values, keep the dtype of the result and are
  range-checked when the call runs (an `OutOfRangeError`). A string fill longer than the values is a
  `LossyConversionError`.
- Numba has no type for `longdouble` and `clongdouble` (values or a result asked for in one of them) or for a unit with
  a count: the Numba implementation hands such a call of `aggregate` to the NumPy implementation, and the Python call of
  a kernel refuses such values with a `NotImplementedError`. Some [callables](#callables-of-the-caller) go to NumPy too.
- *Open:* a bare kernel computes straight into its output dtype and does not run the range check of a narrower integer
  dtype.

### The pure Python implementation

- It returns Python numbers, never NumPy scalars: of the Python type asked for as `dtype=` (`bool`, `int`, `float`,
  `complex`), by the rules above (a float result takes no `int`, a fill is checked against the type), and without a
  dtype of the kind of the result.
- **`dtype=` takes the Python number types only.** Any other dtype - one of NumPy in any spelling (`np.float32`,
  `np.dtype("f8")`, `"int64"`), `object` or `str` - is a `TypeError` before anything is computed. The caller casts the
  result after the call.
- Python numbers have no width: it computes exactly, and it does not compute in a wider type asked for or widened for a
  fill.
- It computes on Python numbers: the numbers of the values are read as the Python numbers of their kind before
  anything is computed, so `float16` and `float32` values are computed in the width of a Python float. A callable of the
  caller gets the values as they are.
- Dates, durations and compiled kernels are not part of it.

Edge cases:

- A `long double` stays as it is.
- A list holding a complex number is one column of complex numbers, as NumPy reads it.
- A sum of complex numbers starts at the complex zero, so a zero part keeps the sign NumPy gives it on every Python
  version.

## Code

- One central function per formula; preconditions are stated and held.
- Names: `n_groups` for the number of groups (`n_groups_requested`, `n_groups_counted`).
- Functions start with a verb, checks with `is_`, `has_` or `should_`. `check_<what>` checks and returns nothing; a
  check that returns what it decided is `resolve_<what>`, and the name says what is resolved (`resolve_topk_count`, not
  `resolve_topk`).
- Message texts live in `validation.py`.
- Docstrings: the first sentence says what the function returns, then come the cases, then an example with numbers. No
  issue numbers in docstrings.
- An optimization that is hard to read needs a clear win: more than 5 % of the run time of the function, or a large
  saving of memory. The code it replaces stays beside it as a comment where it shows what is computed.
- The suffix `_c` is for one place only: inside a build function, where a compiled object needs a name apart from the
  Python function it is built from (`init_c = njit_stable(init)`). A function decorated where it is defined has no
  suffix.

## Tests

- Add a row, not a function: one test per rule and per path that can really differ, with the paths as parameters.
- The reference (`aggregate_ref`) is the yardstick; no hand-written expected values where it gives the result.
- Refused calls and calls with a result go into separate lists, each with a parametrized test.
- Message strings are pinned in `tests/test_validation.py` only.
- The two sides of a comparison are `actual` and `desired`, in that order, as in `numpy.testing`.
- A test for some implementations only is marked `@numba_only`, `@numpy_only`, `@not_purepy` or `@not_numba`
  (`tests/helpers.py`), a whole module with `pytestmark = not_purepy`: it is collected for those implementations and not
  skipped in the others, and the mark of a test wins over the one of its module. The reason goes into the mark as its
  optional argument (`@not_purepy("the pure python backend takes flat labels")`), not into a comment above it.
- A case that can never exist (a NumPy dtype for the pure Python implementation, an axis it does not take) is not
  collected, or deselected, but never skipped: `@deselect_when(<predicate of its parameters>, reason=...)`
  (`tests/helpers.py`). What depends on the environment (an optional package, the number of threads) keeps pytest's
  usual `importorskip` / `skipif`.
- An accepted deviation of one implementation is expected to fail, strictly, so that it shows when it goes:
  `@xfail_when(<predicate of its parameters>, reason=...)` (`tests/helpers.py`), with the upstream issue as reason.
