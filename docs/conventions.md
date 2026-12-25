# Conventions

What the code of this package holds to, in three parts: the [behaviour](#behaviour) every implementation of
`aggregate()` has in common, and how [code](#code) and [tests](#tests) are written. The
[function reference](functions.md) describes each function; this page states what holds across all of them, so that a
new function, implementation or fix can be checked against it.

## Behaviour

The rules every implementation follows, and the decisions behind them. The code follows every rule.

### Principles

1. **Correct or refused.** A call returns the right value or raises. It never returns a value that only looks right,
   such as a cut fill, a wrapped position or `INT_MIN` for a nan.
2. **NumPy is the orientation, its bugs are not.** Where a rule is open, the package does what NumPy does for the same
   values; where NumPy's result is a bug or a quirk of its implementation, the package gives the right result and does
   not rebuild it: a complex number with a real one is computed part by part ([Complex values](#complex-values)), the
   median of dates equals `quantile(0.5)` ([Dates and durations](#dates-and-durations)). No quirk of pandas or of
   another package is rebuilt either.
3. **Nothing is lost silently.** A conversion that loses information is left to the caller, who casts the values before
   the call or the result after it.
4. **Refuse before computing.** A refusal comes before the computation and, wherever possible, depends only on the
   dtypes and the arguments of the call, not on the data.
5. **One rule for every implementation.** NumPy, Numba and pure Python return the same results; the group loop of
   `aggregate_ref`, the reference, is the yardstick they are measured against. This page states what holds for every
   implementation; where one cannot follow a rule, that is documented where it happens, in the code and in the tests.
6. **Uniform rather than documented.** A behaviour that explains itself is preferred over one that needs a paragraph.
7. **The error says what is wrong:** a `TypeError` for a value of the wrong kind, a `DtypeValueError` for a value the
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

A `NotImplementedError` is for what an implementation does not do by design, or what no implementation does. A call an
implementation has no type for, or cannot compile, is handed to the NumPy implementation by its `aggregate()`; the
direct Python call of a kernel refuses it with a `NotImplementedError`.

### Arguments

- A keyword that is neither an argument of `aggregate` nor one of the function is a `TypeError` in every implementation:
  `sum` refuses `fill_valeu=-1`, `mean` refuses `q=0.5`. A custom callable takes no keywords; it is called with
  the values of a group only. `out=` is taken by the Numba implementation alone, for a named function.

### Labels and skipped rows

- `-1` marks a missing label, and `skip_negative_idx` is a bool. With `skip_negative_idx=True` the row of a negative
  label is skipped: the call behaves as if the row were not there, except for the widening of integer sums by the
  number of rows ([below](#the-derived-dtype)), which counts the skipped rows too.
- With labels of two dimensions, a function that returns one value per row (`cumsum`, `sort`) fills the groups of the
  size (the one given, or the one the labels ask for) with its values, one per row of the call. More or fewer values
  than groups are refused with a `ValueError` that names both counts.

Edge cases:

- Empty labels, an empty list included, are not refused, by the kernels either: with `size=n` the result is the fill
  of `n` groups, without a size it has no group, and a function that returns one value per row returns an empty array.
- Labels of two dimensions with no column (shape `(k, 0)`) are not refused either: with `size=(n, m)` the result is the
  fill of its groups, without a size it has a dimension of length 0 per row of labels (shape `(0, 0)` for two rows). A
  function that returns one value per row returns an empty array of that shape without a size, and with a size follows
  the rule above.
- Labels of two dimensions with no row (shape `(0, m)`) name no dimension of the result: without an axis they are
  refused with a `ValueError`, with a size (`size=()`) or without.

### Values: byte order, object columns, missing strings

- An `object` column of values is taken as a column of strings only: it is cast into NumPy strings before anything
  else and treated as strings from then on.
- Any other value in an `object` column (a number, a `bool`, `None`, a `nan`, a `Decimal`, `bytes`) is a `TypeError`
  naming the type of the first one, before anything is computed. There is no special case: the caller casts numbers into
  a numeric dtype and replaces a missing string first. A list NumPy reads as objects follows this rule as well.
- `aggregate` refuses a missing string, but `npg.groupby` skips the rows of a missing string (`None`, a `nan`, the
  `null` of polars) in a column of strings, for that column alone, as it skips a nan with `skipna`. A group without a
  string gives a missing value: the result stays NumPy strings, masked there (`np.ma.MaskedArray`), and pandas and
  polars read the mask as their missing value.
- Without `skipna`, `npg.groupby` gives a missing value for `first` and `last` where the first or the last string of
  the group is missing, for `min` and `max` where any is, and `nunique` counts it as one more value.
- Values of a non-native byte order (`>f8`, `>U5`, `>M8[s]` on a little-endian machine) are cast into the native byte
  order at the input, so the result is the one of the native column, and a result that holds the values has the native
  dtype. The same holds for the labels, the result `unpack` takes and the values of `to_labels` (and so the keys of
  `npg.groupby`); `unpack_into` gathers into the caller's `out` in its byte order. A `dtype=` of a non-native byte
  order is refused with a `ValueError`: no result is computed in it, and the caller casts the result.

### Results larger than the memory

- A result with a value per group larger than the memory of the machine is refused with an `OutOfRangeError` before
  anything is allocated, with one message that points to `npg.to_labels`, the same in the kernels and the reference.
- Its size is the number of its groups (the largest label + 1, or `size`, times the other dimensions of the result)
  times the bytes of its dtype, times `k` for the rows of a `topk`. A `uint64` label beyond `int64` is refused by it.
- The memory is read once at import (`numpy_groupies.machine`): the smaller of the physical memory and the limit of the
  cgroup of the process, or the largest `int64` as the number of bytes where the system names neither.
- A label beyond a size that is itself beyond the memory is refused as a label beyond the size; a row of labels of two
  dimensions beyond its dimension of the size in the same words, with the dimension named.

### The dtype of the result

#### The derived dtype

- Without `dtype=` the result has the dtype derived from the function, the values and the fill: it widens for a fill
  it does not hold ([Fill values](#fill-values)).
- **Integer sums widen by the number of rows.** A `sum`, `nansum`, `cumsum` or `nancumsum` of flags or of integers
  narrower than 64 bits returns the narrowest of the dtype of the values, `int32` and `int64` (`uint32` and `uint64` for
  unsigned values, `int8` upward for flags) that holds the number of rows of the call times the smallest and times the
  largest value of the dtype of the values (for flags: the number of rows). A sum therefore cannot overflow where a
  wider integer exists, and a sum of flags is an integer, never `bool`. Where no integer dtype holds it, the sum is
  `float64`, never `float32`.
- Positions and counts (`argmin`, `argmax`, `len`, `count`, `nunique`) are integers and take an integer dtype only.
- An overflow inside the derived dtype itself (a sum beyond `int64`, the integer samples a `trapezoid` adds in it)
  wraps silently, as in numpy. This is a design decision.

#### A requested dtype

- **A wider dtype is computed in.** Where `dtype=` is wider than the derived dtype, the call computes in it from the
  start: a `sum` of `int8` in `int64`, of `float32` in `float64`, of real values in a complex dtype whose parts hold
  them. A result widened for a fill is computed in its widened dtype by the same rule.
- **A narrower integer dtype is a cast with a range check.** The call computes in the derived dtype, and a result the
  requested dtype cannot hold is an `OutOfRangeError`: a `sum` of `[100, 100, 100]` in `int8` is refused, a `sum` of
  `[1, 2, 3]` in `int8` is `6`. Positions and counts are checked on the result, not on the number of rows.
- **A float result takes no integer dtype**: a `TypeError`. This holds for float values in any function, and for the
  `mean`, `var`, `std`, `median`, `quantile` and their relatives of integers.
- A float result asked for in a narrower float dtype is rounded to it once, in every function, as it is of the same kind
  (`float64` values, `dtype=float32`); so is a float or complex result asked for in a narrower complex dtype. Real
  values in it are computed in the complex dtype whose parts hold their result (`float64` values with `dtype=complex64`
  in `complex128`), their products in the float dtype of those parts (in `float64`); what they give is in
  [Complex values](#complex-values).
- `dtype=object` is a `TypeError`, except for `array` and callables. `sort` and `topk` take no `dtype`.
- An extreme of floats (`min`, `max`, their running and nan forms) is one of the values, exact in their dtype, also in a
  wider dtype asked for.
- An integer result asked for in a narrower float or complex dtype is rounded twice: a `sum` of `int64` in `float32` or
  `complex64` is computed in `float64` or `complex128` and rounded into it, and an exact integer mean asked for in
  `float32` is rounded through `float64`. This shows beyond 2**53 alone.
- Where `longdouble` is wider than `float64`, it is computed in: sums, means and squares of `longdouble` and
  `clongdouble` values, or of a result asked for in one of them, are computed in that dtype.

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
- A fill of the wrong kind is a `TypeError`: one that is not a number (a string, a date among numbers); a sequence, as
  a fill is one value, for a result with one number or flag per group; a date or a duration for a flag, a position or
  a count, whatever the values. `array`, `sort` and `topk` have rules of their own.
- A string fill longer than the strings widens the result, for `sort` as for `topk` and `first`.
- The fill is checked first, before the input (the fill of a custom callable: against its results, see
  [Custom callables](#custom-callables)).
- [Dates and durations](#dates-and-durations), [custom callables](#custom-callables) and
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

- A fill of a tick beyond `int64` is an `OutOfRangeError`, and so is a fill of a position or a count beyond `int64`.
- A skipped row of a result with one value per row holds the NaT tick.
- Dates and durations whose unit has a count (`M8[2s]`, ticks of 2 seconds; `m8[7s]`) are computed like those of a
  plain unit, and the result keeps their dtype, count included.

### Custom callables

- **The results of a custom callable decide the dtype of its result.** It is the one case where the dtype is known only
  from the results: the callable is called for every group first, and the result is laid out in the dtype its results
  have together, widened for a fill it does not hold (below). A `dtype=` asked for follows the rules of `first` of
  values of the kind of the results, once the callable has run; `object` takes any result. So the fill and a `dtype=`
  are judged by the results, and a refusal that depends on them comes after the callable ran
  ([Refuse before computing](#principles): wherever possible).
- The fill follows the rule of a named function whose default is a nan: the default fill is the one of the result (a nan
  for a float or complex result, `0` for an integer one, `False` for a flag, `""` for strings, `NaT` for dates and
  durations), so `np.sum(x)` of integers returns `int64`. A fill of the caller that the result does not hold widens it
  as for the named functions ([Fill values](#fill-values); `fill_value=np.nan` gives `float64`), or is refused where
  they refuse it (a complex fill of real results, a nan among flags).
- **A result of strings follows the rules of `first` of strings**: a custom callable that returns strings gives a dtype
  of strings as wide as the longest result and the fill, the empty string as the default fill, also in a `dtype=` of
  strings asked for; a fill that is no string is a `ValueError`. A string for one group and a number for another is a
  `TypeError`.
- **A result of dates or durations follows the rules of `first` of them**: a custom callable that returns dates
  (durations) gives a result of dates (durations) in the dtype of its results, `NaT` as the default fill, also in a
  `dtype=` of dates or durations asked for. The fill is read as `first` reads it
  ([Dates and durations](#dates-and-durations)), in the unit of the result; a nan is `NaT`, and any other fill is a
  `TypeError`. A date for one group and a number, a duration or a date of another unit for another is a `TypeError`, and
  so for durations.
- Where no group has a result, the dtype is the one of the callable's result for no values of their dtype; where it
  refuses no values (`x[0]`), float and complex values keep their dtype and other values give `float64`.

### The kernels of the Numba implementation

- Kernels stay callable from `@njit`; a compiled path makes no Python call.
- A bare kernel checks its fill as `aggregate()` does, through one shared check.
- **From `@njit` the type of the fill decides, not its value**: a float fill among integers gives `float64`, `5.0` as
  well, because the dtype of the result is fixed when the caller is compiled. This exception cannot be removed.
- From `@njit` an integer fill, and a `float64` fill of `float32` values, keep the dtype of the result and are
  range-checked when the call runs (an `OutOfRangeError`). A string fill longer than the values is a
  `LossyConversionError`.

### The pure Python implementation

- It computes on Python numbers and returns them, never NumPy scalars: the numbers of the values are read as the Python
  numbers of their kind before anything is computed (`float16` and `float32` values in the width of a Python float).
  Python numbers have no width: it computes exactly, and not in a wider type asked for or widened for a fill.
- **`dtype=` takes the Python number types only** (`bool`, `int`, `float`, `complex`), and the result holds numbers of
  that type by the rules above; without one, of the kind of the result. Any other dtype - one of NumPy in any spelling
  (`np.float32`, `np.dtype("f8")`, `"int64"`), `object` or `str` - is a `TypeError` before anything is computed. The
  caller casts the result after the call.
- The real numbers of a list holding a complex number are read as complex numbers before anything is computed, so a
  list gives what the same values give in every implementation.
- It is not made for dates and durations, an axis, labels of two dimensions, a sequence of sizes, `out=` or compiled
  kernels.

## Code

- **Less is more.** A rule is one check with one message, a formula one function, whatever the kinds, dtypes or
  functions it is asked for. A new case becomes a row of the table the general path reads, not a branch of its own:
  before adding an `if` for one kind or one function, extend the path the others take.
- Preconditions are stated and held.
- Keep the nesting shallow: a function that needs more than two or three levels of indentation is restructured.
  Return early for the cases that end a function (`if not values: return fill`) instead of wrapping the rest in an
  `else`, and give an inner block that does one job a function of its own.
- The modules at the top level of the package import nothing from the implementations (`npg_numpy`, `npg_numba`,
  `npg_purepy`); the implementations import from them. `__init__.py`, which binds the implementations to the public
  names, and the benchmarks are the exceptions.
- Where one implementation cannot follow a convention, the docstring or a comment at the place that deviates says so;
  these conventions name no single case.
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
- Parametrizing must not cost readability. A long list of calls is built from named part lists, each with one
  subject, a name that says it and a short comment that states its rule in plain words; the test takes the parts
  joined at the end (`_ANSWERED_CALLS = [*_FILLS_OF_ANOTHER_UNIT, *_NAT_INSIDE_A_GROUP]`). A comprehension that
  excludes cases says why, in one line.
- No dicts as the rows of a parametrized test: a row is a tuple or a `pytest.param(..., id=...)`, and its items are
  the arguments of the test.
- The reference (`aggregate_ref`) is the yardstick, especially for parametrized tests and large inputs.
- Refused calls and calls with a result go into separate lists, each with a parametrized test.
- Message strings are pinned in `tests/test_validation.py` only.
- The two sides of a comparison are `actual` and `desired`, in that order, as in `numpy.testing`.
- A deviation of one implementation is handled in the tests by its kind: a case that cannot exist is deselected, what
  the environment decides is skipped, an accepted deviation of a result is expected to fail with its upstream reason,
  and what one implementation alone does is a test of its own, by the marks below.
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
