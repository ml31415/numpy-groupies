"""The composition of the kernels of the numba implementation.

Every operation is described by a ``State`` namedtuple - its named per-group
scratch arrays - and a handful of tiny jitted building blocks:

``init(n_groups, n_input, out_dtype, aux_dtype, in_dtype, fill_value,
forced_fill) -> state``
    allocates the scratch arrays, including the ``out`` result array.  The
    auxiliary dtype carries the widened accumulation dtype of the dispersion
    kernels (the running deviation sum) and the dtype the running kernels
    accumulate in (``running``); every other operation ignores it.
``seed(state, a)``
    optional pre-loop initialization that needs input data (the min/max
    scratch of the integer exactness gates)
``update(state, ri, i, val, fill_value, extra)``
    folds one value into the state (``i`` is the input position, only the
    argreductions use it; ``extra`` is the argument the operation has of its
    own - the ``ddof`` of the variance, the sample spacing ``dx`` of the
    trapezoid - and the zero an operation without one is called with.  The
    driver reaches the building blocks positionally, so a block that uses the
    value names it, and one that ignores it leaves it as ``extra``)
the write of a row of the running kernels (``nton``)
    their state holds ``running``, the running value of every group in the
    aux dtype, and ``out``, the answer of every row in the out dtype: the
    factory writes the one into the other after every update, range-checked
    where the out dtype is a narrower integer dtype (#318) - one write for
    every running kernel, which none of them spells out
``gate(state, n_values)``
    optional pass over the whole state between the accumulation and the
    finishing pass: an exactness check, or the answers of every group at once
    (the mean, whose finish then hands them on)
``finish(state, g, fill_value, extra) -> value``
    optional per-group second pass (mean, std, var); groups that received too
    few values return the fill value
``untouched(state) -> bool array``
    the groups that received no value, queried to apply a custom fill value
    (empty whenever the fill value equals the forced default - the ops then
    skip their untouched bookkeeping entirely)
``combine(acc, other, fill_value, extra)``
    optional fold of the states of two chunks of the data into one - the
    operations that provide one can be reduced in chunks, and their driver
    then has a parallel path

The parallel path cuts the values into one chunk per thread its plan asks
for (``mt.mt_thread_plan``), and every chunk has a state of its own: no two
threads write into one state, so no lock is needed.  The states are folded in
the order of the chunks, so a call gives the same bits every time it runs with
the same number of threads - the float sums differ in the last bits from the
sequential ones, the extremes, the counts and the logic are exact.  More
chunks than threads would not keep a call from waiting for a busy core: the
threading layer hands every thread its share and none takes over another's
(see ``mt.team_limit``).

The factory assembles these into the compiled drivers of an operation (the
contract is at the top of ``kernel.build``): the sequential driver does the
work itself - the group loop, the bounds checks and the passes over the data -
and is exposed as a function callable from jitted code and from python alike;
the parallel driver beside it does the same in chunks.  The driver hands the
argument the operation has of its own on to the building blocks as their
``extra``.  The python-level ``aggregate()`` calls the same drivers with fully
resolved arguments - one compiled artifact per operation and path.  Unused building
blocks are replaced by synthesized no-ops, which LLVM folds away.
"""
