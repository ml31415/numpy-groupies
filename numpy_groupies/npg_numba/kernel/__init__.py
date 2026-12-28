"""The composition of the kernels of the numba implementation.

An operation is a ``State`` namedtuple of per-group scratch arrays and a few
jitted building blocks, which ``build.build_kernel`` assembles into a
sequential and (with ``combine``) a parallel driver, under the contract at the
top of ``kernel.build``:

``init(n_groups, n_input, out_dtype, aux_dtype, in_dtype, fill_value, forced_fill) -> state``
    allocates the scratch arrays and the ``out`` array; the aux dtype is the
    accumulation dtype of the dispersion and moment kernels and of ``running``;
    a kernel that adds up keeps its sums in a column beside ``out`` (``kernel.sums``)
``seed(state, a)``
    optional initialization from the data (the extrema of the exactness gates)
``update(state, ri, i, val, fill_value, extra)``
    folds one value into the state; ``i`` is the input position (the
    argreductions), ``extra`` the argument of the operation (``ddof``, ``dx``)
    or 0
``gate(state, n_values)``
    optional pass over the whole state after the accumulation: it writes the sums and means into ``out``, or
    checks the span of the integers of var and std
``finish(state, g, fill_value, extra) -> value``
    optional per-group second pass (std, var, skew, kurt)
``untouched(state) -> bool array``
    the groups that received no value, for a fill other than the forced default
``combine(acc, other, fill_value, extra)``
    optional fold of the states of two chunks; enables the parallel path

The running kernels (``nton``) keep ``running`` per group in the aux dtype
and write it into the row of ``out`` after every update, range-checked where
``out`` is a narrower integer dtype.  The parallel path gives every
planned thread one chunk and one state and folds them in chunk order: the same
bits on every run with the same thread count; float sums differ from the
sequential ones in the last bits.  Unused blocks are no-ops that LLVM folds
away.
"""
