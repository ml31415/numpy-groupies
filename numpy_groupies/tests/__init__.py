"""Test suite for numpy_groupies.

The modules are sorted by what a test checks, not by backend: anything a
backend can be expected to pass takes the ``impl`` fixture and runs against
each of them.  So are :mod:`.test_api` (the calling contract),
:mod:`.test_dtypes` (the dtype and precision policy), :mod:`.test_nan` (what
nans do to their group), :mod:`.test_funcs` (the value of each function),
:mod:`.test_axis` (axis aggregation and multi-dimensional labels),
:mod:`.test_complex` (complex input), :mod:`.test_steps` and
:mod:`.test_gather` (the exported helper functions).

What only the numba backend has is sorted by its subject as well: the
packages :mod:`.kernels` (the kernels as functions of their own: signature,
refusals, answers) and :mod:`.mt` (the plan of the threads, the team of a
call, the parallel paths), and the modules :mod:`.test_fast_path`,
:mod:`.test_out`, :mod:`.test_callable` and :mod:`.test_cache`.
:mod:`.labeling` holds the tests of the labelling, :mod:`.test_optional_imports` what
the package does without numpy and without numba.

Their yardstick is :mod:`numpy_groupies.reference`, ``aggregate`` spelled out as a group loop:
a backend is measured against it, never against itself.  A backend that
deviates is measured like any other, and the difference is a bug to fix rather
than a parametrization to filter out.  What the comparison against the group
loop cannot tell apart is not dropped from it, but gets a test of its own that
asserts the floor of it.
"""
