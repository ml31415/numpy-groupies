"""The tests of the kernels of ``numpy_groupies.npg_numba``.

The kernels share their compiled drivers with the python-level
``aggregate()``, so value-parity with the (elsewhere exhaustively tested)
layer-2 results is the contract here; every kernel is therefore called from
jitted code *and* from python, which is the other way into the same driver.
The explicitly documented deviations (the dtype approximations of the kernels,
the fill defaults, the input checks of the python call) get their own tests.
"""
