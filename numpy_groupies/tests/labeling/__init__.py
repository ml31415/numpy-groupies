"""The tests of the labelling: the labels of the values, of the group indices and of the datetimes.

``test_to_labels.py`` asks every backend that labels the same questions (the
``impl`` fixture), against the reference of ``numpy_groupies.reference_labels``.
``test_numba.py`` and ``test_hashing.py`` hold what only the numba backend
has - the jitted callers, the table, the threads and the hashes - and the
functions with one implementation have a module each.
"""
