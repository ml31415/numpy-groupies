"""Tests for the marks of :mod:`.helpers` that keep cases out of a test."""

import pytest

from numpy_groupies.tests.helpers import deselect_when


@deselect_when(lambda value: value == 1, reason="the first mark deselects 1")
@deselect_when(lambda value: value == 2, reason="the second mark deselects 2")
@pytest.mark.parametrize("value", [0, 1, 2])
def test_every_deselect_when_mark_deselects_its_cases(value):
    assert value == 0
