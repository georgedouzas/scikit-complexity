"""Test the subshift spec."""

import pytest

from skcomplex.core.components import Subshift
from skcomplex.core.components.spaces import Neighborhood
from skcomplex.core.errors import ValidationError

PAIR = Neighborhood('lattice', {'offsets': ((0,), (1,))})


def test_alphabet_holds_the_values_of_a_cell():
    """Test that the alphabet holds the values 0 to states - 1."""
    assert list(Subshift(PAIR, ((1, 1),), 3).alphabet) == [0, 1, 2]


def test_check_rejects_invalid_patterns():
    """Test that forbidden patterns of different lengths or with values outside the states are rejected."""
    with pytest.raises(ValidationError, match='differ in length'):
        Subshift(PAIR, ((1, 1), (1,)))._check()
    with pytest.raises(ValidationError, match='outside 0 to 1'):
        Subshift(PAIR, ((2, 1),))._check()
