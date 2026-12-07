"""Test the `types` module of `skcomplex.systems.general.matching`."""

import typing

from skcomplex.systems.general.matching.types import Match


def test_match_is_a_tuple_of_both_sides_the_quantity_and_the_value():
    """Test that a match holds the requester, the provider, the quantity, and the value per unit."""
    assert typing.get_args(Match.__value__) == (object, object, float, float)
