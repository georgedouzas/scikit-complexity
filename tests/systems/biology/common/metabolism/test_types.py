"""Test the `types` module of `skcomplex.systems.biology.common.metabolism`."""

import typing
from collections.abc import Mapping

from skcomplex.systems.biology.common.metabolism.types import Reaction


def test_reaction_is_a_tuple_of_coefficients_bounds_and_rule():
    """Test that a reaction holds its coefficients, its lower and upper bounds, and its gene rule."""
    assert typing.get_args(Reaction.__value__) == (Mapping[str, float], float, float, str)
