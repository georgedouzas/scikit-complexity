"""Test the `GeneratorTerm` class."""

import pytest

from skcomplex.components.laws.terms import GeneratorTerm
from skcomplex.errors import ValidationError


def test_check_names_generators_as_symbolic_only():
    """Test that a function as the operator of a generator raises an error naming it as symbolic only."""
    with pytest.raises(ValidationError, match=r'need symbolic operators.*`rate` of a `DynamicLaw`'):
        GeneratorTerm(print)._check()
