"""Test the `DissipatorTerm` class."""

import pytest

from skcomplex.components.laws.terms import DissipatorTerm, GeneratorTerm
from skcomplex.components.laws.utils import local_operator
from skcomplex.engine._utils import symbol
from skcomplex.errors import ValidationError


def test_check_names_dissipators_as_symbolic_only():
    """Test that a function as the operator of a dissipator raises an error naming it as symbolic only."""
    with pytest.raises(ValidationError, match=r'need symbolic operators.*`rate` of a `DynamicLaw`'):
        DissipatorTerm(print)._check()


def test_laws_reject_values_that_are_not_operators():
    """Test that the operator laws check their operator and rate."""
    with pytest.raises(ValidationError, match='generator takes'):
        GeneratorTerm(1.0)._check()
    with pytest.raises(ValidationError, match='dissipator takes'):
        DissipatorTerm('q')._check()
    with pytest.raises(ValidationError, match='rate'):
        DissipatorTerm(local_operator(symbol('q'), 'minus'), local_operator(symbol('q'), 'z'))._check()
