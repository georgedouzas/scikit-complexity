"""Test the `_substitution` module of `skcomplex.systems.general.rewriting`."""

import pytest

from skcomplex.core.errors import RewritingError
from skcomplex.systems.general.rewriting import SubstitutionLaw


@pytest.mark.parametrize(
    ('pieces', 'message'),
    [
        ([('interval', 0.5)], 'a prototile name and a dict'),
        ([('interval', {'size': 0.5})], "Unknown key 'size' in a map of the pieces of the substitution of 'interval'"),
        ([('interval', {'translation': (1, 0, 0)})], "'translation'"),
        ([('interval', {'matrix': [[1, 0], [0, 1]]})], "'matrix'"),
    ],
)
def test_substitution_checks_its_pieces(pieces, message):
    """Test that a substitution refuses pieces that are no pair of a name and a valid dict of an affine map."""
    with pytest.raises(RewritingError, match=message):
        SubstitutionLaw('interval', pieces)._check()


def test_substitution_evaluates_its_maps_with_defaults():
    """Test that the value of a substitution gives every map its scale, rotation, and translation, with defaults."""
    law = SubstitutionLaw('interval', [('interval', {'scale': 0.5})])
    assert law._get_value({}) == [('interval', (0.5, 0.0, (0.0, 0.0)))]
