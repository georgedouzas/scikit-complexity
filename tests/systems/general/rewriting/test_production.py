"""Test the `_production` module of `skcomplex.systems.general.rewriting`."""

import pytest

from skcomplex.core.errors import RewritingError
from skcomplex.systems.general.rewriting import ProductionLaw


@pytest.mark.parametrize(
    ('law', 'message'),
    [
        (ProductionLaw('AB', 'A'), 'one symbol or module'),
        (ProductionLaw('A', ['F', ('', (1.0,))]), 'successor of a production has the module'),
        (ProductionLaw('A', 'B', probability=2.0), r'in \[0, 1\]'),
    ],
)
def test_production_checks_its_predecessor_successor_and_probability(law, message):
    """Test that a production refuses several predecessor symbols, a module without a name, and a bad probability."""
    with pytest.raises(RewritingError, match=message):
        law._check()


def test_production_takes_a_module_as_predecessor():
    """Test that a module, a pair of a name and a tuple of parameters, is one predecessor."""
    law = ProductionLaw(('A', (1.0,)), [('F', (1.0,)), 'A'])
    law._check()
    assert law._get_value({}) == [('F', (1.0,)), 'A']
