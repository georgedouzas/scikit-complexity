"""Test the interaction, the system of laws that change the values of elements."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import pytest

from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction


def test_lone_interaction_runs():
    """Test that a lone interaction with constants has a static run that lists its constants."""
    field = Interaction('field', constants={'g': 9.81}).prepare()
    assert field.constants_ == ('field.g',)
    assert field.states_ == ()


@pytest.mark.parametrize(
    ('component', 'held', 'other'),
    [
        (Element('ball', states={'x': 1.0}, components=[Interaction('gravity')]), 'element', 'interaction'),
        (Interaction('forces', components=[Element('ball', states={'x': 1.0})]), 'interaction', 'element'),
    ],
)
def test_named_use_rejects_a_component_of_another_kind(component, held, other):
    """Test that an element holds elements only and an interaction interactions only, with an error naming both."""
    pattern = rf"holds the {other} .*, but an {held} holds {held}s only\. A System holds components of every kind"
    with pytest.raises(ValidationError, match=pattern):
        component.prepare()
