"""Test the `_composite_system` module of `skcomplex.core.engine.problems`."""

import pytest

from skcomplex.core.engine.problems import CompositeSystem
from skcomplex.core.errors import ValidationError


def test_composite_system_takes_its_time_as_a_string():
    """Test that the time of a composite is a string option that gives its time tag."""
    assert CompositeSystem(time='discrete').get_tags().system_tags.time == {'discrete'}
    assert CompositeSystem(time='static').prepare().time == 'static'


def test_composite_system_rejects_an_unknown_time():
    """Test that a composite with an unknown time names it and the known times."""
    with pytest.raises(ValidationError, match="time of CompositeSystem 'system' is 'weekly'"):
        CompositeSystem(time='weekly').prepare()
