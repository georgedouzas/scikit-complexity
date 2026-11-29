"""Test the `_phase` module of `skcomplex.core.engine.compile`."""

import pytest

from skcomplex.core.engine.compile._phase import _Phase
from skcomplex.core.errors import ValidationError


def test_phases_keep_the_order_and_the_settings_of_the_dict():
    """Test that the phases follow the order of the dict and take the defaults for the settings left out."""
    phases = _Phase._get_phases_of('MesaSolver', {'produce': {}, 'trade': {'activation': 'simultaneous', 'repeat': 3}})
    assert phases == [_Phase('produce'), _Phase('trade', activation='simultaneous', repeat=3)]
    assert _Phase._get_phases_of('MesaSolver', None) == []


@pytest.mark.parametrize(
    ('phases', 'match'),
    [
        ([{'trade': {}}], 'MesaSolver has `phases`'),
        ({'trade': 3}, "MesaSolver has the phase 'trade' in `phases`"),
        ({'trade': {'rounds': 3}}, "MesaSolver has the unknown key 'rounds' in the phase 'trade' of `phases`"),
        ({'trade': {'activation': 'parallel'}}, "unknown activation 'parallel' in the phase 'trade'"),
        ({'trade': {'visits': -1.0}}, "phase 'trade' in `phases`, which visits -1.0 times"),
        ({'trade': {'period': 0}}, "phase 'trade' in `phases`, which runs every 0 steps"),
        ({'trade': {'repeat': 0}}, "phase 'trade' in `phases`, which repeats 0 times"),
    ],
)
def test_phases_reject_settings_they_cannot_run(phases, match):
    """Test that no dict, settings that are no dict, an unknown key, and bad settings raise an error."""
    with pytest.raises(ValidationError, match=match):
        _Phase._get_phases_of('MesaSolver', phases)
