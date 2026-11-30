"""Test the `_sample` module of `skcomplex.core.components.laws`."""

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.laws._sample import _Move, _SampleLaw, _Sampler, _SiteObjective
from skcomplex.core.components.spaces import Neighborhood
from skcomplex.core.errors import ValidationError

SPIN = var('spin')
ENERGY = _SiteObjective(-SPIN, Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}))


def test_sample_targets_the_state_of_its_move():
    """Test that a Monte Carlo sample targets the moved state, with or without a sampler."""
    assert _SampleLaw(ENERGY, _Move(SPIN), _Sampler('glauber', 2.0))._get_targets() == (SPIN,)
    assert _SampleLaw(ENERGY, _Move(SPIN, 'random-value', values=(0.0, 1.0)))._get_targets() == (SPIN,)


@pytest.mark.parametrize(
    ('move', 'sampler', 'message'),
    [
        (_Move(SPIN, 'swap'), None, 'Unknown move'),
        (_Move(SPIN, 'function'), None, 'callable function'),
        (_Move(SPIN), _Sampler('other'), 'Unknown sampler'),
        (_Move(SPIN), _Sampler(schedule='parallel'), 'Unknown Monte Carlo schedule'),
    ],
)
def test_sample_checks_its_move_and_sampler(move, sampler, message):
    """Test that a Monte Carlo sample checks its move and its sampler."""
    with pytest.raises(ValidationError, match=message):
        _SampleLaw(ENERGY, move, sampler)._check()
