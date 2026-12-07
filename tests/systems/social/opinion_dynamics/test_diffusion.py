"""Test the `_diffusion` module of `skcomplex.systems.social.opinion_dynamics`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.opinion_dynamics import (
    InfluentialsSystem,
    ThresholdAdoptionSystem,
)

from ..conftest import _run, _values


def test_influentials_add_their_weight():
    """Test that beliefs grow by eight neighbours per agent and influentials pull agents to caring passionately."""
    plain = _run(InfluentialsSystem(n_influentials=0, random_state=0), 20)
    total = [_values(plain, 'people', 'belief', frame).sum() for frame in (0, 1)]
    assert total[1] - total[0] == 8 * 400
    swayed = _run(InfluentialsSystem(n_influentials=40, random_state=0), 20)
    passionate = [(_values(trajectory, 'people', 'caring') == 3).mean() for trajectory in (plain, swayed)]
    assert passionate[1] > passionate[0]


def test_threshold_adoption_by_infection_spreads_to_everyone():
    """Test that adoption by infection with a reach of 15 reaches everyone and never decreases."""
    trajectory = _run(ThresholdAdoptionSystem(random_state=0), 25)
    shares = [_values(trajectory, 'people', 'adopted', frame).mean() for frame in range(26)]
    assert shares[-1] == 1.0
    assert np.all(np.diff(shares) >= 0)


def test_threshold_adoption_rejects_unknown_rule():
    """Test that an unknown adoption rule raises a validation error when the system compiles."""
    with pytest.raises(ValidationError, match='Unknown adoption rule'):
        _run(ThresholdAdoptionSystem(n_agents=40, size=60.0, rule='contagion', random_state=0), 1)


def test_diffusion_interactions_hold_the_learning_and_the_reach():
    """Test that the learning holds its increment and the adoption its reach, both followed after `set_params`."""
    plain = InfluentialsSystem(n_influentials=0, random_state=0).prepare().system_
    assert plain.get_params()['learning__learning'] == 1.0
    trajectory = _run(plain.set_params(learning__learning=2.0), 1)
    total = [_values(trajectory, 'people', 'belief', frame).sum() for frame in (0, 1)]
    assert total[1] - total[0] == 2 * 8 * 400
    adoption = ThresholdAdoptionSystem(random_state=0).prepare().system_
    assert adoption.get_params()['adoption__reach'] == 15.0
    trajectory = _run(adoption.set_params(adoption__reach=1e-6, shift__probability=0.0), 5)
    assert _values(trajectory, 'people', 'adopted').mean() == _values(trajectory, 'people', 'adopted', 0).mean()


def test_diffusion_interactions_hold_the_influence_and_the_thresholds():
    """Test that the learning holds the influence and the adoption the thresholds of every agent."""
    plain = InfluentialsSystem(n_influentials=0, random_state=0).prepare().system_
    assert np.shape(plain.get_params()['learning__influence']) == (400,)
    trajectory = _run(plain.set_params(learning__influence=np.full(400, 3.0)), 1)
    total = [_values(trajectory, 'people', 'belief', frame).sum() for frame in (0, 1)]
    assert total[1] - total[0] == 3 * 8 * 400
    adoption = ThresholdAdoptionSystem(n_agents=100, rule='influence', random_state=0).prepare().system_
    assert np.shape(adoption.get_params()['adoption__threshold']) == (100,)
    trajectory = _run(adoption.set_params(adoption__threshold=100.0), 5)
    assert _values(trajectory, 'people', 'adopted').mean() == _values(trajectory, 'people', 'adopted', 0).mean()
