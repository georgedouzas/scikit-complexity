"""Test the `_obesity` module of `skcomplex.systems.social.organizations`."""

import numpy as np

from skcomplex.systems.social.organizations import (
    ObesitySystem,
    basal_metabolic_rate,
)

from ..conftest import _run, _values


def test_obesity_weight_follows_meals():
    """Test that people stay within the grid and that heavy eaters near every restaurant gain weight."""
    trajectory = _run(ObesitySystem(n_people=30, n_places=10, size=50.0, reach=100.0, random_state=0), 28)
    locations = trajectory.get_agents('people', 28).locations
    assert locations.min() >= 0
    assert locations.max() <= 50
    habits = np.arange(30) % 3
    gain = _values(trajectory, 'people', 'weight') - _values(trajectory, 'people', 'weight', 0)
    assert gain[habits == 2].mean() > gain[habits == 0].mean()
    assert basal_metabolic_rate(70.0, 175.0, 30.0, 0.0) < basal_metabolic_rate(70.0, 175.0, 30.0, 1.0)


def test_obesity_gains_follow_habits_whatever_the_access():
    """Test that people with no restaurant within reach still eat, so mean gains rise from low to high habits."""
    trajectory = _run(ObesitySystem(random_state=0), 70)
    habits = np.arange(100) % 3
    meals = _values(trajectory, 'restaurants', 'sold').sum()
    assert meals == 3 * 70 * len(habits)
    gain = _values(trajectory, 'people', 'weight') - _values(trajectory, 'people', 'weight', 0)
    means = [gain[habits == habit].mean() for habit in range(3)]
    assert means[0] < means[1] < means[2]


def test_obesity_holds_the_activity_on_the_diet():
    """Test that the activity factor is a parameter of the diet, not of the people."""
    params = ObesitySystem(n_people=10, n_places=5, activity=1.9, random_state=0).prepare().system_.get_params()
    assert params['diet__activity'] == 1.9
    assert 'people__activity' not in params


def test_obesity_holds_the_traits_of_the_people_on_the_diet_and_the_meals():
    """Test that the diet holds the body of every person and the meals the habits and kinds, moved by `set_params`."""
    system = ObesitySystem(n_people=12, n_places=4, random_state=0).prepare().system_
    params = system.get_params()
    assert np.shape(params['diet__height']) == np.shape(params['meals__habit']) == (12,)
    assert np.shape(params['meals__kind']) == (4,)
    light = system.set_params(meals__habit=np.zeros(12)).prepare().simulate(horizon=14)
    heavy = system.set_params(meals__habit=np.full(12, 2.0)).prepare().simulate(horizon=14)
    assert _values(heavy, 'people', 'weight').mean() > _values(light, 'people', 'weight').mean()
