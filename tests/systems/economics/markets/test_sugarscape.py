"""Test the `_sugarscape` module of `skcomplex.systems.economics.markets`."""

import json
from importlib.resources import files

import numpy as np
import pytest

from skcomplex.core.analysis import distribution
from skcomplex.systems.economics.markets import SugarscapeSystem

RECORDED_DEFAULTS = 'recorded_sugarscape_defaults.json'
TRAITS = {'vision': (1, 6), 'metabolism': (1, 4), 'lifespan': (5, 10)}


def test_sugarscape_defaults_keep_the_recorded_run():
    """Test that immortal foragers without replacement repeat the run recorded before lifespans were added."""
    recorded = json.loads((files(__package__) / RECORDED_DEFAULTS).read_text())
    trajectory = SugarscapeSystem(shape=(20, 20), n_foragers=50, random_state=0).prepare().simulate(until=50)
    for frame, values in recorded.items():
        snapshot = trajectory.get_agents('foragers', int(frame))
        assert snapshot.ids.tolist() == values['ids']
        np.testing.assert_array_equal(np.asarray(snapshot.values['sugar'], dtype=float), values['sugar'])
        np.testing.assert_array_equal(np.asarray(snapshot.locations).astype(int), np.asarray(values['locations']))


def test_sugarscape_foragers_die_out_without_replacement():
    """Test that foragers that live at most 100 steps are all dead after 101 steps without replacement."""
    system = SugarscapeSystem(shape=(20, 20), n_foragers=50, lifespan=(60, 100), random_state=0)
    trajectory = system.prepare().simulate(until=102)
    assert trajectory.get_agents('foragers', 102).ids.size == 0
    assert trajectory.get_values('population')[-1] == 0


@pytest.fixture(scope='module')
def replaced():
    """Return the run of 250 foragers of lifespans from 60 to 100 that are replaced when they die."""
    system = SugarscapeSystem(n_foragers=250, lifespan=(60, 100), replace=True, random_state=0).prepare()
    return system, system.simulate(until=500)


@pytest.mark.slow
def test_sugarscape_population_stays_constant_with_replacement(replaced):
    """Test that the population stays at 250, no forager is older than 100, and the Gini coefficient is stationary."""
    _, trajectory = replaced
    assert set(np.asarray(trajectory.get_values('population')).astype(int).tolist()) == {250}
    assert max(float(trajectory.get_agents('foragers', frame).values['age'].max()) for frame in range(501)) <= 100
    gini = np.asarray(trajectory.get_values('gini'), dtype=float)
    assert abs(gini[400:501].mean() - gini[300:400].mean()) < 0.03


def test_sugarscape_replaced_foragers_draw_new_traits():
    """Test that a replaced forager draws its vision, metabolism, sugar, and lifespan anew within the ranges."""
    system = SugarscapeSystem(
        shape=(20, 20),
        n_foragers=50,
        lifespan=(5, 10),
        replace=True,
        random_state=0,
    ).prepare()
    trajectory = system.simulate(until=30)
    assert set(np.asarray(trajectory.get_values('population')).astype(int).tolist()) == {50}
    traits = {name: np.asarray(trajectory.get_values(f'foraging.{name}'), dtype=float) for name in TRAITS}
    for name, (low, high) in TRAITS.items():
        assert np.all((traits[name] >= low) & (traits[name] <= high))
        assert np.any(traits[name][-1] != traits[name][0])
    assert np.all(traits['vision'] == np.round(traits['vision']))
    assert np.all(traits['lifespan'] == np.round(traits['lifespan']))
    snapshot = trajectory.get_agents('foragers', 30)
    ages, sugar = snapshot.values['age'], snapshot.values['sugar']
    assert np.all(ages <= 10)
    assert np.any(ages == 0)
    assert np.all((sugar[ages == 0] >= 5) & (sugar[ages == 0] <= 25))
    assert len({tuple(cell) for cell in np.asarray(snapshot.locations).astype(int).tolist()}) == 50


def test_sugarscape_carrying_capacity_and_inequality():
    """The population falls to a stable carrying capacity and the wealth becomes unequal."""
    system = SugarscapeSystem(shape=(30, 30), n_foragers=200, random_state=0).prepare().system_
    trajectory = (
        system.set_params(random_state=0)
        .prepare()
        .simulate(
            until=80,
        )
    )
    population, inequality = trajectory.get_values('population'), trajectory.get_values('gini')
    initial = distribution(trajectory.get_agents('foragers', 0).values['sugar'], kind='gini')
    assert population[-1] < 200
    assert abs(population[-1] - population[-20]) <= 0.05 * population[-1]
    assert inequality[-1] > 0.3
    assert inequality[-1] > initial.gini + 0.05


def test_landscape_rises_to_four_at_the_peaks_and_vanishes_in_the_corners():
    """Test that the capacity rings reach 4 near the peaks and 0 in the far corners."""
    capacity = SugarscapeSystem._get_landscape(50, 50)
    assert (float(capacity.max()), float(capacity[0, 49])) == (4.0, 0.0)


def test_sugarscape_foraging_holds_the_metabolism_and_vision_of_every_forager():
    """Test that the foraging holds the traits of every forager, and foragers that burn nothing never starve."""
    system = SugarscapeSystem(shape=(20, 20), n_foragers=50, random_state=0).prepare().system_
    assert system.get_params()['foraging__metabolism'].shape == (50,)
    system.set_params(foraging__metabolism=0.0, foraging__vision=1.0)
    assert system.prepare().simulate(until=10).get_values('population')[-1] == 50
