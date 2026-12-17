"""Test the `_scenarios` module of `skcomplex.core.experiments`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import compare_scenarios
from skcomplex.core.systems import System
from skcomplex.systems.biology.epidemiology import SIRSystem
from skcomplex.systems.economics.resources import HarvestingSystem
from skcomplex.systems.mathematics.dynamical_systems import HenonMapInteraction


def series_of(path):
    """Return the scorer that gives the series of a path."""
    return lambda trajectory: np.asarray(trajectory.get_values(path), dtype=float)


def times(trajectory):
    """Return the times of a run."""
    return np.asarray(trajectory.times)


@pytest.mark.slow
def test_scenarios_override_model_parameters():
    """Test that a scenario that lowers the infection rate lowers the peak of the infected, from the same seeds."""
    scenarios = {'baseline': {}, 'distancing': {'overrides': {'beta': 0.0001}}}
    scoring = {'I': series_of('I.x')}
    result = compare_scenarios(SIRSystem(), scenarios, replicates=2, scoring=scoring, random_state=0, horizon=100)
    assert result['scenario'].tolist() == ['baseline', 'baseline', 'distancing', 'distancing']
    baseline, _, distancing, _ = result['score_I']
    assert distancing.max() < baseline.max()
    assert result['random_state'][0] == result['random_state'][2]


@pytest.mark.parametrize(
    ('scenarios', 'match'),
    [
        ({}, 'compare_scenarios takes `scenarios`, a nonempty dict'),
        (['baseline'], 'compare_scenarios takes `scenarios`, a nonempty dict'),
        ({'baseline': 1.0}, "compare_scenarios has the scenario 'baseline' in `scenarios`"),
        ({'quota': {'changes': []}}, "compare_scenarios has the unknown key 'changes' in the scenario 'quota'"),
        ({'quota': {'schedule': []}}, "compare_scenarios has the unknown key 'schedule' in the scenario 'quota'"),
    ],
)
def test_scenarios_must_be_a_dict_of_settings(scenarios, match):
    """Test that no scenario, no dict, settings that are no dict, or an unknown setting raise an error."""
    with pytest.raises(ValidationError, match=match):
        compare_scenarios(SIRSystem(), scenarios)


def _harvesting() -> System:
    """Return the components of the harvesting system, the factory of the scenario experiments."""
    return HarvestingSystem().prepare().system_


@pytest.mark.slow
def test_scenario_drive_data_change_a_parameter_at_their_time():
    """Test that halving the effort at time 50 changes the stock only after time 50, with the same seeds."""
    scenarios = {'baseline': {}, 'quota': {'data': {'harvest.effort': ([50.0], [0.025])}}}
    scoring = {'stock': series_of('land/stock.n'), 'times': times}
    result = compare_scenarios(_harvesting, scenarios, scoring=scoring, random_state=0, horizon=80)
    baseline, quota = result['score_stock']
    frames = result['score_times'][0]
    assert np.array_equal(baseline[frames <= 50], quota[frames <= 50])
    assert quota[-1] > baseline[-1]
    assert result['random_state'][0] == result['random_state'][1]


@pytest.mark.slow
def test_scenario_keeps_the_initial_value_before_its_first_change():
    """Test that a parameter keeps its initial value before its first change and the last due change after it."""
    data = {'harvest.effort': ([20.0, 50.0], [0.04, 0.025])}
    scenarios = {'baseline': {}, 'late': {'data': data}}
    scoring = {'stock': series_of('land/stock.n'), 'times': times}
    result = compare_scenarios(_harvesting, scenarios, scoring=scoring, random_state=0, horizon=80)
    baseline, late = result['score_stock']
    frames = result['score_times'][0]
    assert np.array_equal(baseline[frames <= 20], late[frames <= 20])
    assert not np.array_equal(baseline[frames > 21], late[frames > 21])


def _henon():
    """Return the Hénon map as a `System` of one element and one interaction."""
    return System(
        'henon_map',
        elements=[Element('map', values={'x': 0.0, 'y': 0.0})],
        interactions=[HenonMapInteraction('henon', target='map')],
    )


def test_scenarios_of_a_system_set_nested_parameters_and_drive_data():
    """Test that a nested parameter set before the run and a dotted parameter set from the start give the same run."""
    scenarios = {
        'baseline': {},
        'weaker': {'overrides': {'henon__a': 1.2}},
        'switched': {'data': {'henon.a': ([0.0], [1.2])}},
    }
    result = compare_scenarios(_henon(), scenarios, scoring={'x': series_of('map.x')}, horizon=10)
    baseline, weaker, switched = result['score_x']
    np.testing.assert_allclose(weaker, switched, atol=1e-12)
    assert not np.allclose(baseline, weaker)
