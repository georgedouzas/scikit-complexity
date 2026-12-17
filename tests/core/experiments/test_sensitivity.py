"""Test the `_sensitivity` module of `skcomplex.core.experiments`."""

import math

import pytest
from sage.all__sagemath_symbolics import sin

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sensitivity
from skcomplex.core.systems import System
from skcomplex.core.types import Observable
from skcomplex.systems.biology.ecology import LogisticGrowthSystem
from skcomplex.systems.mathematics.dynamical_systems import HenonMapInteraction


def _ishigami(s):
    """Return the Ishigami function of the point's coordinates."""
    return sin(s.p.x1) + 7 * sin(s.p.x2) ** 2 + 0.1 * s.p.x3**4 * sin(s.p.x1)


@pytest.mark.extra('inference')
@pytest.mark.slow
def test_sobol_indices_of_ishigami():
    """Test that Sobol first-order indices of the Ishigami function match the known values within 0.05."""
    point = Element('p', values={'x1': 0.0, 'x2': 0.0, 'x3': 0.0})
    system = System(elements=[point], observables=[Observable('y', _ishigami)])
    bounds = {f'p.x{index}': (-math.pi, math.pi) for index in (1, 2, 3)}
    analysis = sensitivity(system, bounds, scoring='y', method_params={'n_samples': 2048}, random_state=0, horizon=0)
    expected = {'p.x1': 0.3139, 'p.x2': 0.4424, 'p.x3': 0.0}
    for name, value in expected.items():
        assert analysis.first_order[name] == pytest.approx(value, abs=0.05)
    assert analysis.total_order['p.x1'] == pytest.approx(0.5576, abs=0.05)
    assert analysis.ranking[0] == 'p.x1'


@pytest.mark.slow
@pytest.mark.parametrize('method', [pytest.param('morris', marks=pytest.mark.extra('inference')), 'oat'])
def test_morris_and_one_at_a_time_rank_parameters(method):
    """Test that Morris screening and one-at-a-time effects rank the carrying capacity first for the final size."""
    bounds = {'growth.r': (0.5, 1.0), 'growth.K': (50.0, 150.0)}
    analysis = sensitivity(
        LogisticGrowthSystem(),
        bounds,
        scoring='population.x',
        method=method,
        random_state=0,
        horizon=20,
    )
    assert analysis.ranking[0] == 'growth.K'
    assert analysis.inputs.shape == (len(analysis.outputs), 2)


def test_model_parameters_are_inputs():
    """Test that model parameters rank like the dotted paths of the parameters they set."""
    bounds = {'r': (0.5, 1.0), 'K': (50.0, 150.0)}
    analysis = sensitivity(LogisticGrowthSystem(), bounds, scoring='population.x', method='oat', horizon=20)
    assert analysis.ranking == ['K', 'r']


def test_sensitivity_check_rejects_an_unknown_method_and_a_bad_scorer():
    """Test that an unknown method, an unknown setting, or a scorer that is no path or function fail with an error."""
    with pytest.raises(ValidationError, match="sensitivity has method='fast'"):
        sensitivity(LogisticGrowthSystem(), {'r': (0.5, 1.0)}, method='fast', scoring='y')
    with pytest.raises(ValidationError, match="which the method 'oat' does not take"):
        sensitivity(LogisticGrowthSystem(), {'r': (0.5, 1.0)}, method='oat', method_params={'n': 4}, scoring='y')
    with pytest.raises(ValidationError, match="The scorer 'score' of `scoring` is None"):
        sensitivity(LogisticGrowthSystem(), {'r': (0.5, 1.0)}, method='oat', scoring=None)


def _henon():
    """Return the Hénon map as a `System` of one element and one interaction."""
    return System(
        'henon_map',
        elements=[Element('map', values={'x': 0.0, 'y': 0.0})],
        interactions=[HenonMapInteraction('henon', target='map')],
    )


def test_sensitivity_of_a_system_by_nested_name_and_path():
    """Test that the inputs of a `System` may be nested parameters and dotted paths, and that both move the output."""
    bounds = {'henon__a': (1.1, 1.3), 'henon.b': (0.2, 0.3)}
    result = sensitivity(_henon(), bounds, scoring='map.x', method='oat', horizon=3)
    assert sorted(result.ranking) == ['henon.b', 'henon__a']
    assert all(effect != 0 for effect in result.effects.values())
