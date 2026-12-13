"""Test the `_flow` module of `skcomplex.systems.general.dynamics`."""

import numpy as np
import pytest

from skcomplex.core.analysis import loops
from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.general.dynamics import FlowInteraction


def _population(flows, params=None):
    """Return a population whose flows and their parameters are given."""
    population = Element('population', values={'n': 10.0, 'm': 0.0})
    return System(
        elements=[population],
        interactions=[FlowInteraction('flows', target='population', flows=flows, params=params)],
    )


def test_flow_takes_from_one_stock_what_it_gives_to_the_other():
    """Test that a flow between two stocks keeps their total and is recorded under its name."""
    system = _population({'deaths': ('n', 'm', lambda s: s.d * s.target.n)}, {'d': 0.05})
    trajectory = system.prepare().simulate(horizon=np.arange(3.0))
    n, m = trajectory.get_values('population.n'), trajectory.get_values('population.m')
    np.testing.assert_allclose(n + m, 10.0)
    np.testing.assert_allclose(trajectory.get_values('population.deaths'), 0.05 * n)


def test_flows_hold_a_parameter_they_share_once():
    """Test that two flows that read one parameter compile it once, and `set_params` moves it."""
    flows = {'births': (None, 'n', lambda s: s.r * s.target.n), 'deaths': ('n', None, lambda s: s.r * s.target.n)}
    system = _population(flows, {'r': 0.1})
    assert [name for name in system.prepare().parameters_ if name.endswith('.r')] == ['flows.r']
    trajectory = system.set_params(flows__r=0.2).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('population.births'), 0.2 * trajectory.get_values('population.n'))


def test_flows_with_the_environment_close_a_loop_through_their_stock():
    """Test that births reinforce and deaths balance a population, as loops through each flow."""
    flows = {'births': (None, 'n', lambda s: s.b * s.target.n), 'deaths': ('n', None, lambda s: s.d * s.target.n)}
    analysis = loops(_population(flows, {'b': 0.1, 'd': 0.05}).prepare())
    assert dict(zip(analysis.loops, analysis.polarities, strict=True)) == {
        ('population.n', 'population.births'): 'reinforcing',
        ('population.n', 'population.deaths'): 'balancing',
    }
    assert analysis.graph.edges['population.deaths', 'population.n']['sign'] == -1


def test_flow_of_no_stock_is_rejected():
    """Test that a flow that neither leaves nor enters a stock names itself."""
    with pytest.raises(ValidationError, match="'leak' of 'flows' neither leaves nor enters"):
        _population({'leak': (None, None, lambda s: 1.0)}).prepare()
