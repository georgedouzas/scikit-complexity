"""Test the `_zones` module of `skcomplex.systems.biology.collective_behaviour`."""

import math

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.collective_behaviour import ZoneCouplingInteraction


def _velocities(locations, velocities, **arguments):
    """Return the velocities of agents after one step of an agent coupling over radii."""
    space = ContinuousSpace(extent=(10.0, 10.0))
    values = {
        'x': np.array([item[0] for item in locations]),
        'y': np.array([item[1] for item in locations]),
        'vx': np.array([item[0] for item in velocities], dtype=float),
        'vy': np.array([item[1] for item in velocities], dtype=float),
    }
    agents = Element('agents', values=values, n_members=len(locations), space=space)
    coupling = ZoneCouplingInteraction('coupling', target='agents', write=('vx', 'vy'), **arguments)
    system = System(elements=[agents], interactions=[coupling], space=space, random_state=0)
    snapshot = system.prepare().simulate(horizon=1).get_agents('agents', 1)
    return np.stack([snapshot.values['vx'], snapshot.values['vy']], axis=1)


def test_coupling_agents_over_radii_by_priority():
    """Test that only the radii of the highest priority that hold another agent add their reduced terms."""
    radii = (
        (1.0, lambda agent, other, system: (1.0, 0.0), 'sum', 1),
        (5.0, lambda agent, other, system: (0.0, 1.0), 'sum', 0),
        (5.0, lambda agent, other, system: (0.0, 2.0), 'mean', 0),
    )
    found = _velocities([(1.0, 1.0), (1.5, 1.0), (4.0, 1.0)], [(0.0, 0.0)] * 3, radii=radii)
    np.testing.assert_allclose(found, [[1.0, 0.0], [1.0, 0.0], [0.0, 4.0]])


def test_coupling_agents_with_clamped_turn_and_norm():
    """Test that the agent coupling turns the vector by at most the largest angle and clips its norm."""
    radii = [(5.0, lambda agent, other, system: (-1.0, 3.0), 'sum', 0)]
    found = _velocities([(1.0, 1.0), (2.0, 1.0)], [(1.0, 0.0)] * 2, radii=radii, max_angle=0.5, max_norm=2.0)
    np.testing.assert_allclose(found, [[2 * math.cos(0.5), 2 * math.sin(0.5)]] * 2)


def test_coupling_agents_combine_reduction_and_priority():
    """Test that the combination of the agent form reads the reduction and its priority, or `None` for no agent."""
    radii = [(1.0, lambda agent, other, system: (1.0, 0.0), 'sum', 2)]

    def combine(agent, system, reduction, priority):
        return (0.0, -1.0) if reduction is None else (float(priority), 0.0)

    found = _velocities([(1.0, 1.0), (1.5, 1.0), (8.0, 8.0)], [(0.0, 0.0)] * 3, radii=radii, combine=combine)
    np.testing.assert_allclose(found, [[2.0, 0.0], [2.0, 0.0], [0.0, -1.0]])


def test_check_needs_radii():
    """Test that a zone coupling needs at least one radius."""
    with pytest.raises(ValidationError, match='at least one radius'):
        ZoneCouplingInteraction('coupling', target='agents').prepare()


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ({'radii': [(1.0, lambda agent, other, system: (0.0,), 'max', 0)]}, "item 0 of the radii .* reduction 'max'"),
        ({'radii': [(1.0, 'term', 'sum', 0)]}, 'item 0 of the radii .* not callable'),
        ({'radii': [(-1.0, lambda agent, other, system: (0.0,), 'sum', 0)]}, 'item 0 of the radii .* nonnegative'),
        (
            {'radii': [(1.0, lambda agent, other, system: (0.0,))]},
            r'item 0 of the radii .* tuple \(radius, function, reduce, priority\)',
        ),
        ({'max_angle': -0.1}, "max_angle of the zone coupling 'coupling'"),
        ({'min_norm': -1.0}, "min_norm of the zone coupling 'coupling'"),
    ],
)
def test_check_names_the_coupling_and_the_invalid_setting(arguments, message):
    """Test that preparing a zone coupling with an invalid radius or bound raises an error naming both."""
    radii = [(1.0, lambda agent, other, system: (0.0,), 'sum', 0)]
    coupling = ZoneCouplingInteraction('coupling', target='agents', **{'radii': radii, **arguments})
    with pytest.raises(ValidationError, match=message):
        coupling.prepare()


def test_coupling_agents_writes_primed_values():
    """Test that the agent coupling writes the velocities `x'` and `y'` named with a prime."""
    space = ContinuousSpace(extent=(10.0, 10.0))
    values = {'x': np.array([1.0, 1.5]), 'y': np.array([1.0, 1.0]), "x'": np.zeros(2), "y'": np.zeros(2)}
    agents = Element('agents', values=values, n_members=2, space=space)
    radii = [(1.0, lambda agent, other, system: (1.0, -1.0), 'sum', 0)]
    coupling = ZoneCouplingInteraction('coupling', target='agents', write=("x'", "y'"), radii=radii)
    system = System(elements=[agents], interactions=[coupling], space=space, random_state=0)
    snapshot = system.prepare().simulate(horizon=1).get_agents('agents', 1)
    np.testing.assert_allclose(np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1), [[1.0, -1.0]] * 2)
