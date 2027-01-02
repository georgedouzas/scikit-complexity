"""Test the `_particles` module of `skcomplex.engine.compile`."""

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import Element, Interaction, System


def _step(agent, system):
    """Move an agent one unit along `x`."""
    del system
    agent.x += 1.0


def _get_walkers(boundary, order):
    """Return two walkers in a box of side 10 whose `x` and `y` follow rate laws of an order."""
    box = ContinuousSpace(extent=(10.0, 10.0), boundary=boundary)
    walkers = Element('walkers', states={'x': [9.0, 1.0], 'y': [5.0, 5.0]}, constants={'n_members': 2}, space=box)

    def laws(s):
        if order == 1:
            return [
                DynamicLaw(target=s.get_value('walkers.x', order=1), rate=1.0),
                DynamicLaw(target=s.get_value('walkers.y', order=1), rate=-2.0),
            ]
        return [
            DynamicLaw(target=s.get_value('walkers.x', order=2), rate=0.0),
            DynamicLaw(target=s.get_value('walkers.y', order=2), rate=0.0),
        ]

    drift = Interaction('drift', laws=laws)
    return System(components=[walkers, drift], space=box).prepare()


def test_periodic_boundary_wraps_scalar_positions_named_after_the_axes():
    """Test that walkers crossing a periodic wall come back on the opposite side, along `x` and along `y`."""
    trajectory = _get_walkers('periodic', 1).simulate(horizon=np.arange(5.0))
    assert trajectory.get_values('walkers.x')[-1].tolist() == pytest.approx([3.0, 5.0])
    assert trajectory.get_values('walkers.y')[-1].tolist() == pytest.approx([7.0, 7.0])


def test_reflecting_boundary_mirrors_scalar_positions_and_reverses_their_velocity():
    """Test that a walker moving at speed 2 bounces off the wall at 10 and comes back."""
    trajectory = _get_walkers('reflecting', 2).prepare({"walkers.x'": [2.0, 2.0]}).simulate(horizon=np.arange(3.0))
    np.testing.assert_allclose(trajectory.get_values('walkers.x'), [[9.0, 1.0], [9.0, 3.0], [7.0, 5.0]])
    assert trajectory.get_values("walkers.x'")[-1].tolist() == pytest.approx([-2.0, 2.0])


def test_periodic_boundary_leaves_agents_to_their_space():
    """Test that agents whose rule walks `x` past a periodic wall run, with no boundary law on their positions."""
    box = ContinuousSpace(extent=(10.0, 10.0), boundary='periodic')
    walkers = Element('walkers', states={'x': [8.5, 1.0], 'y': [5.0, 5.0]}, constants={'n_members': 2}, space=box)
    walk = Interaction(
        'walk',
        laws=lambda s: [DynamicLaw(target=s.get_value('walkers'), update=_step)],
    )
    trajectory = System(components=[walkers, walk], space=box).prepare().simulate(horizon=2)
    np.testing.assert_allclose(trajectory.get_agents('walkers', 2).locations, [[0.5, 5.0], [3.0, 5.0]])
