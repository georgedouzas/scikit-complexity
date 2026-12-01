"""Test the `_small_world_life` module of `skcomplex.systems.computer_science.automata`."""

import numpy as np
import pytest

from skcomplex.core.errors import ParameterError
from skcomplex.systems.computer_science.automata import GameOfLifeSystem, SmallWorldLifeSystem


def test_small_world_life_without_rewiring_is_the_game_of_life():
    """Test that on the unrewired Moore network the automaton follows the Game of Life on the torus."""
    trajectory = SmallWorldLifeSystem(random_state=0).set_params(random_state=0).prepare().simulate(until=40)
    alive = trajectory.get_values('cells.alive')
    lattice = (
        GameOfLifeSystem(shape=(50, 50), initial=alive[0].reshape(50, 50), random_state=0)
        .prepare()
        .simulate(until=40, dt=1)
    )
    assert np.array_equal(lattice.get_lattice('cells.alive')[-1].ravel(), alive[-1])


def test_small_world_life_keeps_eight_neighbours_and_changes_the_density_it_settles_at():
    """Test that the rewiring keeps every degree at 8 and that a random network sustains far more life."""
    assert {
        degree
        for _, degree in SmallWorldLifeSystem(shape=(20, 20), p=0.5, random_state=0)
        .prepare()
        .system_.elements[0]
        .space.graph.degree()
    } == {8}
    densities = [
        SmallWorldLifeSystem(p=p, random_state=0)
        .set_params(random_state=0)
        .prepare()
        .simulate(until=150)
        .get_values('cells.alive')[-50:]
        .mean()
        for p in (0.0, 1.0)
    ]
    assert densities[0] < 0.15
    assert densities[1] > 0.3


def test_small_world_life_rejects_a_probability_outside_the_unit_interval():
    """Test that a rewiring probability above 1 raises a parameter error."""
    with pytest.raises(ParameterError, match='rewiring probability'):
        SmallWorldLifeSystem(p=1.5, random_state=0).prepare()
