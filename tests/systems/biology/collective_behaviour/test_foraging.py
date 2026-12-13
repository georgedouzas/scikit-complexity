"""Test the `_foraging` module of `skcomplex.systems.biology.collective_behaviour`."""

import numpy as np

from skcomplex.systems.biology.collective_behaviour import PheromoneForagingSystem

from ....conftest import _horizon


def test_pheromone_trail_marks_shortest_path():
    """Test that the pheromone along the line between nest and food ends higher than elsewhere."""
    trajectory = (
        PheromoneForagingSystem()
        .prepare()
        .system_.set_params(random_state=0)
        .prepare()
        .simulate(horizon=_horizon(600, 100))
    )
    pheromone = trajectory.get_lattice('ground/pheromone.level')[-1]
    elsewhere = np.ones(pheromone.shape, dtype=bool)
    elsewhere[5:35, 9:12] = False
    assert pheromone[5:35, 10].mean() > 2 * pheromone[elsewhere].mean()
    assert pheromone[5:35, 10].min() > 0
