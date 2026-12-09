"""Test the `_forest_size_structure` module of `skcomplex.systems.biology.ecology`."""

import numpy as np

from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.systems.biology.ecology import ForestSizeStructureSystem

from ....conftest import _horizon


def test_forest_size_structure_edges_deplete_small_trees():
    """Test that the strip edges hold fewer trees than the bulk, and deplete small trees more than tall ones."""
    system = ForestSizeStructureSystem(positions=20, heights=40, top=10.0).prepare().system_
    trajectory = system.set_params(solver=RungeKuttaSolver(dt=0.1)).prepare().simulate(horizon=_horizon(60, 60))
    density = trajectory.get_values('forest.x')[-1].reshape(20, 40)
    edge, bulk = density[0], density[10]
    assert edge.sum() < 0.8 * bulk.sum()
    assert edge[0] / bulk[0] < edge[-10] / bulk[-10]
    assert np.all(density >= 0)


def test_forest_size_structure_reaches_a_stationary_density():
    """Test that the density of the strip settles, changing by less than one percent over the last ten time units."""
    system = ForestSizeStructureSystem(positions=10, heights=30, top=10.0, width=4.0).prepare().system_
    trajectory = system.set_params(solver=RungeKuttaSolver(dt=0.1)).prepare().simulate(horizon=_horizon(120, 10))
    values = trajectory.get_values('forest.x')
    assert np.abs(values[-1] - values[-2]).max() < 0.01 * np.abs(values[-1]).max()
