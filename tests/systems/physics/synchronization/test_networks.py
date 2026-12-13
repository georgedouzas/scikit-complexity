"""Test the `_networks` module of `skcomplex.systems.physics.synchronization`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.physics.synchronization import (
    CoupledMapLatticesOnNetworksSystem,
    LogisticCouplingInteraction,
    LogisticNodeElement,
)

from ..conftest import _run_observed


def test_logistic_coupling_mixes_the_map_with_the_mean_map_of_the_neighbours():
    """Test that one step gives `(1 - epsilon) f(x_i) + epsilon mean_j f(x_j)`, and `(1 - epsilon) f(x_i)` alone."""
    graph = nx.path_graph(3)
    graph.add_node(3)
    x = np.array([0.1, 0.3, 0.6, 0.2])
    maps = LogisticNodeElement('maps', x=x, space=NetworkSpace(graph))
    coupling = LogisticCouplingInteraction('coupling', target='maps', r=3.7, epsilon=0.3)
    system = System(elements=[maps], interactions=[coupling])
    values = system.prepare().simulate(horizon=1).get_values('maps.x')[-1]
    f = 3.7 * x * (1 - x)
    neighbours = np.array([f[1], (f[0] + f[2]) / 2, f[1], 0.0])
    np.testing.assert_allclose(values, 0.7 * f + 0.3 * neighbours, atol=1e-12)


def test_coupled_maps_reject_an_unknown_graph():
    """Test that an unknown generator raises an error naming the system and the generators."""
    with pytest.raises(ValidationError, match=r"graph of CoupledMapLatticesOnNetworksSystem 'system'.*watts_strogatz"):
        CoupledMapLatticesOnNetworksSystem(n_nodes=10, graph='lattice').prepare()


@pytest.mark.parametrize(('epsilon', 'synchronized'), [(0.2, False), (0.9, True)])
def test_coupled_maps_on_networks_synchronize_at_strong_coupling(epsilon, synchronized):
    """Test that chaotic logistic maps on a network fall onto one orbit at strong coupling and stay apart at weak."""
    system = CoupledMapLatticesOnNetworksSystem(n_nodes=100, epsilon=epsilon, random_state=0)
    spread = np.asarray(
        _run_observed(system, 200.0, 1.0).get_values('spread'),
    )
    assert spread[0] > 0.05
    assert bool(spread[-10:].mean() < 1e-6) is synchronized
