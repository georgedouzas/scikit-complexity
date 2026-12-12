"""Test the `_gauge_agents` module of `skcomplex.systems.social.opinion_dynamics`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.analysis import cell_complex
from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.opinion_dynamics import GaugeNetworkAgentsSystem


def test_frustration_blocks_agreement():
    """Test that a flat ring of 12 agents agrees with zero energy, and a flux of pi keeps an energy and a twist."""
    flat = GaugeNetworkAgentsSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5)
    assert flat.get_values('energy')[-1] < 1e-10
    assert flat.get_values('twist')[-1] < 1e-5
    assert np.ptp(np.angle(np.exp(1j * flat.get_values('agents.theta')[-1]))) < 1e-5
    frustrated = GaugeNetworkAgentsSystem(flux=np.pi, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5)
    assert frustrated.get_values('energy')[-1] == pytest.approx(12 * (1 - np.cos(np.pi / 12)), abs=1e-6)
    assert frustrated.get_values('twist')[-1] == pytest.approx(np.pi, abs=1e-6)


def test_curvature_and_betti_numbers_read_the_connection():
    """Test the curvature of the connection and the Betti numbers of the ring with its one face."""
    for flux, curved in ((0.0, 0.0), (np.pi, 1.0)):
        system = GaugeNetworkAgentsSystem(flux=flux, random_state=0).prepare().system_
        space = system.elements[1].space
        curvature = cell_complex(system.get_params()['coupling__A'], kind='curvature', space=space)
        assert curvature.share[0] == curved
    assert cell_complex(None, kind='betti', space=space).betti == (1, 0, 0)


def test_flux_needs_a_loop():
    """Test that a flux on a tree raises an error, and that connections on a given graph are taken as they are."""
    with pytest.raises(ValidationError, match='needs a loop'):
        GaugeNetworkAgentsSystem(flux=1.0, graph=nx.path_graph(4), random_state=0).prepare()
    system = GaugeNetworkAgentsSystem(graph=nx.path_graph(3), connections=[0.5, -0.5], random_state=0).prepare().system_
    assert np.asarray(system.get_params()['coupling__A']).tolist() == [0.5, -0.5]
