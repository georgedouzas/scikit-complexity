"""Test the `_adaptive` module of `skcomplex.systems.biology.epidemiology`."""

import networkx as nx
import numpy as np
import pytest
from scipy.optimize import brentq

from skcomplex.core.errors import ValidationError
from skcomplex.systems import all_systems
from skcomplex.systems.biology.epidemiology import (
    ActivityDrivenEpidemicsSystem,
    AdaptiveSISSystem,
    ContactNetworkEpidemicSystem,
    QuenchedMeanFieldSISSystem,
)

from ..conftest import _run

SYSTEMS = {
    'biology/epidemiology': {
        'QuenchedMeanFieldSISSystem',
        'AdaptiveSISSystem',
        'ActivityDrivenEpidemicsSystem',
        'ContactNetworkEpidemicSystem',
    },
    'biology/ecology': {'SequentiallyLinearEcosystemSystem'},
    'biology/evolution': {'JainKrishnaSystem', 'SoleManrubiaSystem'},
}


@pytest.mark.parametrize(('field', 'names'), list(SYSTEMS.items()))
def test_all_systems_lists_the_network_systems(field, names):
    """Test that `all_systems` lists the network systems of every subfield with descriptions and references."""
    systems = dict(all_systems(field=field))
    assert names <= set(systems)
    assert all('\nReferences:\n' in str(systems[name].__doc__) for name in names)


def test_quenched_mean_field_threshold_is_the_inverse_spectral_radius():
    """Test that the infection dies out below the inverse of the largest adjacency eigenvalue and persists above."""
    graph = QuenchedMeanFieldSISSystem(random_state=1).prepare().system_.elements[0].space.graph
    threshold = 1 / max(np.linalg.eigvalsh(nx.to_numpy_array(graph)))
    below = _run(QuenchedMeanFieldSISSystem(lam=0.5 * threshold, random_state=1), 40, 0.5).get_values('nodes.p')[-1]
    above = _run(QuenchedMeanFieldSISSystem(lam=2 * threshold, random_state=1), 40, 0.5).get_values('nodes.p')[-1]
    assert below.max() < 1e-6
    assert above.mean() > 0.1


def test_rewiring_lowers_the_prevalence_of_adaptive_sis():
    """Test that rewiring away from infected neighbours lowers the prevalence and keeps the number of edges."""
    static = _run(AdaptiveSISSystem(w=0.0, random_state=1), 30, 1.0)
    adaptive = _run(AdaptiveSISSystem(w=4.0, random_state=1), 30, 1.0)
    prevalence = [np.nanmean(item.get_values('hosts.i')[10:]) for item in (static, adaptive)]
    assert prevalence[0] > 0.3
    assert prevalence[1] < 0.5 * prevalence[0]
    assert adaptive.get_network(-1).sources.size == adaptive.get_network(0).sources.size


def test_activity_driven_edges_last_one_step_and_spread_above_threshold():
    """Test that the edges of a step vanish at the next step, and the infection spreads only above threshold."""
    above = _run(ActivityDrivenEpidemicsSystem(lam=0.9, random_state=1), 100, 1.0)
    below = _run(ActivityDrivenEpidemicsSystem(lam=0.05, random_state=1), 100, 1.0)
    assert np.nanmean(above.get_values('hosts.i')[-20:]) > 0.1
    assert np.nanmean(below.get_values('hosts.i')[-1]) == 0.0
    first, second = above.get_network(50), above.get_network(51)
    assert first.sources.size > 0
    assert not set(first.edges.tolist()) & set(second.edges.tolist())


def test_contact_network_epidemic_spreads_along_a_path_from_the_chosen_node():
    """Test that an epidemic started at node 0 of a path infects at every frame a path of nodes from node 0."""
    start = np.zeros(10)
    start[0] = 1.0
    system = ContactNetworkEpidemicSystem(
        graph=nx.path_graph(10),
        compartments='sir',
        gamma=0.0,
        random_state=0,
    ).prepare()
    states = system.prepare({'hosts.state': start}).simulate(horizon=20.0).get_values('hosts.state')
    counts = (states == 1).sum(axis=1)
    assert counts[-1] > 1
    for row, count in zip(states, counts, strict=True):
        assert (row[:count] == 1).all()
        assert (row[count:] == 0).all()


@pytest.mark.slow
def test_contact_network_sir_final_size_follows_the_transmissibility():
    """Test that large SIR outbreaks remove the share `S` that solves `S = 1 - exp(-5 T S)` with `T = 1 / 3`."""
    graph = nx.gnp_random_graph(1000, 5 / 999, seed=0)
    system = ContactNetworkEpidemicSystem(graph=graph, beta=0.5, gamma=1.0, random_state=np.random.default_rng(0))
    system.prepare()
    start = np.zeros(1000)
    start[0] = 1.0
    shares = []
    for _ in range(200):
        last = system.prepare({'hosts.state': start}).simulate(horizon=60.0)
        final = last.get_values('hosts.state')[-1]
        assert not (final == 1).any()
        shares.append((final == 2).mean())
    shares = np.asarray(shares)
    expected = brentq(lambda share: share - 1 + np.exp(-5 * share / 3), 1e-6, 1.0)
    assert shares[shares > 0.1].mean() == pytest.approx(expected, abs=0.05)


def test_contact_network_sis_settles_at_an_endemic_state():
    """Test that SIS above its threshold on a random regular graph removes no host and keeps infected ones."""
    graph = nx.random_regular_graph(6, 500, seed=0)
    system = ContactNetworkEpidemicSystem(graph=graph, compartments='sis', infected=0.1, random_state=0).prepare()
    states = system.simulate(horizon=30.0).get_values('hosts.state')
    assert not (states == 2).any()
    assert (states[-20:] == 1).mean() > 0.3


def test_contact_network_epidemic_rejects_unknown_compartments():
    """Test that unknown compartments raise an error that lists the compartments."""
    with pytest.raises(ValidationError, match='Use one of sir, sis'):
        ContactNetworkEpidemicSystem(compartments='seir', random_state=0).prepare()
