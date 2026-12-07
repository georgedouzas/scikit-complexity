"""Test the `_ensembles` module of `skcomplex.systems.mathematics.networks`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.mathematics.networks import (
    ConfigurationModelSystem,
    InterdependentNetworkCascadeSystem,
    KroneckerGraphSystem,
    NetworkAttackSystem,
    RandomGraphEnsemblesSystem,
)

from ..conftest import _run
from .conftest import _final_graph


def _giant(graph):
    """Return the share of the nodes of a graph in its largest component."""
    if not graph.number_of_nodes():
        return 0.0
    return max(len(component) for component in nx.connected_components(graph)) / graph.number_of_nodes()


def test_targeted_attacks_break_the_giant_component_faster_than_failures():
    """Test that removing hubs destroys the giant component while as many random failures leave it mostly whole."""
    trajectory = (
        NetworkAttackSystem(n_nodes=500, strategy='targeted', random_state=0).prepare().simulate(until=24, dt=1)
    )
    frame = next(frame for frame in range(25) if len(trajectory.get_network(frame).nodes) <= 425)
    attacked = trajectory.get_network(frame).get_graph()
    removed = 500 - attacked.number_of_nodes()
    failures = NetworkAttackSystem(n_nodes=500, strategy='random', rate=removed / 500 / frame, random_state=0)
    failed, _ = _final_graph(failures, frame)
    assert _giant(attacked) < 0.5
    assert _giant(failed) > 0.9
    assert len(trajectory.get_network(0).nodes) == 500


def test_network_attack_rejects_an_unknown_strategy():
    """Test that an unknown strategy raises an error that lists the strategies."""
    with pytest.raises(ValidationError, match='targeted'):
        NetworkAttackSystem(strategy='flood', random_state=0).prepare()


def test_erdos_renyi_construction_gives_a_giant_component_past_mean_degree_one():
    """Test that the edge by edge Erdős-Rényi construction reaches its mean degree and a giant component after 1."""
    system = RandomGraphEnsemblesSystem(n_nodes=400, ensemble='erdos_renyi', mean_degree=4, steps=40)
    trajectory = _run(system, 40, dt=1.0, random_state=1)
    means = np.array([2 * len(trajectory.get_network(frame).sources) / 400 for frame in range(41)])
    giants = np.array([_giant(trajectory.get_network(frame).get_graph()) for frame in range(41)])
    assert means[-1] == pytest.approx(4, rel=0.1)
    assert giants[np.argmin(np.abs(means - 0.5))] < 0.1
    assert giants[-1] > 0.9


def test_watts_strogatz_construction_shortens_paths_and_keeps_clustering():
    """Test that rewiring a fifth of a ring shortens its paths far more than it lowers its clustering."""
    ring = nx.watts_strogatz_graph(300, 6, 0.0)
    rewired, _ = _final_graph(
        RandomGraphEnsemblesSystem(n_nodes=300, ensemble='watts_strogatz', mean_degree=6, steps=50),
        50,
    )
    assert rewired.number_of_edges() == ring.number_of_edges()
    paths = nx.average_shortest_path_length(rewired) / nx.average_shortest_path_length(ring)
    clustering = nx.average_clustering(rewired) / nx.average_clustering(ring)
    assert paths < 0.3
    assert clustering > 0.4


@pytest.mark.parametrize('steps', [1, 10])
def test_watts_strogatz_construction_keeps_the_degrees_near_the_lattice_degree(steps):
    """Test that rewiring every edge of a ring once, by its lattice end, gives the degrees of NetworkX."""
    system = RandomGraphEnsemblesSystem(
        n_nodes=2000,
        ensemble='watts_strogatz',
        mean_degree=10,
        rewiring=1.0,
        steps=steps,
    )
    graph, _ = _final_graph(system, steps, seed=1)
    degrees = np.array([degree for _, degree in graph.degree])
    references = [nx.watts_strogatz_graph(2000, 10, 1.0, seed=seed) for seed in range(5)]
    reference = np.mean([np.var([degree for _, degree in ring.degree]) for ring in references])
    assert degrees.min() >= 5
    assert degrees.var() == pytest.approx(reference, rel=0.2)


def test_watts_strogatz_construction_rewires_the_requested_share_of_edges():
    """Test that a partial rewiring over several steps moves about the requested share of the ring edges."""
    system = RandomGraphEnsemblesSystem(n_nodes=500, ensemble='watts_strogatz', mean_degree=10, rewiring=0.3, steps=10)
    graph, _ = _final_graph(system, 10, seed=2)
    ring = nx.watts_strogatz_graph(500, 10, 0.0)
    kept = sum(ring.has_edge(*edge) for edge in graph.edges)
    assert 1 - kept / graph.number_of_edges() == pytest.approx(0.3, abs=0.03)


def test_newman_watts_construction_keeps_the_ring_and_adds_the_requested_shortcuts():
    """Test that Newman-Watts keeps every ring edge and adds about `rewiring` shortcuts per ring edge, as NetworkX."""
    system = RandomGraphEnsemblesSystem(n_nodes=1000, ensemble='newman_watts', mean_degree=4, rewiring=0.2, steps=10)
    graph, _ = _final_graph(system, 10, seed=0)
    ring = nx.watts_strogatz_graph(1000, 4, 0.0)
    references = [nx.newman_watts_strogatz_graph(1000, 4, 0.2, seed=seed) for seed in range(5)]
    reference = np.mean([reference.number_of_edges() - 2000 for reference in references])
    assert all(graph.has_edge(*edge) for edge in ring.edges)
    assert graph.number_of_edges() - 2000 == pytest.approx(0.2 * 2000, rel=0.1)
    assert graph.number_of_edges() - 2000 == pytest.approx(reference, rel=0.1)


def test_newman_watts_construction_adds_at_most_one_shortcut_per_ring_edge():
    """Test that a ring edge sure to fire at every step adds one shortcut only, since it is marked once it fired."""
    system = RandomGraphEnsemblesSystem(
        n_nodes=200,
        ensemble='newman_watts',
        mean_degree=4,
        rewiring=1.0,
        steps=1,
        random_state=3,
    )
    trajectory = system.prepare().simulate(until=5)
    graph = trajectory.get_network(-1).get_graph()
    added = np.asarray(trajectory.get_values('links.added')[-1])
    assert 390 <= graph.number_of_edges() - 400 <= 400
    assert np.all(added[~np.isnan(added)] == 1)


def test_erdos_renyi_construction_reaches_its_mean_degree_or_refuses():
    """Test that the Erdős-Rényi construction reaches its mean degree, and refuses steps too few to reach it."""
    graph, _ = _final_graph(RandomGraphEnsemblesSystem(n_nodes=1000, mean_degree=10.0, steps=100), 100, seed=1)
    assert 2 * graph.number_of_edges() / graph.number_of_nodes() == pytest.approx(10, rel=0.05)
    with pytest.raises(ValidationError, match='at least 5 steps'):
        RandomGraphEnsemblesSystem(n_nodes=1000, mean_degree=10.0, steps=1).prepare()


def test_directed_erdos_renyi_construction_reaches_its_mean_in_and_out_degrees():
    """Test that the directed Erdős-Rényi graph reaches the mean out-degree and in-degree `mean_degree`."""
    system = RandomGraphEnsemblesSystem(n_nodes=500, directed=True, mean_degree=4.0, steps=20, random_state=0).prepare()
    network = system.simulate(until=20).get_network(-1)
    links = set(zip(network.sources.tolist(), network.targets.tolist(), strict=True))
    assert system.system_.space.graph.is_directed()
    assert any((target, source) in links for source, target in links)
    assert np.bincount(network.sources, minlength=500).mean() == pytest.approx(4, rel=0.1)
    assert np.bincount(network.targets, minlength=500).mean() == pytest.approx(4, rel=0.1)


def test_directed_erdos_renyi_construction_refuses_too_few_steps():
    """Test that a node adding one out-edge per step needs at least `mean_degree` steps."""
    with pytest.raises(ValidationError, match='at least 4 steps'):
        RandomGraphEnsemblesSystem(n_nodes=100, directed=True, mean_degree=4.0, steps=3).prepare()


def test_random_graph_ensembles_refuse_a_directed_ring():
    """Test that only the Erdős-Rényi ensemble takes `directed`."""
    with pytest.raises(ValidationError, match=r"'watts_strogatz'.*`directed`"):
        RandomGraphEnsemblesSystem(ensemble='watts_strogatz', directed=True).prepare()


def test_random_graph_ensembles_reject_an_unknown_ensemble():
    """Test that an unknown ensemble raises an error that lists the ensembles."""
    with pytest.raises(ValidationError, match='watts_strogatz'):
        RandomGraphEnsemblesSystem(ensemble='lattice').prepare()


def test_kronecker_graph_multiplies_the_degrees():
    """Test that the degree of the node `(i, j)` of a Kronecker graph is the product of the degrees of `i` and `j`."""
    first, second = nx.barabasi_albert_graph(12, 2, seed=1), nx.cycle_graph(5)
    graph = KroneckerGraphSystem(first=first, second=second, random_state=0).prepare().system_.space.graph
    assert graph.number_of_nodes() == 60
    for node, pair in graph.nodes(data='pair'):
        assert graph.degree(node) == first.degree(pair[0]) * second.degree(pair[1])
    degrees = [degree for _, degree in graph.degree]
    assert np.mean(degrees) == pytest.approx(np.mean([d for _, d in first.degree]) * 2)


def test_configuration_model_keeps_the_degree_sequence_in_a_simple_graph():
    """Test that rewiring removes every self-loop and multilink while every node keeps its degree."""
    degrees = [6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 1, 1]
    graph = ConfigurationModelSystem(degrees=degrees, random_state=3).prepare().system_.space.graph
    assert sorted(dict(graph.degree).values(), reverse=True) == degrees
    assert nx.number_of_selfloops(graph) == 0


def test_directed_configuration_model_keeps_the_in_and_out_degrees_in_a_simple_graph():
    """Test that the directed pairing and rewiring keep every in-degree and out-degree with no loop."""
    graph = (
        ConfigurationModelSystem(degrees=([1, 2, 1, 0], [2, 0, 1, 1]), directed=True, random_state=0)
        .prepare()
        .system_.space.graph
    )
    assert graph.is_directed()
    assert [degree for _, degree in graph.in_degree] == [1, 2, 1, 0]
    assert [degree for _, degree in graph.out_degree] == [2, 0, 1, 1]
    assert nx.number_of_selfloops(graph) == 0


def test_directed_configuration_model_draws_sequences_of_equal_sums():
    """Test that drawn in-degrees and out-degrees agree in their sums and keep a simple graph."""
    graph = ConfigurationModelSystem(n_nodes=500, directed=True, random_state=2).prepare().system_.space.graph
    assert graph.number_of_nodes() == 500
    assert min(degree for _, degree in graph.out_degree) >= 2
    assert min(degree for _, degree in graph.in_degree) >= 2
    assert nx.number_of_selfloops(graph) == 0


def test_directed_configuration_model_refuses_unequal_sums():
    """Test that in-degrees and out-degrees of different sums raise an error that names both sums."""
    with pytest.raises(ValidationError, match='in-degrees sum to 4 and the out-degrees to 5'):
        ConfigurationModelSystem(degrees=([1, 2, 1, 0], [2, 1, 1, 1]), directed=True, random_state=0).prepare()


def test_configuration_model_shows_the_friendship_paradox():
    """Test that the end of a random link has the mean degree `<k²> / <k>`, above the mean degree `<k>`."""
    graph = ConfigurationModelSystem(n_nodes=3000, random_state=0).prepare().system_.space.graph
    degrees = np.array([degree for _, degree in graph.degree])
    ends = np.array([graph.degree(end) for edge in graph.edges for end in edge])
    assert ends.mean() == pytest.approx(np.mean(degrees**2) / degrees.mean(), rel=1e-9)
    assert ends.mean() > 1.3 * degrees.mean()


def test_interdependent_networks_keep_a_mutual_giant_component_above_the_threshold_only():
    """Test that the cascade stops at `S = p (1 - exp(-k S))²` above `p_c = 2.4554 / k` and collapses below it."""
    survived = _run(InterdependentNetworkCascadeSystem(n_nodes=2000, p=0.85, random_state=0), 40).get_values(
        'nodes.active',
    )
    share = 0.85
    for _ in range(500):
        share = 0.85 * (1 - np.exp(-4 * share)) ** 2
    assert survived[-1].mean() == pytest.approx(share, abs=0.04)
    collapsed = _run(InterdependentNetworkCascadeSystem(n_nodes=2000, p=0.55, random_state=0), 40).get_values(
        'nodes.active',
    )
    assert collapsed[-1].sum() == 0
    assert collapsed[1].mean() > 0.4


def test_erdos_renyi_holds_its_linking_rate_on_the_interaction():
    """Test that the probability of a new edge per step is a parameter of the linking, set by nested name."""
    built = RandomGraphEnsemblesSystem(n_nodes=20, mean_degree=4.0, steps=10, random_state=0).prepare().system_
    assert built.get_params()['linking__rate'] == pytest.approx(0.2)
    assert 'nodes__rate' not in built.get_params()
    empty = built.set_params(linking__rate=0.0).prepare().simulate(until=10)
    assert len(empty.get_network(-1).edges) == 0
