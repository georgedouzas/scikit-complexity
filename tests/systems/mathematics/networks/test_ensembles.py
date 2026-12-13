"""Test the `_ensembles` module of `skcomplex.systems.mathematics.networks`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.mathematics.networks import (
    AttackInteraction,
    ConfigurationModelSystem,
    FailingElement,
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
        NetworkAttackSystem(n_nodes=500, strategy='targeted', random_state=0)
        .prepare()
        .simulate(horizon=np.arange(25.0))
    )
    frame = next(frame for frame in range(25) if len(trajectory.get_network(frame).nodes) <= 425)
    attacked = trajectory.get_network(frame).get_graph()
    removed = 500 - attacked.number_of_nodes()
    rate = removed / 500 / frame
    failures = NetworkAttackSystem(n_nodes=500, strategy='random', removal_params={'rate': rate}, random_state=0)
    failed, _ = _final_graph(failures, frame)
    assert _giant(attacked) < 0.5
    assert _giant(failed) > 0.9
    assert len(trajectory.get_network(0).nodes) == 500


def test_network_attack_rejects_an_unknown_strategy():
    """Test that an unknown strategy raises an error that lists the strategies."""
    with pytest.raises(ValidationError, match='targeted'):
        NetworkAttackSystem(strategy='flood', random_state=0).prepare()


def _sizes(system, until=30):
    """Return the number of nodes present at every third frame of a run of an attack."""
    trajectory = system.prepare().simulate(horizon=until)
    return [len(trajectory.get_network(frame).nodes) for frame in range(0, until + 1, 3)]


def _once(graph, keep, strategy='random', random_state=0, until=3):
    """Return the trajectory of a removal once on a graph with the kept probability `keep`."""
    params = {'keep': keep}
    system = NetworkAttackSystem(graph=graph, strategy=strategy, removal='once', removal_params=params, random_state=0)
    return system.set_params(random_state=random_state).prepare().simulate(horizon=until)


def test_network_attack_runs_on_a_given_erdos_renyi_graph():
    """Test that the network of frame 0 is the given graph, and that the run leaves the given graph whole."""
    graph = nx.gnp_random_graph(2000, 0.002, seed=1)
    trajectory = NetworkAttackSystem(graph=graph, strategy='random', random_state=0).prepare().simulate(horizon=2)
    first = trajectory.get_network(0).get_graph()
    assert sorted(first.nodes) == sorted(graph.nodes)
    assert {tuple(sorted(edge)) for edge in first.edges} == {tuple(sorted(edge)) for edge in graph.edges}
    assert graph.number_of_nodes() == 2000
    assert len(trajectory.get_network(2).nodes) < 2000


def test_network_attack_reads_an_adjacency_matrix():
    """Test that a symmetric adjacency matrix gives the network of frame 0."""
    system = NetworkAttackSystem(graph=nx.to_numpy_array(nx.path_graph(5)), strategy='random', random_state=0)
    first = system.prepare().simulate(horizon=1).get_network(0).get_graph()
    assert nx.is_isomorphic(first, nx.path_graph(5))
    assert sorted(tuple(sorted(edge)) for edge in first.edges) == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_network_attack_builds_the_barabasi_albert_graph_without_a_graph():
    """Test that the default network is the Barabási-Albert graph of `n_nodes` and `edges`."""
    first = NetworkAttackSystem(n_nodes=60, edges=3, random_state=4).prepare().simulate(horizon=1).get_network(0)
    expected = nx.barabasi_albert_graph(60, 3, seed=4)
    assert {tuple(sorted(edge)) for edge in first.get_graph().edges} == {tuple(sorted(e)) for e in expected.edges}


@pytest.mark.parametrize(
    'graph',
    [nx.gnp_random_graph(10, 0.3, seed=0, directed=True), np.ones((3, 4)), np.triu(np.ones((4, 4)), 1)],
    ids=['directed', 'not-square', 'not-symmetric'],
)
def test_network_attack_rejects_a_directed_graph(graph):
    """Test that a directed graph or a matrix that is not square and symmetric raises an error naming the graph."""
    with pytest.raises(ValidationError, match='graph'):
        NetworkAttackSystem(graph=graph, random_state=0).prepare()


def test_network_attack_keeps_its_default_gradual_removal():
    """Test that the default removal and a rate in `removal_params` give the node counts of the former `rate`."""
    assert _sizes(NetworkAttackSystem(n_nodes=200, random_state=3)) == [200, 196, 191, 182, 175, 127, 0, 0, 0, 0, 0]
    random = NetworkAttackSystem(n_nodes=200, strategy='random', random_state=3)
    assert _sizes(random) == [200, 194, 191, 187, 184, 177, 173, 167, 163, 158, 154]
    faster = NetworkAttackSystem(n_nodes=200, strategy='random', removal_params={'rate': 0.02}, random_state=3)
    assert _sizes(faster) == [200, 190, 182, 174, 163, 148, 141, 135, 126, 115, 109]


@pytest.mark.parametrize(
    ('settings', 'names'),
    [
        ({'removal': 'slow'}, ('removal', "'gradual'", "'once'")),
        ({'removal': 'once', 'removal_params': {'keep': 0.5, 'rate': 0.1}}, ('removal_params', "'rate'")),
        ({'removal': 'once'}, ('removal_params', "'keep'")),
        ({'strategy': 'targeted', 'removal_params': {'rate': 0.1}}, ('removal_params', 'strategy')),
        ({'removal_params': {'keep': 0.5}}, ('removal_params', "'keep'")),
        ({'removal_params': [('rate', 0.1)]}, ('removal_params',)),
    ],
    ids=['unknown-removal', 'another-removal', 'missing-keep', 'rate-of-targeted', 'keep-of-gradual', 'list'],
)
def test_network_attack_checks_its_removal_settings(settings, names):
    """Test that an invalid removal or setting raises an error naming the system and the setting."""
    with pytest.raises(ValidationError) as error:
        NetworkAttackSystem(random_state=0, **settings).prepare()
    assert "'system'" in str(error.value)
    for name in names:
        assert name in str(error.value)


def test_attack_interaction_removes_the_nodes_of_zero_kept_probability_once():
    """Test that the nodes kept with probability 0 are removed in the first step, and no node later."""
    keep = np.ones(10)
    keep[[2, 5, 7]] = 0.0
    nodes = FailingElement('nodes', space=NetworkSpace(nx.cycle_graph(10)))
    removal = AttackInteraction('removal', strategy='random', removal='once', keep=keep)
    system = System('attack', elements=[nodes], interactions=[removal], random_state=0)
    trajectory = system.prepare().simulate(horizon=4)
    assert sorted(trajectory.get_network(1).get_graph().nodes) == [0, 1, 3, 4, 6, 8, 9]
    assert all(len(trajectory.get_network(frame).nodes) == 7 for frame in range(1, 5))


def test_network_attack_removes_nodes_at_random_once():
    """Test that random site removal keeps about the share `keep` of the nodes and the induced subgraph afterwards."""
    graph = nx.gnp_random_graph(2000, 0.002, seed=1)
    trajectory = _once(graph, 0.4)
    kept = trajectory.get_network(1).get_graph()
    assert abs(kept.number_of_nodes() - 800) <= 70
    induced = {tuple(sorted(edge)) for edge in graph.subgraph(kept.nodes).edges}
    for frame in (1, 2, 3):
        network = trajectory.get_network(frame).get_graph()
        assert sorted(network.nodes) == sorted(kept.nodes)
        assert {tuple(sorted(edge)) for edge in network.edges} == induced


def test_network_attack_immunises_by_degree():
    """Test that a kept probability of the degree removes exactly the nodes of initial degree 6 or more."""
    graph = nx.gnp_random_graph(500, 0.01, seed=2)
    kept = _once(graph, lambda k: 0.0 if k >= 6 else 1.0).get_network(1).get_graph()
    assert sorted(kept.nodes) == sorted(node for node, degree in graph.degree() if degree < 6)


def test_network_attack_removes_the_same_nodes_for_the_same_seed():
    """Test that two runs of the random removal once with one seed keep the same nodes."""
    graph = nx.gnp_random_graph(300, 0.02, seed=3)
    first, second = (sorted(_once(graph, 0.5, random_state=2).get_network(1).get_graph().nodes) for _ in range(2))
    assert first == second
    assert 0 < len(first) < 300


def test_network_attack_removes_the_share_of_largest_degree_once():
    """Test that a targeted removal once removes the tenth of the nodes of the largest degree in the first step."""
    graph = nx.barabasi_albert_graph(1000, 2, seed=0)
    trajectory = _once(graph, 0.9, strategy='targeted')
    kept = set(trajectory.get_network(1).get_graph().nodes)
    removed = set(graph.nodes) - kept
    assert len(removed) == 100
    assert all(len(trajectory.get_network(frame).nodes) == 900 for frame in (2, 3))
    degrees = dict(graph.degree())
    assert max(degrees[node] for node in kept) <= min(degrees[node] for node in removed)


@pytest.mark.parametrize('keep', [{1: 0.5}, lambda k: 0.5], ids=['dict', 'function'])
def test_network_attack_rejects_a_degree_dependent_keep_of_a_targeted_removal(keep):
    """Test that a targeted removal once with a kept probability of the degree raises an error naming both."""
    system = NetworkAttackSystem(strategy='targeted', removal='once', removal_params={'keep': keep}, random_state=0)
    with pytest.raises(ValidationError, match=r'keep.*strategy'):
        system.prepare()


@pytest.mark.parametrize(
    ('keep', 'degree'),
    [({0: 1.0, 1: 1.0}, '2'), ({0: 1.0, 1: 1.5, 2: 1.0}, '1'), (lambda k: 2.0 if k == 2 else 1.0, '2')],
    ids=['missing-degree', 'outside', 'function-outside'],
)
def test_network_attack_checks_the_kept_probabilities_by_degree(keep, degree):
    """Test that a kept probability by degree that lacks a degree or leaves `[0, 1]` names `keep` and the degree."""
    params = {'keep': keep}
    system = NetworkAttackSystem(graph=nx.path_graph(5), strategy='random', removal='once', removal_params=params)
    with pytest.raises(ValidationError, match=rf'keep.*{degree}'):
        system.prepare()


def test_network_attack_shows_the_site_percolation_threshold():
    """Test that the giant component of the kept graph is large above `<k>/<k(k-1)>` and small below it."""
    graph = nx.gnp_random_graph(2000, 0.002, seed=1)
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
    assert degrees.mean() / (degrees * (degrees - 1)).mean() == pytest.approx(0.25, abs=0.03)
    assert _giant(_once(graph, 0.6, until=1).get_network(1).get_graph()) > 0.7
    assert _giant(_once(graph, 0.15, until=1).get_network(1).get_graph()) < 0.1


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
    trajectory = system.prepare().simulate(horizon=5)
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
    network = system.simulate(horizon=20).get_network(-1)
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
    empty = built.set_params(linking__rate=0.0).prepare().simulate(horizon=10)
    assert len(empty.get_network(-1).edges) == 0
