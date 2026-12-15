"""Test the `_growth` module of `skcomplex.systems.mathematics.networks`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.analysis import fit_law, network_measures, renormalization
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.errors import ValidationError
from skcomplex.systems.mathematics.networks import (
    BarabasiAlbertSystem,
    GraphletArrivalSystem,
    HolmeKimSystem,
    PopularitySimilarityNetworkSystem,
    VertexCopyingSystem,
)

from ....conftest import _horizon
from .conftest import _final_graph


@pytest.mark.extra('analysis')
@pytest.mark.slow
def test_barabasi_albert_grows_a_scale_free_network():
    """Test that Barabási-Albert growth adds one node with two edges per step and a degree tail exponent near 3."""
    graph, trajectory = _final_graph(BarabasiAlbertSystem(random_state=0), 3000)
    assert graph.number_of_nodes() == 3003
    assert graph.number_of_edges() == 3 + 2 * 3000
    degrees = np.array([degree for _, degree in graph.degree])
    fit = fit_law(degrees, kind_params={'minimum': 8, 'discrete': True, 'n_resamples': 0})
    assert abs(fit.exponent - 3) < 0.4
    assert np.nanmax(trajectory.get_values('nodes.degree')[-1]) == pytest.approx(degrees.max(), abs=2)


def test_holme_kim_keeps_clustering_that_barabasi_albert_loses():
    """Test that triad formation keeps the clustering high where preferential attachment alone lets it vanish."""
    clustered, _ = _final_graph(HolmeKimSystem(triad=0.9), 1000)
    attached, _ = _final_graph(BarabasiAlbertSystem(edges=3, seed_nodes=3, random_state=0), 1000)
    assert clustered.number_of_edges() == pytest.approx(attached.number_of_edges(), rel=0.02)
    assert nx.average_clustering(clustered) > 0.3
    assert nx.average_clustering(attached) < 0.1


@pytest.mark.parametrize('until', [1, 7, 50])
def test_holme_kim_nodes_join_with_all_their_edges(until):
    """Test that every node that joined holds its edges in the last frame, the newest included."""
    system = HolmeKimSystem(random_state=4)
    graph = system.prepare().simulate(horizon=until).get_network(-1).get_graph()
    joined = [degree for node, degree in graph.degree if node >= system.seed_nodes]
    assert len(joined) == until
    assert min(joined) >= system.edges


def _holme_kim_graph(n_nodes: int, edges: int, triad: float, seed: int) -> nx.Graph:
    """Return a graph grown by the triad formation of Holme and Kim 2002.

    Every new node joins one node by preferential attachment, then each further edge joins a random neighbour of that
    first contact with probability `triad` and a node drawn by preferential attachment otherwise.
    """
    rng = np.random.default_rng(seed)
    graph = nx.complete_graph(edges + 1)
    for node in range(edges + 1, n_nodes):
        nodes = np.array(graph.nodes)
        degrees = np.array([graph.degree(other) for other in nodes], dtype=float)
        first = int(rng.choice(nodes, p=degrees / degrees.sum()))
        graph.add_edge(node, first)
        while graph.degree(node) < edges:
            free = [other for other in graph.neighbors(first) if other != node and not graph.has_edge(node, other)]
            if free and rng.random() < triad:
                graph.add_edge(node, int(rng.choice(free)))
                continue
            others = [other for other in nodes if not graph.has_edge(node, other)]
            weights = np.array([graph.degree(other) for other in others], dtype=float)
            graph.add_edge(node, int(rng.choice(others, p=weights / weights.sum())))
    return graph


@pytest.mark.slow
@pytest.mark.parametrize('triad', [0.0, 1.0])
def test_holme_kim_transitivity_follows_the_triad_probability(triad):
    """Test the transitivity at 1000 nodes against NetworkX without triads and against the paper's rule with them."""
    seeds = range(3)
    grown = np.mean([nx.transitivity(_final_graph(HolmeKimSystem(triad=triad), 996, seed)[0]) for seed in seeds])
    if triad == 0:
        references = [nx.powerlaw_cluster_graph(1000, 3, 0.0, seed=seed) for seed in range(10)]
    else:
        references = [_holme_kim_graph(1000, 3, triad, seed) for seed in seeds]
    assert grown == pytest.approx(np.mean([nx.transitivity(graph) for graph in references]), abs=0.02)


def test_vertex_copying_makes_hubs_that_random_attachment_lacks():
    """Test that copying edges gives a much larger largest degree than joining random nodes."""
    copied, _ = _final_graph(VertexCopyingSystem(randomness=0.1), 1000)
    uniform, _ = _final_graph(VertexCopyingSystem(randomness=1.0), 1000)
    largest = max(degree for _, degree in copied.degree)
    assert largest > 2 * max(degree for _, degree in uniform.degree)


@pytest.mark.parametrize('system_class', [BarabasiAlbertSystem, HolmeKimSystem, VertexCopyingSystem])
def test_growth_systems_start_with_their_seed_network(system_class):
    """Test that the growth systems start with their seed network."""
    system = system_class().prepare().system_
    assert system.elements[0].space is system.space
    assert system.elements[1].on == 'edges'


def _similarity_trajectory(n_nodes: int, seed: int, **settings: float) -> TrajectoryResult:
    """Return the trajectory of a popularity-similarity network of a size, with the frames of its start and its end."""
    system = PopularitySimilarityNetworkSystem(random_state=seed, **settings)
    steps = n_nodes - 3
    return system.prepare().simulate(horizon=np.arange(0.0, steps + float(steps) / 2, float(steps)))


@pytest.mark.extra('analysis')
@pytest.mark.slow
def test_popularity_similarity_network_degrees_are_heavy_tailed_and_clustered():
    """Test that 2000 nodes of exponent 2.5 fit a mean over seeds within 0.07 of 2.69, and are clustered."""
    graphs = [_similarity_trajectory(2000, seed, exponent=2.5).get_network(-1).get_graph() for seed in range(4)]
    fitted = [float(network_measures(graph, kind='degrees').exponent[0]) for graph in graphs]
    assert np.mean(fitted) == pytest.approx(2.69, abs=0.07)
    assert min(nx.average_clustering(graph) for graph in graphs) > 0.3


@pytest.mark.extra('analysis')
@pytest.mark.slow
def test_popularity_similarity_network_renormalizes_geometrically_with_its_exponent():
    """Test that the mean degree exponent over seeds stays within 0.2 of the original at three geometric scales."""
    exponents = np.mean(
        [
            renormalization(
                _similarity_trajectory(2000, seed, exponent=2.5),
                kind='geometric',
                kind_params={'beta': 5.0},
                n_steps=3,
            ).exponents
            for seed in range(4)
        ],
        axis=0,
    )
    assert np.abs(exponents[1:] - exponents[0]).max() <= 0.2


def test_popularity_similarity_network_new_nodes_join_at_close_angles():
    """Test that a low temperature joins a new node mostly to the angles near it, which a uniform draw would not."""
    trajectory = _similarity_trajectory(400, 0, temperature=0.1)
    network = trajectory.get_network(-1)
    angles = np.asarray(trajectory.get_values('nodes.angle')[-1])
    gaps = np.abs(angles[network.sources] - angles[network.targets])
    gaps = np.minimum(gaps, 2 * np.pi - gaps)
    assert np.median(gaps) < np.pi / 4


def test_popularity_similarity_network_clustering_falls_with_the_temperature():
    """Test that a higher temperature lowers the clustering."""
    low = nx.average_clustering(_similarity_trajectory(500, 0, temperature=0.1).get_network(-1).get_graph())
    high = nx.average_clustering(_similarity_trajectory(500, 0, temperature=0.9).get_network(-1).get_graph())
    assert low > high + 0.1


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'exponent': 2.0}, 'degree exponent'),
        ({'temperature': 0.0}, 'temperature'),
        ({'temperature': 1.0}, 'temperature'),
    ],
)
def test_popularity_similarity_network_rejects_invalid_settings(settings: dict[str, float], message: str):
    """Test that an exponent not above 2 and a temperature outside the unit interval raise an error."""
    with pytest.raises(ValidationError, match=message):
        PopularitySimilarityNetworkSystem(**settings).prepare()


def test_bianconi_barabasi_fitness_lets_fit_nodes_win_edges():
    """Test that with fitness the degree of the older nodes rises with their fitness, and every step adds two edges."""
    graph, trajectory = _final_graph(BarabasiAlbertSystem(fitness=True, random_state=0), 1000)
    assert graph.number_of_edges() == 3 + 2 * 1000
    fitness, age, degree = (trajectory.get_values(f'nodes.{state}')[-1] for state in ('fitness', 'age', 'degree'))
    old = age > 500
    assert np.corrcoef(np.argsort(np.argsort(fitness[old])), np.argsort(np.argsort(degree[old])))[0, 1] > 0.4
    assert np.nanmin(fitness) >= 0
    assert np.nanmax(fitness) <= 1


@pytest.mark.slow
def test_barabasi_albert_offset_shifts_the_degree_exponent():
    """Test that attachment by `k + C` gives the exponent `3 + C / m = 4` of the law of `k + C` within 0.3."""
    graph, _ = _final_graph(BarabasiAlbertSystem(edges=2, offset=2.0, random_state=0), 20000)
    shifted = np.array([degree for _, degree in graph.degree], dtype=float) + 2.0
    tail = shifted[shifted >= 17]
    exponent = 1 + tail.size / np.log(tail / 16.5).sum()
    assert graph.number_of_edges() == 3 + 2 * 20000
    assert exponent == pytest.approx(4, abs=0.3)


def test_barabasi_albert_offset_with_fitness_grows_two_edges_per_step():
    """Test that an offset with fitness keeps the growth of one node with two edges per step."""
    graph, _ = _final_graph(BarabasiAlbertSystem(fitness=True, offset=1.0, random_state=0), 200)
    assert graph.number_of_edges() == 3 + 2 * 200


def test_barabasi_albert_rejects_an_offset_below_the_smallest_degree():
    """Test that an offset that leaves `k + C` not positive for the smallest degree names the offset and the degree."""
    with pytest.raises(ValidationError, match=r'offset -2\.0.*smallest degree 2'):
        BarabasiAlbertSystem(edges=2, offset=-2.0, random_state=0).prepare()


@pytest.mark.slow
def test_uniform_attachment_gives_an_exponential_degree_tail():
    """Test that uniform attachment gives the geometric law `(m / (m + 1))^(k - m) / (m + 1)` of Model A."""
    graph, _ = _final_graph(BarabasiAlbertSystem(edges=2, attachment='uniform', random_state=0), 10000)
    degrees = np.array([degree for _, degree in graph.degree])
    k = np.arange(3, 11)
    shares = np.bincount(degrees, minlength=11)[3:11] / degrees.size
    assert degrees.max() < 40
    np.testing.assert_allclose(shares, (2 / 3) ** (k - 2) / 3, rtol=0.2)


def test_barabasi_albert_rejects_an_unknown_attachment():
    """Test that an unknown attachment raises an error that lists the attachments."""
    with pytest.raises(ValidationError, match='preferential, uniform'):
        BarabasiAlbertSystem(attachment='random', random_state=0).prepare()


@pytest.mark.parametrize('alpha', [0.0, 0.3, 1.0])
def test_graphlet_arrival_grows_a_tree_with_the_degree_shares_of_filkov(alpha):
    """Test that graphlets grow a tree with the degree shares `2 (2 - alpha) / 5` and `alpha (7 - alpha) / 15`."""
    graph, _ = _final_graph(GraphletArrivalSystem(alpha=alpha), 1000)
    assert nx.is_tree(graph)
    assert graph.number_of_nodes() == 2002
    degrees = np.array([degree for _, degree in graph.degree])
    assert np.mean(degrees == 1) == pytest.approx(2 * (2 - alpha) / 5, abs=0.03)
    assert np.mean(degrees == 2) == pytest.approx(alpha * (7 - alpha) / 15, abs=0.03)


def test_graphlet_arrival_reads_alpha_of_its_interaction_after_set_params():
    """Test that the weight of the graphlet reads `alpha` of its interaction, which `set_params` moves."""
    built = GraphletArrivalSystem(alpha=0.0).prepare().system_
    assert built.get_params()['graphlet__alpha'] == 0.0
    trajectory = built.set_params(graphlet__alpha=1.0, random_state=0).prepare().simulate(horizon=_horizon(500, 500))
    degrees = np.array([degree for _, degree in trajectory.get_network(-1).get_graph().degree])
    assert np.mean(degrees == 2) == pytest.approx(6 / 15, abs=0.05)
