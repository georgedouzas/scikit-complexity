"""
# Random uniform hypergraphs

A random uniform hypergraph joins `size` distinct nodes, chosen uniformly at random, in each of its hyperedges. Its
projection links two nodes when they share a hyperedge, so every hyperedge of three nodes becomes a triangle. The
projection is clustered where an Erdős-Rényi graph of the same mean degree is not, and its giant component follows a
branching process over hyperedges.
"""

# %%
# The example draws 333 hyperedges of three of 1000 nodes, a mean hyperedge degree near 1. The observer draws the
# projection in a graph view, with the nodes colored by their degree in it.

import itertools
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import xgi
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.mathematics.hypergraphs import HypergraphRandomWalkSystem
from shared.mathematics.networks import NetworkNodeElement
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

MIN_SIZE = 2


class HypergraphNodeElement(NetworkNodeElement):
    """Nodes of a hypergraph, each with its degree and clustering in the projection and its hyperedge degree.

    The projection links two nodes when they share a hyperedge, and the hyperedge degree of a node is the number of
    hyperedges it belongs to.

    Args:
        label:
            The label of the nodes.

        hyperdegree:
            The number of hyperedges of every node, one per node or shared.

        degree:
            The degree of every node in the projection, one per node or shared.

        clustering:
            The clustering coefficient of every node in the projection, one per node or shared.

        betweenness:
            The normalized betweenness centrality of every node, one per node or shared.

        community:
            The index of the community of every node, one per node or shared.

        n_members:
            The number of nodes, or `None` for one.

        space:
            The network with one node per site, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        hyperdegree: Annotated[object, NN] = 0.0,
        degree: Annotated[object, NN] = 0.0,
        clustering: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        betweenness: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        community: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(
            label,
            degree=degree,
            clustering=clustering,
            betweenness=betweenness,
            community=community,
            n_members=n_members,
            space=space,
        )
        self.hyperdegree = hyperdegree


class RandomUniformHypergraphSystem(BaseSystem):
    """The random uniform hypergraph and its projection.

    Every hyperedge joins `size` distinct nodes chosen uniformly at random.

    The `n_hyperedges` hyperedges are drawn independently, so the same set of nodes can repeat as two hyperedges, and
    the hypergraph holds every node from 0 to `n_nodes - 1`, isolated ones included. It is the higher-order analogue of
    the Erdős-Rényi graph. Its projection links two nodes when they share a hyperedge, and a node lies in a Poisson
    number of hyperedges of mean `c = size n_hyperedges / n_nodes` for many nodes. For 3-uniform hyperedges a node in
    `h` hyperedges has the local clustering `1 / (2h - 1)` and the projection the transitivity `1 / (1 + 2c)`, far above
    an Erdős-Rényi graph of the same mean degree, and a branching process over hyperedges gives the giant component
    `1 - u` with `u = exp(-c (1 - u^2))`. The system is static: the network space of its `system_` holds the
    projection as `system_.space.graph` and the `xgi.Hypergraph` as `system_.space.hyperedges`, which the systems that
    take a hypergraph, such as `HypergraphRandomWalkSystem`, accept. The system has the group `nodes` and their states
    `degree` and `clustering` in the projection and `hyperdegree`.

    Args:
        n_nodes:
            The number of nodes.

        n_hyperedges:
            The number of hyperedges.

        size:
            The number of nodes of every hyperedge, from 2 to `n_nodes`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the hyperedges, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Ghoshal et al. 2009
        - Newman 2009
    """

    _topics = ('network', 'hypergraph', 'random graph', 'clustering', 'percolation')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        n_hyperedges: int = 333,
        size: int = 3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_nodes = n_nodes
        self.n_hyperedges = n_hyperedges
        self.size = size

    def _check(self) -> None:
        """Raise an error for a size outside 2 to `n_nodes` or a negative number of hyperedges.

        Raises:
            ValidationError:
                The size is below 2 or above the number of nodes, or the number of hyperedges is negative, named in
                the message.
        """
        super()._check()
        if not MIN_SIZE <= self.size <= self.n_nodes:
            error_msg = (
                f'The size of the system RandomUniformHypergraphSystem {self.label!r} must be from {MIN_SIZE} to '
                f'n_nodes {self.n_nodes}, not {self.size!r}.'
            )
            raise ValidationError(error_msg)
        if self.n_hyperedges < 0:
            error_msg = (
                f'The n_hyperedges of the system RandomUniformHypergraphSystem {self.label!r} must not be negative, '
                f'not {self.n_hyperedges!r}.'
            )
            raise ValidationError(error_msg)

    def _draw_hyperedges(self) -> np.ndarray:
        """Return the hyperedges, one row of `size` distinct nodes each.

        Rows that repeat a node are drawn again until none does, which is uniform over the sets of distinct nodes.
        """
        rng = check_random_state(self.random_state)
        hyperedges = rng.integers(self.n_nodes, size=(self.n_hyperedges, self.size))
        while True:
            ordered = np.sort(hyperedges, axis=1)
            repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
            if not repeated.any():
                return hyperedges
            hyperedges[repeated] = rng.integers(self.n_nodes, size=(int(repeated.sum()), self.size))

    def _build_system(self) -> System:
        """Return the static system of the projection of a random uniform hypergraph and its nodes."""
        hyperedges = self._draw_hyperedges()
        hypergraph = xgi.Hypergraph()
        hypergraph.add_nodes_from(range(self.n_nodes))
        hypergraph.add_edges_from(hyperedges.tolist())
        projection = nx.Graph()
        projection.add_nodes_from(range(self.n_nodes))
        projection.add_edges_from(xgi.to_graph(hypergraph).edges)
        clustering = nx.clustering(projection)
        space = NetworkSpace(projection, hyperedges=hypergraph)
        nodes = HypergraphNodeElement(
            'nodes',
            hyperdegree=np.bincount(hyperedges.ravel(), minlength=self.n_nodes).astype(float),
            degree=np.asarray([projection.degree(node) for node in projection], dtype=float),
            clustering=np.asarray([clustering[node] for node in projection], dtype=float),
            space=space,
        )
        return System(self.label, elements=[nodes], space=space)


SYSTEM = 'random_uniform_hypergraph'

visuals = {'nodes': ('sites', {'states': ['degree']})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals)
RandomUniformHypergraphSystem(random_state=0).prepare().simulate(horizon=np.arange(2), observers=[observer])

# %%
# Clustering of the projection
# ----------------------------
# A node in `h` hyperedges of three nodes has `2h` neighbours, which share the `h` links within its triangles out of
# `h (2h - 1)` pairs, so its local clustering should be `1 / (2h - 1)` while the hyperedges rarely overlap.

n_nodes = 20000
system = RandomUniformHypergraphSystem(n_nodes=n_nodes, n_hyperedges=6666, random_state=0).prepare().system_
hyperdegree, clustering = system.elements[0].hyperdegree, system.elements[0].clustering
degrees = np.arange(1, 6)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(degrees, [clustering[hyperdegree == h].mean() for h in degrees], 'o', label='projection')
ax.plot(degrees, 1 / (2 * degrees - 1), color='black', linestyle='--', label='1 / (2h - 1)')
ax.set_xlabel('hyperedge degree h')
ax.set_ylabel('mean local clustering')
ax.set_title(f'Transitivity {nx.transitivity(system.space.graph):.3f}, against 1 / (1 + 2c) = 0.333')
ax.legend()
plt.show()

# %%
# The giant component
# -------------------
# A node reached through a hyperedge reaches the two other nodes of it, each in a Poisson number of further hyperedges
# of mean `c`. The share of nodes outside the giant component should solve `u = exp(-c (1 - u^2))`, so the giant
# component appears at `c = 1/2`, where the projection has the mean degree 1 of an Erdős-Rényi graph at its threshold,
# and stays below that of the Erdős-Rényi graph of the same mean degree `2c`.

n_nodes = 5000
means = np.linspace(0.1, 1.5, 15)
giant, random_graph = [], []
for index, c in enumerate(means):
    hypergraph = RandomUniformHypergraphSystem(
        n_nodes=n_nodes,
        n_hyperedges=round(c * n_nodes / 3),
        random_state=index,
    ).prepare()
    projection = hypergraph.system_.space.graph
    giant.append(max(map(len, nx.connected_components(projection))) / n_nodes)
    erdos_renyi = nx.gnp_random_graph(n_nodes, 2 * c / (n_nodes - 1), seed=index)
    random_graph.append(max(map(len, nx.connected_components(erdos_renyi))) / n_nodes)
fine = np.linspace(0.1, 1.5, 200)
branching = [1 - brentq(lambda u, c=c: u - np.exp(-c * (1 - u**2)), 0.0, 1 - 1e-12) if c > 0.5 else 0.0 for c in fine]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(means, giant, 'o', label='projection')
ax.plot(fine, branching, color='black', linestyle='--', label='u = exp(-c (1 - u^2))')
ax.plot(means, random_graph, 's', label='Erdős-Rényi of mean degree 2c')
ax.set_xlabel('mean hyperedge degree c')
ax.set_ylabel('share of nodes in the giant component')
ax.set_title('Triangles waste links, so the giant component is smaller')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the hypergraph has hyperedges of one size, a projection
# of the predicted degree, clustering, and giant component, and feeds a random walk.


def _edges(system: RandomUniformHypergraphSystem) -> list[list[int]]:
    """Return the hyperedges of a prepared random uniform hypergraph, each sorted, in their order."""
    hypergraph = system.system_.space.hyperedges
    return [sorted(members) for members in hypergraph.edges.members(dtype=list)]


check_system(RandomUniformHypergraphSystem(random_state=0))

# Check that the nodes of a hypergraph hold their hyperedge degree next to the states of network nodes.
nodes = HypergraphNodeElement('nodes', degree=[2.0, 2.0], hyperdegree=[1.0, 1.0], n_members=2)
assert nodes.hyperdegree == [1.0, 1.0]
assert nodes.degree == [2.0, 2.0]

# Check that the hypergraph has every node and the given number of hyperedges of distinct nodes.
system = RandomUniformHypergraphSystem(n_nodes=50, n_hyperedges=20, size=4, random_state=0).prepare()
hypergraph = system.system_.space.hyperedges
assert hypergraph.num_nodes == 50
assert hypergraph.num_edges == 20
assert all(len(set(members)) == 4 for members in _edges(system))
assert system.system_.space.graph.number_of_nodes() == 50

# Check that the same seed draws the same hyperedges in the same order.
first = RandomUniformHypergraphSystem(n_nodes=30, n_hyperedges=15, random_state=7).prepare()
second = RandomUniformHypergraphSystem(n_nodes=30, n_hyperedges=15, random_state=7).prepare()
assert _edges(first) == _edges(second)

# Check that the nodes hold the degree and clustering of the projection and their hyperedge degree.
system = RandomUniformHypergraphSystem(n_nodes=40, n_hyperedges=30, size=3, random_state=1).prepare()
graph = system.system_.space.graph
nodes = system.system_.elements[0]
hyperdegree = np.zeros(40)
for members in _edges(system):
    hyperdegree[members] += 1
    assert all(graph.has_edge(a, b) for a, b in itertools.combinations(members, 2))
assert np.asarray(nodes.hyperdegree).tolist() == hyperdegree.tolist()
assert np.asarray(nodes.degree).tolist() == [graph.degree(node) for node in range(40)]
clustering = nx.clustering(graph)
assert np.asarray(nodes.clustering).tolist() == [clustering[node] for node in range(40)]

# Check that a size below 2 or above the number of nodes and a negative count raise naming the parameter.
for params, name in [
    ({'size': 1}, 'size'),
    ({'n_nodes': 5, 'size': 6}, 'size'),
    ({'n_hyperedges': -1}, 'n_hyperedges'),
]:
    with expect_error(ValidationError, f'{name} of the system RandomUniformHypergraphSystem'):
        RandomUniformHypergraphSystem(**params).prepare()

# Check that 6666 hyperedges of 3 of 20000 nodes give a projection of mean degree about 2.
minimal_example = RandomUniformHypergraphSystem(n_nodes=20000, n_hyperedges=6666, size=3, random_state=0).prepare()
graph = minimal_example.system_.space.graph
np.testing.assert_allclose(2 * graph.number_of_edges() / graph.number_of_nodes(), 2, rtol=0.0, atol=0.05)

# Check the local clustering `1/(2h - 1)` of nodes in `h` hyperedges and the transitivity `1/(1 + 2c)`.
nodes = minimal_example.system_.elements[0]
hyperdegree, clustering = np.asarray(nodes.hyperdegree), np.asarray(nodes.clustering)
for h in (1, 2, 3):
    np.testing.assert_allclose(clustering[hyperdegree == h].mean(), 1 / (2 * h - 1), rtol=0.0, atol=0.02)
c = 3 * 6666 / 20000
np.testing.assert_allclose(nx.transitivity(minimal_example.system_.space.graph), 1 / (1 + 2 * c), rtol=0.0, atol=0.02)

# Check that the giant component of the projection holds the share `1 - u`, `u = exp(-c (1 - u^2))`.
c = 3 * 6666 / 20000
u = brentq(lambda u: u - np.exp(-c * (1 - u**2)), 0.0, 1 - 1e-9)
graph = minimal_example.system_.space.graph
giant = max(len(component) for component in nx.connected_components(graph)) / graph.number_of_nodes()
np.testing.assert_allclose(giant, 1 - u, rtol=0.0, atol=0.02)

# Check that the drawn hypergraph prepares a random walk on the same nodes and hyperedges.
system = RandomUniformHypergraphSystem(n_nodes=20, n_hyperedges=12, size=3, random_state=2).prepare()
hypergraph = system.system_.space.hyperedges
walk = HypergraphRandomWalkSystem(hypergraph=hypergraph, random_state=0).prepare()
space = walk.system_.elements[0].space.prepare()
assert space.size_ == 20
assert [sorted(edge) for edge in space.hyperedges_] == _edges(system)
