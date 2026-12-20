"""
# Centralities, assortativity, communities, and motifs

A stochastic block system of four planted groups splits into four communities: modularity maximization recovers the
planted blocks, and the edges packed inside the blocks close far more triangles than the degrees alone would.
"""

# %%
# The example builds `NetworkStructureAnalysisSystem` with its default network, a stochastic block system of four blocks
# of 100 nodes with mean in-block degree 16 and out-block degree 2. Every node is an agent that carries its degree,
# clustering, betweenness, and detected community, and the default blueprint draws the graph with the nodes colored by
# community.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system
from shared.mathematics.networks import NetworkNodeElement
from skcomplex.core.analysis import distribution, motifs, network_measures
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

BLOCKS = 4


BLOCK_SIZE = 100


IN_DEGREE = 16


OUT_DEGREE = 2


class NetworkMeasuresElement(Element):
    """Measures of a whole network, which the observables of a system report.

    Args:
        label:
            The label of the element.

        path_length:
            The mean shortest path length of the largest component.

        assortativity:
            The degree assortativity.

        modularity:
            The modularity of the communities found.

        agreement:
            The agreement of the communities found with a reference partition.

        triangle_zscore:
            The z-score of the number of triangles against degree-preserving edge switches.
    """

    def __init__(
        self,
        label: str,
        *,
        path_length: float = 0.0,
        assortativity: float = 0.0,
        modularity: float = 0.0,
        agreement: float = 0.0,
        triangle_zscore: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.path_length = path_length
        self.assortativity = assortativity
        self.modularity = modularity
        self.agreement = agreement
        self.triangle_zscore = triangle_zscore


def _get_path_length(s: SimpleNamespace) -> object:
    """Return the mean shortest path length of the largest component."""
    return s.measures.path_length


def _get_assortativity(s: SimpleNamespace) -> object:
    """Return the degree assortativity."""
    return s.measures.assortativity


def _get_modularity(s: SimpleNamespace) -> object:
    """Return the modularity of the detected communities."""
    return s.measures.modularity


def _get_agreement(s: SimpleNamespace) -> object:
    """Return the agreement of the detected communities with the reference partition."""
    return s.measures.agreement


def _get_triangle_zscore(s: SimpleNamespace) -> object:
    """Return the z-score of triangles against degree-preserving edge switches."""
    return s.measures.triangle_zscore


class NetworkStructureAnalysisSystem(BaseSystem):
    """A recorded network with centralities, degree mixing, communities, and motifs.

    The motifs are measured by the triangle z-score.

    Every node is an agent that carries its degree, clustering, betweenness, and the community found by Louvain
    modularity maximization. The observables report the clustering, the mean path length of the largest component, the
    degree assortativity, the modularity, the agreement of the communities with a reference partition, and the z-score
    of triangles against degree-preserving edge switches. The system has the node group `nodes` and the network measures
    `measures`.

    Args:
        graph:
            The undirected NetworkX graph, or `None` for a stochastic block system of 4 blocks of 100 nodes with mean
            in-block degree 16 and out-block degree 2.

        reference:
            The node attribute that holds the reference partition, such as `'block'` of a stochastic block system or
            `'club'` of Zachary's karate club, or `None`. The agreement is reported only when every node has it.

        null_samples:
            The number of edge-switched graphs of the triangle z-score, which is reported only when positive.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Newman 2010
        - Milo et al. 2002
        - Blondel et al. 2008
        - Bertin 2021
    """

    _topics = ('network', 'centrality', 'communities', 'motifs', 'assortativity')
    _extras = ('analysis',)
    _observables = (
        Observable('clustering', group='nodes', variable='clustering', kind='mean'),
        Observable('path_length', _get_path_length),
        Observable('assortativity', _get_assortativity),
        Observable('modularity', _get_modularity),
        Observable('agreement', _get_agreement),
        Observable('triangle_zscore', _get_triangle_zscore),
    )
    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        reference: str | None = 'block',
        null_samples: int = 10,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.graph = graph
        self.reference = reference
        self.null_samples = null_samples

    @staticmethod
    def _get_planted_partition(random_state: int | np.random.Generator | None) -> nx.Graph:
        """Return a stochastic block graph of 4 blocks of 100 nodes.

        The mean degree is 16 in a block and 2 out of it.
        """
        inside = IN_DEGREE / (BLOCK_SIZE - 1)
        outside = OUT_DEGREE / ((BLOCKS - 1) * BLOCK_SIZE)
        probabilities = [[inside if row == column else outside for column in range(BLOCKS)] for row in range(BLOCKS)]
        return nx.stochastic_block_model([BLOCK_SIZE] * BLOCKS, probabilities, seed=random_state)

    @staticmethod
    def _get_reference(graph: nx.Graph, attribute: str | None) -> list[object] | None:
        """Return the reference community of every node from an attribute.

        The community is `None` when a node lacks the attribute.
        """
        if attribute is None:
            return None
        values = nx.get_node_attributes(graph, attribute)
        return [values[node] for node in graph.nodes()] if len(values) == graph.number_of_nodes() else None

    def _build_system(self) -> System:
        """Return a recorded network with centralities, mixing, communities, and motifs.

        The mixing is degree mixing, and the motifs are measured by the triangle z-score.
        """
        network = self._get_planted_partition(self.random_state) if self.graph is None else self.graph
        found = network_measures(
            network,
            kind='communities',
            kind_params={'reference': self._get_reference(network, self.reference)},
            random_state=self.random_state,
        )
        summary = network_measures(network)
        clustering = nx.clustering(network)
        centrality = network_measures(network, kind='centrality', kind_params={'centrality': 'betweenness'}).centrality
        assortativity = network_measures(network, kind='assortativity').assortativity
        labels, modularity, path_length = found.labels, found.modularity, summary.path_length
        if labels is None or modularity is None or path_length is None or centrality is None or assortativity is None:
            error_msg = 'The network measures miss the communities, the summary, the centrality, or the assortativity.'
            raise AnalysisError(error_msg)
        betweenness = centrality[0]
        nodes = NetworkNodeElement(
            'nodes',
            degree=np.asarray([network.degree(node) for node in network], dtype=float),
            clustering=np.asarray([clustering[node] for node in network], dtype=float),
            betweenness=np.asarray([betweenness[node] for node in network], dtype=float),
            community=labels[0].astype(float),
            space=NetworkSpace(network),
        )
        zscore = 0.0
        if self.null_samples:
            scores = motifs(
                network,
                kind='z-scores',
                kind_params={'n_samples': self.null_samples},
                random_state=self.random_state,
            ).z_scores
            zscore = 0.0 if scores is None else scores[0]['triangle']
        measures = NetworkMeasuresElement(
            'measures',
            path_length=float(path_length[0]),
            assortativity=float(assortativity[0]),
            modularity=float(modularity[0]),
            agreement=0.0 if found.agreement is None else float(found.agreement[0]),
            triangle_zscore=zscore,
        )
        return System(self.label, elements=[nodes, measures])


SYSTEM = 'network_structure_analysis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NetworkStructureAnalysisSystem(null_samples=0, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(2.0))
)

# %%
# Degrees and motifs
# ------------------
# The degrees of a block system are close to Poisson around the mean degree of 18, so their survival function falls
# fast, without a heavy tail. The z-scores of open and closed triads against degree-preserving edge switches measure
# how far the triad counts lie from what the degrees alone give: the blocks pack edges together, so closed triangles
# should be over-represented with a large positive z-score.

network = network_measures(trajectory, kind='degrees')
degrees = network.degrees[-1]
ccdf = distribution(degrees, kind='ccdf')
values, survival = ccdf.support, ccdf.survival
scores = motifs(trajectory, kind='z-scores', kind_params={'n_samples': 10}, random_state=0).z_scores[-1]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(values, survival, 'o-', markersize=3)
left.axvline(np.mean(degrees), color='black', linestyle=':', label='mean degree')
left.set_yscale('log')
left.set_xlabel('degree k')
left.set_ylabel('P(degree >= k)')
left.set_title(f"Degree distribution, modularity {trajectory.get_values('modularity')[-1]:.2f}")
left.legend()
right.bar(list(scores), list(scores.values()))
right.axhline(0, color='black', linewidth=0.8)
right.set_ylabel('z-score against edge switches')
right.set_title('Triad z-scores')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the measures of a planted partition and of Zachary's
# karate club agree with NetworkX and find their communities.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(NetworkStructureAnalysisSystem(null_samples=0, random_state=0))

# Check that a planted partition of 4 blocks of 100 nodes is recorded with its measures and its blocks found.
system = NetworkStructureAnalysisSystem(null_samples=5, random_state=0)
trajectory = _run(system, 1)
nodes = system.system_.elements[0]
assert nodes.degree.size == 400
for name in ('clustering', 'path_length', 'assortativity', 'modularity', 'triangle_zscore'):
    assert np.isfinite(trajectory.get_values(name)[-1])
assert trajectory.get_values('agreement')[-1] > 0.9
assert len(np.unique(nodes.community)) == 4

# Check that Zachary's karate club gives the NetworkX clustering and path length and at least two communities.
graph = nx.karate_club_graph()
system = NetworkStructureAnalysisSystem(graph=graph, reference='club', null_samples=0, random_state=0)
trajectory = _run(system, 1)
np.testing.assert_allclose(trajectory.get_values('clustering')[-1], nx.average_clustering(graph), rtol=0.0, atol=1e-12)
np.testing.assert_allclose(
    trajectory.get_values('path_length')[-1],
    nx.average_shortest_path_length(graph),
    rtol=0.0,
    atol=1e-12,
)
assert len(np.unique(system.system_.elements[0].community)) >= 2
assert trajectory.get_values('modularity')[-1] > 0.35
assert trajectory.get_values('triangle_zscore')[-1] == 0.0
