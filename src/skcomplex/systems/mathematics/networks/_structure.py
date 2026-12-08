"""Network structure system.

A recorded network has its centralities, mixing, communities, and motifs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np

from ....core.analysis import motifs, network_measures
from ....core.components.elements import Element
from ....core.components.spaces import NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import AnalysisError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.networks import NetworkNodeElement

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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NetworkMeasuresElement
        >>> NetworkMeasuresElement('measures', modularity=0.4).modularity
        0.4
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

    `simulate()` runs to time 1 in frames 1 apart by default.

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

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import NetworkStructureAnalysisSystem
        >>> karate = NetworkStructureAnalysisSystem(
        ...     graph=nx.karate_club_graph(), reference='club', null_samples=0, random_state=0
        ... )
        >>> karate.prepare().system_.elements[0].degree.size
        34
    """

    _horizon = np.arange(2.0)

    _topics = ('network', 'centrality', 'communities', 'motifs', 'assortativity')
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
