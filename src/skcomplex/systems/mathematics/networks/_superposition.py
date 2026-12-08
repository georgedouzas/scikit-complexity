"""Network superposition model.

A union of Erdős-Rényi subgraphs has drawn linking probabilities.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state

DEGREE_VISUAL = ('sites', {'states': ['degree']})


class SuperposedNodeElement(Element):
    """Nodes of a superposed network, each with its degree and its clustering.

    Args:
        label:
            The label of the nodes.

        degree:
            The number of edges of every node, one per node or shared.

        clustering:
            The share of the pairs of neighbours of every node that are joined, one per node or shared.

        space:
            The network with one node per site, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import SuperposedNodeElement
        >>> SuperposedNodeElement('nodes').clustering
        0.0
    """

    _visual = DEGREE_VISUAL

    def __init__(
        self,
        label: str,
        *,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        clustering: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.degree = degree
        self.clustering = clustering


class NetworkSuperpositionSystem(BaseSystem):
    """The network superposition model.

    It joins Erdős-Rényi graphs whose linking probabilities are drawn.

    Every one of `n_subgraphs` subgraphs of `n_nodes` nodes draws one linking probability `p` from `Q(p) ~ p^-exponent`
    on `[low, high]` and links each pair of its nodes with probability `p`, and the network is the disjoint union of the
    subgraphs (Thurner et al. 2018, section 4.5.2). The subgraphs share no node, so the network has
    `n_nodes * n_subgraphs` nodes in at least `n_subgraphs` components. Its degrees mix the Poisson laws of the
    subgraphs, `P(k) = ∫ dp P(k | N p) Q(p)`, Eq. 4.34, so a power law of the probabilities gives a power law of the
    degrees up to the largest mean degree `N high`. The book draws `p` for every attempted link, which gives one
    Erdős-Rényi graph of the mean probability, so the probability is drawn once per subgraph, the reading of Eq. 4.34,
    like the cells of superstatistics. The system has the group `nodes` and their states `degree` and `clustering`.

    `simulate()` runs to time 1 in frames 1 apart by default.

    Args:
        n_nodes:
            The number of nodes of every subgraph.

        n_subgraphs:
            The number of subgraphs.

        exponent:
            The exponent of the distribution `Q(p)` of the linking probabilities.

        low:
            The smallest linking probability.

        high:
            The largest linking probability.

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

    Raises:
        ValidationError:
            The bounds of the linking probabilities are not `0 < low <= high <= 1`.

    References:
        - Abe and Thurner 2005
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NetworkSuperpositionSystem
        >>> system = NetworkSuperpositionSystem(n_nodes=10, n_subgraphs=3, random_state=0).prepare().system_
        >>> system.elements[0].degree.size
        30
    """

    _horizon = np.arange(2.0)

    _topics = ('network', 'superposition', 'random graph', 'superstatistics', 'degree distribution')

    def __init__(
        self,
        *,
        n_nodes: int = 100,
        n_subgraphs: int = 20,
        exponent: float = 2.0,
        low: float = 0.005,
        high: float = 0.1,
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
        self.n_subgraphs = n_subgraphs
        self.exponent = exponent
        self.low = low
        self.high = high

    @staticmethod
    def _get_linking_probabilities(
        size: int,
        exponent: float,
        bounds: tuple[float, float],
        rng: np.random.Generator,
    ) -> Array:
        """Return linking probabilities drawn from `Q(p) ~ p^-exponent` between two bounds.

        The draw is by inverse transform.
        """
        low, high = bounds
        uniform = rng.uniform(size=size)
        if exponent == 1:
            return low * (high / low) ** uniform
        power = 1 - exponent
        return (low**power + uniform * (high**power - low**power)) ** (1 / power)

    def _build_system(self) -> System:
        """Return the system of the nodes of the union of the subgraphs.

        Returns:
            system:
                The system of the nodes of the union of the subgraphs.

        Raises:
            ValidationError:
                The bounds of the linking probabilities are not `0 < low <= high <= 1`.
        """
        if not 0 < self.low <= self.high <= 1:
            error_msg = (
                f'The linking probabilities lie in [{self.low}, {self.high}]. Give bounds with 0 < low <= high <= 1.'
            )
            raise ValidationError(error_msg)
        rng = check_random_state(self.random_state)
        graph = nx.Graph()
        for index, chance in enumerate(
            self._get_linking_probabilities(self.n_subgraphs, self.exponent, (self.low, self.high), rng),
        ):
            subgraph = nx.fast_gnp_random_graph(self.n_nodes, float(chance), seed=rng)
            graph.update(nx.relabel_nodes(subgraph, {node: index * self.n_nodes + node for node in subgraph}))
        clustering = nx.clustering(graph)
        nodes = SuperposedNodeElement(
            'nodes',
            degree=np.asarray([graph.degree(node) for node in graph], dtype=float),
            clustering=np.asarray([clustering[node] for node in graph], dtype=float),
            space=NetworkSpace(graph),
        )
        return System(self.label, elements=[nodes])
