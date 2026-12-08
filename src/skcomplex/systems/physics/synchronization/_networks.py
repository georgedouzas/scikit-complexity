"""Synchronization on complex networks.

Coupled logistic maps sit on the nodes of a graph.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

GRAPHS = ('watts_strogatz', 'erdos_renyi', 'barabasi_albert')
MIN_NODES = 2


class LogisticNodeElement(Element):
    """Logistic maps on the nodes of a network, with their values.

    `LogisticCouplingInteraction` iterates `x_i(t + 1) = (1 - epsilon) f(x_i) + epsilon mean_j f(x_j)`, where the map
    `f(x) = r x (1 - x)` of the node mixes with the mean of the maps of its neighbours `j` on the network.

    Args:
        label:
            The label of the maps.

        x:
            The initial value, or one value per node.

        space:
            The network or lattice with one map on every node, or `None` for one map.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import LogisticNodeElement
        >>> LogisticNodeElement('node').x
        0.5
    """

    _visual = ('sites', {'states': ['x'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.5,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class LogisticCouplingInteraction(Interaction):
    """Coupled logistic maps.

    The maps follow `x_i(t + 1) = (1 - epsilon) f(x_i) + epsilon mean_j f(x_j)` with `f(x) = r x (1 - x)`.

    The map of every node mixes with the mean of the maps of its neighbours `j` on its lattice or network, with the
    growth rate `r` and the weight `epsilon` of the neighbours. A node with no neighbours keeps `(1 - epsilon) f(x_i)`.
    It is the map form of coupling, as for populations on islands that exchange migrants or chaotic lasers that share
    light.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the maps, on the nodes of a lattice or network.

        state:
            The name of the state that the maps iterate.

        r:
            The growth rate of the logistic map.

        epsilon:
            The weight of the neighbours.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.core.components.spaces import NetworkSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.synchronization import LogisticCouplingInteraction, LogisticNodeElement
        >>> maps = LogisticNodeElement('maps', x=[0.25, 0.5], space=NetworkSpace(nx.path_graph(2)))
        >>> coupling = LogisticCouplingInteraction('coupling', target='maps', epsilon=0.5)
        >>> system = System(elements=[maps], interactions=[coupling])
        >>> system.prepare().simulate(horizon=1).get_values('maps.x')[-1].tolist()
        [0.875, 0.875]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        r: float = 4.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.r = r
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of every node mixed with the mean map of its neighbours.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        node = context.target
        x, other = getattr(node, self.state), getattr(node.other, self.state)
        r, epsilon = context.r, context.epsilon
        neighbours = neighbors(r * other * (1 - other), kind='mean')
        self.laws_ = [UpdateLaw(x, (1 - epsilon) * (r * x * (1 - x)) + epsilon * neighbours)]


class CoupledMapLatticesOnNetworksSystem(BaseSystem):
    """Chaotic logistic maps on the nodes of a network.

    Each map is pulled towards the mean of its neighbours.

    Node `i` follows `x_i(t + 1) = (1 - epsilon) f(x_i) + (epsilon / k_i) sum_j A_ij f(x_j)` with the logistic map `f(x)
    = r x (1 - x)`, a mean over the neighbours of the network. For a coupling `epsilon` large enough against the
    Lyapunov exponent of the map and the spectral gap of the network, the maps synchronize on one chaotic orbit, and the
    variance of the states over the nodes falls to zero. Below it they stay incoherent. The system has the states
    `maps.x` and their variance over the nodes, `spread`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        n_nodes:
            The number of maps, the nodes of the network.

        graph:
            The generator of the network, `'watts_strogatz'`, `'erdos_renyi'`, or `'barabasi_albert'`.

        degree:
            The mean degree of the network.

        rewiring:
            The probability of rewiring every edge of the Watts-Strogatz ring.

        r:
            The parameter of the logistic map, chaotic at 4.

        epsilon:
            The coupling between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and the initial states.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The number of nodes, the graph, or the degree is invalid, named in the message.

    References:
        - Arenas et al. 2008
        - Kaneko 1989

    Examples:
        >>> from skcomplex.systems.physics.synchronization import CoupledMapLatticesOnNetworksSystem
        >>> CoupledMapLatticesOnNetworksSystem(n_nodes=30).prepare().system_.elements[0].space.graph.number_of_nodes()
        30
    """

    _horizon = np.arange(101.0)

    _topics = ('synchronization', 'map', 'chaos', 'network')

    def __init__(
        self,
        *,
        n_nodes: int = 100,
        graph: str = 'erdos_renyi',
        degree: int = 20,
        rewiring: float = 0.1,
        r: float = 4.0,
        epsilon: float = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('spread', group='maps', variable='x', kind='var'),),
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
        self.graph = graph
        self.degree = degree
        self.rewiring = rewiring
        self.r = r
        self.epsilon = epsilon

    @staticmethod
    def _get_graph(
        name: str,
        n_nodes: int,
        degree: int,
        rewiring: float,
        random_state: np.random.Generator,
    ) -> nx.Graph:
        """Return a network of a generator with a mean degree near `degree`."""
        if name == 'watts_strogatz':
            return nx.watts_strogatz_graph(n_nodes, degree, rewiring, seed=random_state)
        if name == 'erdos_renyi':
            return nx.gnp_random_graph(n_nodes, degree / (n_nodes - 1), seed=random_state)
        return nx.barabasi_albert_graph(n_nodes, max(degree // 2, 1), seed=random_state)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of nodes, the graph, or the degree is invalid, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        if not isinstance(self.n_nodes, int) or self.n_nodes < MIN_NODES:
            error_msg = f'The n_nodes of {owner} is {self.n_nodes!r}. Give at least 2 nodes.'
            raise ValidationError(error_msg)
        if self.graph not in GRAPHS:
            error_msg = f'The graph of {owner} is {self.graph!r}. Use one of {", ".join(map(repr, GRAPHS))}.'
            raise ValidationError(error_msg)
        if not isinstance(self.degree, int) or not 0 < self.degree < self.n_nodes:
            error_msg = f'The degree of {owner} is {self.degree!r}. Give a positive degree below n_nodes.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of chaotic logistic maps on the nodes of a network."""
        structure, rng = check_random_state(self.random_state).spawn(2)
        graph = CoupledMapLatticesOnNetworksSystem._get_graph(
            self.graph,
            self.n_nodes,
            self.degree,
            self.rewiring,
            structure,
        )
        space = NetworkSpace(graph)
        maps = LogisticNodeElement(
            'maps',
            x=rng.uniform(0.0, 1.0, self.n_nodes),
            space=space,
        )
        coupling = LogisticCouplingInteraction('coupling', target='maps', r=self.r, epsilon=self.epsilon)
        return System(self.label, elements=[maps], interactions=[coupling])
