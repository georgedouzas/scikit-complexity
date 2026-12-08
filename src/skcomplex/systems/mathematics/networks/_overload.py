"""Cascades of overload failures.

The load of a node is the number of shortest paths through it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import components, shortest_paths, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state

ATTACKS = ('load', 'degree', 'random')


class LoadedNodeElement(Element):
    """Nodes of a network, each with its load and the size of the largest component.

    The capacity of every node is the parameter `capacity` of `OverloadInteraction`.

    Args:
        label:
            The label of the nodes.

        load:
            The initial betweenness of every node, one per node or shared.

        giant:
            The initial number of nodes of the largest connected component, the same for every node.

        space:
            The network with one node per site, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import LoadedNodeElement
        >>> LoadedNodeElement('nodes', giant=12.0).giant
        12.0
    """

    def __init__(
        self,
        label: str,
        *,
        load: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        giant: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.load = load
        self.giant = giant


class OverloadInteraction(Interaction):
    """Failure of every node whose load, the number of shortest paths through it, exceeds its capacity.

    At the start of every step the load of every node and the size of the largest component are read from the network
    present, and every overloaded node leaves the network at the end of the step. Every node keeps its own capacity
    while the others leave.

    Args:
        label:
            The label of the interaction.

        target:
            The nodes whose loads and sizes the interaction sets and that fail.

        capacity:
            The largest load every node carries, a negative value for a node that fails at the first step.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import OverloadInteraction
        >>> OverloadInteraction('overload').target
        'nodes'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'nodes',
        capacity: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.capacity = capacity

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the loads, the size of the largest component, and the failures as the laws.

        Args:
            context:
                The namespace of the nodes, and the capacity of every node.
        """
        super()._prepare(context)
        node = context.target
        self.laws_: list[BaseLaw] = [
            UpdateLaw(node.load, shortest_paths(1)),
            UpdateLaw(node.giant, components(1, kind='largest')),
            UpdateLaw(None, where(shortest_paths(1) > context.capacity, 1, 0), request='remove-node'),
        ]


class MotterLaiOverloadSystem(BaseSystem):
    """The cascade of overload failures of Motter and Lai after one node is removed.

    The load of a node is its betweenness, the number of shortest paths between other pairs of nodes that pass through
    it, and its capacity is `(1 + tolerance)` times its load on the intact network (Motter and Lai 2002, as Artime et
    al. 2025, section 5, review it). The attack removes one node at the first step, the node of the largest load, of the
    largest degree, or a random node. Every later step the loads are those of the network present, and every node whose
    load exceeds its capacity fails at once, until no node is overloaded. A heterogeneous network loses most of its
    largest component after an attack on a node of large load and a low tolerance, and keeps it after a random failure.
    The system has the nodes `nodes`, their `load` and the size of the largest component `giant`, and the capacity of
    every node `overload.capacity`. Every
    node present holds in `nodes.giant` the size of the largest component of the network at the start of the step, the
    same for all of them, and a node that has failed reads `nan`, so the size at a frame is the largest value of its
    row of `trajectory.get_values('nodes.giant')`.

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

    Args:
        graph:
            The NetworkX graph, or `None` for a Barabási-Albert graph of 300 nodes with two edges per new node.

        tolerance:
            The spare capacity `alpha` of every node, as a share of its initial load.

        attack:
            `'load'` for the node of the largest load, `'degree'` for that of the largest degree, or `'random'`.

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
            The attack is unknown.

    References:
        - Motter and Lai 2002
        - Artime et al. 2025

    Examples:
        >>> from skcomplex.systems.mathematics.networks import MotterLaiOverloadSystem
        >>> trajectory = MotterLaiOverloadSystem(tolerance=0.1, random_state=0).prepare().simulate(horizon=10)
        >>> int(trajectory.get_network(-1).nodes.size) < 300
        True
    """

    _horizon = 20

    _topics = ('network', 'robustness', 'cascade', 'betweenness', 'overload')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        tolerance: float = 0.2,
        attack: str = 'load',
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
        self.graph = graph
        self.tolerance = tolerance
        self.attack = attack

    def _build_system(self) -> System:
        """Return the system of the loaded nodes of the network after the attack.

        Returns:
            system:
                The system of the loaded nodes of the network after the attack.

        Raises:
            ValidationError:
                The attack is unknown.
        """
        if self.attack not in ATTACKS:
            error_msg = f'Unknown attack {self.attack!r}. Use one of {", ".join(ATTACKS)}.'
            raise ValidationError(error_msg)
        rng = check_random_state(self.random_state)
        graph = nx.barabasi_albert_graph(300, 2, seed=int(rng.integers(2**31))) if self.graph is None else self.graph
        graph = nx.convert_node_labels_to_integers(graph)
        found = nx.betweenness_centrality(graph, normalized=False)
        loads = np.asarray([found[node] for node in graph.nodes], dtype=float)
        degrees = np.asarray([degree for _, degree in graph.degree()], dtype=float)
        target = {
            'load': int(np.argmax(loads)),
            'degree': int(np.argmax(degrees)),
            'random': int(rng.integers(len(loads))),
        }[self.attack]
        capacities = (1 + self.tolerance) * loads
        capacities[target] = -1.0
        nodes = LoadedNodeElement(
            'nodes',
            load=loads,
            giant=float(len(loads)),
            space=NetworkSpace(graph),
        )
        return System(self.label, elements=[nodes], interactions=[OverloadInteraction('overload', capacity=capacities)])
