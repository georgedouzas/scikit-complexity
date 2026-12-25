"""
# Motter-Lai overload cascades

Motter and Lai's cascades of overload failures: the load of a node is the number of shortest paths through it, and
its capacity is a little more than its initial load. Removing the node of the largest load sends its paths through
other nodes, which overload and fail in turn, so one removal can bring down most of a scale-free network, while the
failure of a random node does little harm.
"""

# %%
# The network is a Barabási-Albert graph of 300 nodes with the tolerance `alpha = 0.2`. At every step the laws read
# the betweenness of the nodes on the network present, which NetworkX computes again whenever the network changes, and
# remove every node whose load exceeds its capacity.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import components, node, shortest_paths, where
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, PerMember, Role, check_random_state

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
        member = context.target
        fail = {'probability': where(shortest_paths(1) > context.capacity, 1, 0), 'change': {node(member): -1}}
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=member.load, update=shortest_paths(1)),
            DynamicLaw(target=member.giant, update=components(1, kind='largest')),
            DynamicLaw(jumps={'fail': fail}),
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
    """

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


SYSTEM = 'motter_lai_overload'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = MotterLaiOverloadSystem(tolerance=0.2, random_state=0).prepare().simulate(horizon=20, observers=[observer])


def giant_share(tolerance, attack, seed):
    """Return the share of the nodes in the largest component once the cascade stops."""
    system = MotterLaiOverloadSystem(tolerance=tolerance, attack=attack, random_state=seed)
    graph = system.prepare().simulate(horizon=20).get_network(-1).get_graph()
    return max(len(component) for component in nx.connected_components(graph)) / 300


# %%
# Largest component against the tolerance
# ---------------------------------------
# After an attack on the node of the largest load the largest component should be a small share of the network at
# low tolerances and recover as the tolerance grows, while a random failure should leave almost all of it, as Motter
# and Lai found for heterogeneous networks.

tolerances = np.linspace(0.0, 1.0, 6)
fig, axis = plt.subplots(figsize=(6, 4))
for attack in ('load', 'degree', 'random'):
    shares = [np.mean([giant_share(tolerance, attack, seed) for seed in range(3)]) for tolerance in tolerances]
    axis.plot(tolerances, shares, 'o-', label=attack)
axis.set_xlabel('tolerance alpha')
axis.set_ylabel('share of nodes in the largest component')
axis.set_title('Cascades after removing one node')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a load attack breaks the network more than a random
# failure, less so at a larger tolerance, and fails only overloaded nodes.


def _giant(seed, **arguments):
    """Return the share of the nodes in the largest component after the cascade."""
    trajectory = MotterLaiOverloadSystem(random_state=seed, **arguments).prepare().simulate(horizon=20)
    graph = trajectory.get_network(-1).get_graph()
    return max(len(component) for component in nx.connected_components(graph)) / 300


check_system(MotterLaiOverloadSystem(tolerance=0.2, random_state=0))

# Check that a load attack at tolerance 0.1 leaves less than a third, and a random failure most of the network.
attacked = [_giant(seed, tolerance=0.1, attack='load') for seed in range(3)]
failed = [_giant(seed, tolerance=0.1, attack='random') for seed in range(3)]
assert np.mean(attacked) < 1 / 3
assert np.mean(failed) > 0.9

# Check that the largest component after a load attack grows with the tolerance.
shares = [np.mean([_giant(seed, tolerance=tolerance) for seed in range(3)]) for tolerance in (0.1, 0.5, 1.0)]
assert shares[0] < shares[1] < shares[2]

# Check that every node that fails after the attack carried more load on the network before than it holds.
system = MotterLaiOverloadSystem(tolerance=0.2, random_state=1).prepare().system_
trajectory = system.prepare().simulate(horizon=6)
capacity = system.get_params()['overload__capacity']
for frame in range(1, 5):
    before, after = trajectory.get_network(frame), trajectory.get_network(frame + 1)
    loads = nx.betweenness_centrality(before.get_graph(), normalized=False)
    failed = set(before.nodes.tolist()) - set(after.nodes.tolist())
    assert failed == {node for node in before.nodes.tolist() if loads[node] > capacity[node]}

# Check that an unknown attack raises an error.
with expect_error(ValidationError, 'Unknown attack'):
    MotterLaiOverloadSystem(attack='nearest', random_state=0).prepare()
