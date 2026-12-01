"""Network systems.

The module covers random walks, diffusion, and PageRank on graphs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import laplacian, neighbors
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.dynamics import NetworkDynamicalSystem
from ...general.dynamics.types import Equations

WALK_MODES = ('walkers', 'master')


class NodeRankElement(Element):
    """Pages of a network, each with its rank `rank` and its number `degree` of links.

    Args:
        label:
            The label of the pages.

        rank:
            The initial rank, one per page or shared.

        degree:
            The number of links, one per page or shared.

        space:
            The network with one page per node, or `None` for one page.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NodeRankElement
        >>> NodeRankElement('pages', degree=2.0).degree
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        rank: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rank = rank
        self.degree = degree


class PagerankInteraction(Interaction):
    """The PageRank iteration `r_i' = Σ_j A_ij (d r_j / k_j + (1 - d) / (n k_i))` of a random surfer.

    The surfer follows a link with the probability `d` and jumps to a random page of the `n` pages otherwise, so the
    ranks of an undirected network without isolated pages stay normalized.

    Args:
        label:
            The label of the interaction.

        target:
            The pages whose ranks the iteration sets.

        damping:
            The probability `d` that the surfer follows a link rather than jumping to a random page.

        n_nodes:
            The number `n` of pages of the network.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import PagerankInteraction
        >>> PagerankInteraction('links', damping=0.9).damping
        0.9
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'pages', damping: float = 0.85, n_nodes: int = 1) -> None:
        super().__init__(label)
        self.target = target
        self.damping = damping
        self.n_nodes = n_nodes

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next rank, summed over the links of every page, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        page, other, damping = context.target, context.target.other, context.damping
        term = damping * other.rank / other.degree + (1 - damping) / (context.n_nodes * page.degree)
        self.laws_: list[BaseLaw] = [UpdateLaw(page.rank, neighbors(term))]


class NetworkWalkerView(AgentViewProtocol, Protocol):
    """View of a walker on a network, with its values as attributes."""

    steps: float


class NetworkWalkerElement(Element):
    """Walkers on the nodes of a network, each with its number `steps` of steps taken.

    Args:
        label:
            The label of the walkers.

        steps:
            The initial number of steps taken, one per walker or shared.

        values:
            Further values by name, such as the node `node` of every walker, or `None` for none.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The network the walkers live on, which their values `node` place them in, or `None` for the space of the
            system.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NetworkWalkerElement
        >>> NetworkWalkerElement('walkers', n_members=5).n_members
        5
    """

    _visual = ('agents', {'color_by': 'steps'})

    def __init__(
        self,
        label: str,
        *,
        steps: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.steps = steps


class NetworkStepInteraction(Interaction):
    """Step of a walker on a network to a neighbouring node drawn uniformly, counted in `steps`.

    Every walker runs the rule once per step.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers that step.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import NetworkStepInteraction
        >>> NetworkStepInteraction('walk').target
        'walkers'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

    def _step(self, agent: NetworkWalkerView, system: SystemView) -> None:
        """Move a walker to a random neighbouring node and count the step."""
        nodes = agent.get_neighbor_cells()
        if nodes:
            agent.move_to(nodes[int(system.random_state.integers(len(nodes)))])
            agent.steps += 1


class NetworkRandomWalkSystem(BaseSystem):
    """Random walkers on a network.

    The walkers visit every node of a connected graph in proportion to its degree.

    The system has the group `walkers`, whose node is the state `walkers.node`, so
    `simulate(initial_state={'walkers.node': nodes})` also chooses where they start. With `mode='master'` the system
    evolves instead the probability `p_i` of a walker at every node by the master equation `p(t + 1) = p(t) P` with
    `P = D^-1 A`, the PageRank iteration without jumps, and the probability is the state `nodes.rank` of the group
    `nodes`. It starts at `start` and tends to `k_i / 2 L` on a connected graph that is not bipartite. The master
    equation needs an undirected graph without isolated nodes, so that `P` is stochastic, and it reads no `n_walkers`.

    Args:
        graph:
            The undirected NetworkX graph, or `None` for Zachary's karate club.

        n_walkers:
            The number of walkers.

        start:
            The node every walker starts at, a sequence of one node per walker, or `None` for nodes drawn uniformly. In
            the master equation a node gives the probability 1 at that node, a sequence the share of its entries at
            every node, and `None` the uniform law.

        mode:
            `'walkers'` for walkers that step at random, or `'master'` for the probability of a walker at every node.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    Raises:
        ValidationError:
            The mode is unknown, a sequence of start nodes has not one node per walker, or the master equation runs on
            a directed graph or one with an isolated node.

    References:
        - Thurner et al. 2018
        - Jensen 2023

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import NetworkRandomWalkSystem
        >>> NetworkRandomWalkSystem(
        ...     graph=nx.cycle_graph(6), n_walkers=3, random_state=0
        ... ).prepare().system_.elements[0].n_members
        3
        >>> trajectory = NetworkRandomWalkSystem(
        ...     graph=nx.cycle_graph(6), n_walkers=2, start=0, random_state=0
        ... ).prepare().simulate(until=1)
        >>> trajectory.get_values('walkers.node')[0].tolist()
        [0, 0]
    """

    _topics = ('network', 'random walk', 'agents', 'master equation')

    @staticmethod
    def _get_graph_or_default(graph: nx.Graph | None) -> nx.Graph:
        """Return the graph, or Zachary's karate club when none is given."""
        return nx.karate_club_graph() if graph is None else graph

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_walkers: int = 50,
        start: object = None,
        mode: str = 'walkers',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 100,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.graph = graph
        self.n_walkers = n_walkers
        self.start = start
        self.mode = mode

    def _get_start_nodes(self, graph: nx.Graph) -> list[object]:
        """Return the node every walker starts at.

        Args:
            graph:
                The graph of the walk.

        Returns:
            nodes:
                One start node per walker.

        Raises:
            ValidationError:
                A sequence of start nodes has not one node per walker.
        """
        nodes = list(graph.nodes)
        if self.start is None:
            drawn = check_random_state(self.random_state).integers(len(nodes), size=self.n_walkers)
            return [nodes[int(index)] for index in drawn]
        if self.start in graph:
            return [self.start] * self.n_walkers
        given = list(cast(Sequence[object], self.start))
        if len(given) != self.n_walkers:
            error_msg = (
                f'The walkers start at {len(given)} nodes, but there are {self.n_walkers} walkers. Give one start node '
                'per walker, or one node for all of them.'
            )
            raise ValidationError(error_msg)
        return given

    def _get_master_start(self, graph: nx.Graph) -> Array:
        """Return the probability of a walker at every node at the start of the master equation.

        It is 1 at a start node, the share of the entries of a sequence of start nodes, or uniform without a start.
        """
        nodes = list(graph.nodes)
        if self.start is None:
            return np.full(len(nodes), 1 / len(nodes))
        given = [self.start] if self.start in graph else list(cast(Sequence[object], self.start))
        counts = np.array([given.count(node) for node in nodes], dtype=float)
        return counts / counts.sum()

    def _get_master_system(self, graph: nx.Graph) -> System:
        """Return the master equation `p(t + 1) = p(t) P` of the probability of a walker at every node.

        Args:
            graph:
                The graph of the walk.

        Returns:
            system:
                The system of the probabilities and their iteration.

        Raises:
            ValidationError:
                The graph is directed or has an isolated node, so `P` is not stochastic.
        """
        degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
        if graph.is_directed() or not degrees.all():
            error_msg = (
                'The master equation of a walk needs an undirected graph without isolated nodes, so that every row of '
                'the transition matrix sums to 1. Give such a graph, or use mode="walkers".'
            )
            raise ValidationError(error_msg)
        size = graph.number_of_nodes()
        nodes = NodeRankElement('nodes', rank=self._get_master_start(graph), degree=degrees, space=NetworkSpace(graph))
        return System(
            self.label,
            elements=[nodes],
            interactions=[PagerankInteraction('links', target='nodes', damping=1.0, n_nodes=size)],
        )

    def _prepare(self, context: None = None) -> None:
        """Set the system of the walkers on the network and their steps, or of the master equation.

        Args:
            context:
                Nothing: a system prepares on its own components.

        Raises:
            ValidationError:
                The mode is unknown.
        """
        super()._prepare(context)
        if self.mode not in WALK_MODES:
            error_msg = f'Unknown mode {self.mode!r}. Use one of {", ".join(WALK_MODES)}.'
            raise ValidationError(error_msg)
        graph = NetworkRandomWalkSystem._get_graph_or_default(self.graph)
        if self.mode == 'master':
            self.system_ = self._get_master_system(graph)
            return
        space = NetworkSpace(graph)
        walkers = NetworkWalkerElement(
            'walkers',
            values={'node': self._get_start_nodes(graph)},
            n_members=self.n_walkers,
            space=space,
        )
        self.system_ = System(
            self.label,
            elements=[walkers],
            interactions=[NetworkStepInteraction('walk', target='walkers')],
            space=space,
        )


class NetworkDiffusionSystem(NetworkDynamicalSystem):
    """Diffusion on a network, `du_i/dt = D Σ_j A_ij (u_j - u_i)`.

    The diffusion spreads a unit mass to every node.

    The total is conserved, and on a connected graph the content of every node tends to `1 / n`. The system has the
    contents `nodes.u`. The frames come every `dt = 0.1` units of time by default, so a frame index is not a time, and
    `trajectory.times` gives the time of every frame.

    Args:
        graph:
            The undirected NetworkX graph, or `None` for Zachary's karate club.

        D:
            The diffusion coefficient of every link.

        source:
            The index, in node order, of the node that holds the whole mass at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Thurner et al. 2018
        - Jensen 2023

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import NetworkDiffusionSystem
        >>> NetworkDiffusionSystem(graph=nx.path_graph(4)).prepare().simulate(until=0.0).get_values('nodes.u').shape
        (1, 4)
    """

    _topics = ('network', 'diffusion', 'graph laplacian', 'ode')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        D: float = 1.0,
        source: int = 0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 10.0,
        dt: float | None = 0.1,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label=label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.graph = graph
        self.D = D
        self.source = source

    def _get_graph(self) -> nx.Graph:
        """Return the graph, Zachary's karate club by default."""
        return NetworkRandomWalkSystem._get_graph_or_default(self.graph)

    def _get_states(self) -> dict[str, object]:
        """Return the content, one at the source and zero elsewhere."""
        initial = np.zeros(self._get_graph().number_of_nodes())
        initial[self.source] = 1.0
        return {'u': initial}

    def _get_parameters(self) -> dict[str, object]:
        """Return the diffusion constant."""
        return {'D': self.D}

    def _get_equations(self) -> Equations:
        """Return the diffusion `D L u` of the content by the graph Laplacian."""
        return {'u': lambda s: s.target.D * laplacian(s.target.u)}


class PagerankSystem(BaseSystem):
    """The PageRank iteration `r_i' = (1 - d) / n + d Σ_j A_ij r_j / k_j`.

    The network is undirected.

    The ranks start uniform, stay normalized, and converge to the PageRank of the graph. Every node needs a link. The
    system has the ranks `pages.rank`.

    Args:
        graph:
            The undirected NetworkX graph without isolated nodes, or `None` for Zachary's karate club.

        damping:
            The probability `d` that the surfer follows a link rather than jumping to a random node.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Brin and Page 1998
        - Thurner et al. 2018
        - Jensen 2023

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.mathematics.networks import PagerankSystem
        >>> PagerankSystem(graph=nx.cycle_graph(5)).prepare().system_.elements[0].rank.tolist()
        [0.2, 0.2, 0.2, 0.2, 0.2]
    """

    _topics = ('network', 'pagerank', 'centrality', 'discrete map')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        damping: float = 0.85,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50,
        dt: float | None = 1,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.graph = graph
        self.damping = damping

    def _prepare(self, context: None = None) -> None:
        """Set the system of the pages with uniform ranks and their iteration."""
        super()._prepare(context)
        graph = NetworkRandomWalkSystem._get_graph_or_default(self.graph)
        size = graph.number_of_nodes()
        degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
        pages = NodeRankElement('pages', rank=np.full(size, 1 / size), degree=degrees, space=NetworkSpace(graph))
        self.system_ = System(
            self.label,
            elements=[pages],
            interactions=[PagerankInteraction('links', target='pages', damping=self.damping, n_nodes=size)],
        )
