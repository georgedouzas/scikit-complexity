"""Ant colonies that find and repair shortest paths on road networks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Hashable, Mapping, Sequence
from numbers import Real
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.spatial import Delaunay

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

CUTS = 2


class TrailSegmentView(AgentViewProtocol, Protocol):
    """View of a trail segment, with its states as attributes.

    The rules of `TrailSegmentElement` read them with checked types.
    """

    tau: float
    passable: float


class TrailSegmentElement(Element):
    """Segment of a road network between two points.

    The segment holds the pheromone ants left on it and whether it is open.

    Args:
        label:
            The label of the segment or of the group of segments.

        tau:
            The pheromone level.

        passable:
            1 while the segment can be walked and 0 once it is cut.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import TrailSegmentElement
        >>> TrailSegmentElement('segment').tau
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        tau: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        passable: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.tau = tau
        self.passable = passable


class ColonySearchInteraction(Interaction):
    """Rounds of ants that walk a road network by pheromone and length.

    The ants mark the paths they find, and the pheromone fades.

    In every round, following Argun et al. (2021, section 15.2), `ants` ants start at the vertex `start` and take up to
    `steps` steps. At vertex `i` an ant moves to the neighbour `j` with the probability `tau_ij^alpha w_ij^beta / sum_k
    tau_ik^alpha w_ik^beta`, with the weight `w_ij = 1 / d_ij` of the length `d_ij`, Eq. (15.2), and stops at the vertex
    `target`. The path of every ant that arrives is cleared of its loops, and every segment of it receives the pheromone
    `Q / L` of its length `L`, Eq. (15.3), after the pheromone of every segment has evaporated by the factor `1 - rho`,
    Eq. (15.4). At the round `cut`, two segments near the middle of the shortest path found so far are cut, as long as
    the network stays connected, and the colony must heal the disruption. The interaction reports the length of the
    shortest path of every round as `shortest`.

    Args:
        label:
            The label of the interaction.

        segments:
            The path of the group of segments.

        edges:
            The two ends of every segment, in the order of the group. Two segments can join the same ends, as the
            parallel edges of a multigraph.

        lengths:
            The length of every segment.

        start:
            The vertex the ants start from.

        target:
            The vertex the ants look for.

        ants:
            The number of ants of a round.

        steps:
            The largest number of steps of an ant in a round.

        alpha:
            The exponent of the pheromone.

        beta:
            The exponent of the weight.

        rho:
            The evaporation rate.

        Q:
            The pheromone an ant lays along a path.

        cut:
            The round at which the shortest path found is cut, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import ColonySearchInteraction
        >>> ColonySearchInteraction('search', segments='roads', edges=((0, 1),), lengths=(1.0,), target=1).ants
        20
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('shortest',)

    def __init__(
        self,
        label: str,
        *,
        segments: Role,
        edges: Sequence[tuple[int, int]] = (),
        lengths: Sequence[float] = (),
        start: int = 0,
        target: int = 1,
        ants: int = 20,
        steps: int = 80,
        alpha: float = 0.8,
        beta: float = 1.0,
        rho: float = 0.5,
        Q: float = 1.0,
        cut: int | None = None,
    ) -> None:
        super().__init__(label)
        self.segments = segments
        self.edges = edges
        self.lengths = lengths
        self.start = start
        self.target = target
        self.ants = ants
        self.steps = steps
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.cut = cut

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of a round.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._search)]

    def _search(self, system: SystemView) -> None:
        """Run one round of ants and update the pheromone.

        At the round `cut`, the round also cuts the best path.

        Args:
            system:
                The system.
        """
        segments = cast(list[TrailSegmentView], system.get_agents(self.segments))
        tau = np.array([item.tau for item in segments])
        is_open = np.array([item.passable for item in segments]) > 0
        best = system.storage.get('best')
        if (
            self.cut is not None
            and system.time >= self.cut
            and isinstance(best, list)
            and not system.storage.get('cut')
        ):
            is_open = self._disrupt(is_open, best)
            tau[~is_open] = 0.0
            system.storage['cut'] = True
        weights = system.get_parameter('alpha'), system.get_parameter('beta')
        paths = [self._walk(tau, is_open, system.random_state, weights) for _ in range(self.ants)]
        found = [path for path in paths if path]
        lengths = np.asarray(self.lengths, dtype=float)
        deposit = np.zeros_like(tau)
        shortest = np.inf
        for path in found:
            total = float(lengths[path].sum())
            deposit[path] += system.get_parameter('Q') / total
            if total < shortest:
                shortest = total
                system.storage['best'] = path
        tau = ((1 - system.get_parameter('rho')) * tau + deposit) * is_open
        for item, level, state in zip(segments, tau, is_open, strict=True):
            item.tau = float(level)
            item.passable = float(state)
        system.report('shortest', shortest if np.isfinite(shortest) else float('nan'))

    def _walk(
        self,
        tau: Array,
        is_open: npt.NDArray[np.bool_],
        rng: np.random.Generator,
        weights: tuple[float, float],
    ) -> list[int]:
        """Return the segments of the loop-free path of one ant to the target.

        The weights are the exponents `alpha` of the pheromone and `beta` of the inverse length. The walk keeps the
        segments it takes next to the vertices it visits, and a return to a vertex cuts both back to the first visit,
        so a parallel segment is credited only when it was walked. The path has no segment if the ant does not arrive.
        """
        alpha, beta = weights
        neighbours = self._get_neighbours()
        lengths = np.asarray(self.lengths, dtype=float)
        vertex, visited = self.start, [self.start]
        taken: list[int] = []
        for _ in range(self.steps):
            options = [(other, edge) for other, edge in neighbours.get(vertex, []) if is_open[edge]]
            if not options:
                return []
            edges = np.array([edge for _, edge in options])
            scores = tau[edges] ** alpha * (1 / lengths[edges]) ** beta + 1e-12
            vertex, edge = options[int(rng.choice(len(options), p=scores / scores.sum()))]
            if vertex in visited:
                first = visited.index(vertex)
                visited, taken = visited[: first + 1], taken[:first]
            else:
                visited.append(vertex)
                taken.append(edge)
            if vertex == self.target:
                return taken
        return []

    def _disrupt(self, is_open: npt.NDArray[np.bool_], best: list[int]) -> npt.NDArray[np.bool_]:
        """Return the open segments after cutting two segments of the best path.

        The two segments lie in the middle of the best path, and the cut keeps the network connected.
        """
        cut = is_open.copy()
        middle = len(best) // 2
        removed = 0
        for edge in best[middle:] + best[:middle]:
            if removed == CUTS:
                break
            trial = cut.copy()
            trial[edge] = False
            graph = nx.MultiGraph([pair for pair, keep in zip(self.edges, trial, strict=True) if keep])
            if (
                graph.has_node(self.start)
                and graph.has_node(self.target)
                and nx.has_path(graph, self.start, self.target)
            ):
                cut = trial
                removed += 1
        return cut

    def _get_neighbours(self) -> dict[int, list[tuple[int, int]]]:
        """Return the neighbours of every vertex with the index of the joining segment."""
        neighbours: dict[int, list[tuple[int, int]]] = {}
        for index, (first, second) in enumerate(self.edges):
            neighbours.setdefault(first, []).append((second, index))
            neighbours.setdefault(second, []).append((first, index))
        return neighbours


class AntColonyOptimizationSystem(BaseSystem):
    """Ants that find the shortest path between two points of a Delaunay road network.

    The ants search round after round.

    Every round the ants walk from the point nearest one corner of the unit square towards the point nearest the
    opposite corner, choosing segments by their pheromone and length, and mark the paths they find with pheromone in
    inverse proportion to their length, while all pheromone evaporates. Short paths gather pheromone fastest, so the
    colony converges on a short path, usually the shortest, as in exercise 15.7 of Argun et al. (2021). Cutting the best
    path at the round `cut` makes the colony explore again and settle on a new route, exercise 15.12. A given `graph`
    replaces the Delaunay network, and the ants walk it from `source` to `target`. It is an undirected NetworkX graph or
    multigraph whose edges carry their length as `weight`, and its nodes can have labels of any hashable type, which
    the system numbers in the order of `graph.nodes`. Member `e` of `roads` is edge `e` of `graph.edges(keys=True)` for
    a multigraph and of `graph.edges()` for a graph, the order in which NetworkX lists them, node by node in the order
    of `graph.nodes`. The parallel edges of a multigraph are separate segments, each chosen by its own pheromone and
    length, so two bridges of different lengths between two nodes are the two-bridge experiment of Goss et al. (1989).
    Every walk is a Python loop, so large road networks are slow. The system has the pheromone `roads.tau` and the open
    segments `roads.passable` of the agent group `roads`, and the shortest path of every round `search.shortest`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_points:
            The number of points of the Delaunay network, unused with a given graph.

        graph:
            The undirected graph or multigraph to walk, whose edges carry a positive length `weight`, or `None` for the
            Delaunay network of `n_points` random points.

        source:
            The node of the given graph the ants start from, or `None` without a graph.

        target:
            The node of the given graph the ants look for, joined to `source` by a path, or `None` without a graph.

        ants:
            The number of ants of a round.

        steps:
            The largest number of steps of an ant in a round.

        alpha:
            The exponent of the pheromone.

        beta:
            The exponent of the weight `1 / d` of a segment.

        rho:
            The evaporation rate.

        Q:
            The pheromone an ant lays along a path.

        cut:
            The round at which the best path is cut, or `None` for none.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the points.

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
        - Dorigo 1992
        - Goss et al. 1989
        - Deneubourg et al. 1990
        - Argun et al. 2021

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import AntColonyOptimizationSystem
        >>> AntColonyOptimizationSystem(n_points=10, random_state=0).prepare().system_.interactions[0].ants
        20

        Two bridges of lengths 13.09 and 10.91 between the nodes `'A'` and `'B'`:

        >>> import networkx as nx
        >>> bridges = nx.MultiGraph([('A', 'B', {'weight': 13.09}), ('A', 'B', {'weight': 10.91})])
        >>> system = AntColonyOptimizationSystem(graph=bridges, source='A', target='B', ants=200, random_state=0)
        >>> trajectory = system.prepare().simulate(horizon=20)
        >>> float(trajectory.get_values('search.shortest')[-1])
        10.91
    """

    _horizon = 100

    _topics = ('ant colony optimization', 'stigmergy', 'shortest path', 'agents')

    def __init__(
        self,
        *,
        n_points: int = 40,
        graph: nx.Graph | None = None,
        source: Hashable | None = None,
        target: Hashable | None = None,
        ants: int = 20,
        steps: int = 80,
        alpha: float = 0.8,
        beta: float = 1.0,
        rho: float = 0.5,
        Q: float = 1.0,
        cut: int | None = None,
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
        self.n_points = n_points
        self.graph = graph
        self.source = source
        self.target = target
        self.ants = ants
        self.steps = steps
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.cut = cut

    def _get_message(self, name: str, reason: str) -> str:
        """Return the message of a validation error that names the system and the parameter."""
        return f'The {name} of the system AntColonyOptimizationSystem {self.label!r} {reason}.'

    def _check_node(self, name: str, node: object) -> None:
        """Raise an error for a source or a target that is missing or not a node of the graph."""
        if node is None:
            error_msg = self._get_message(name, 'must be given with a graph')
            raise ValidationError(error_msg)
        try:
            present = node in cast(nx.Graph, self.graph)
        except TypeError:
            present = False
        if not present:
            error_msg = self._get_message(name, f'must be a node of the graph, not {node!r}')
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a graph that is not an undirected weighted graph, or a bad source or target.

        Raises:
            ValidationError:
                The source or the target is given without a graph, the graph is not an undirected NetworkX graph or
                multigraph or has an edge without a positive finite weight, or the source or the target is missing,
                is not a node, they are equal, or no path joins them, named in the message.
        """
        super()._check()
        if self.graph is None:
            for name, node in (('source', self.source), ('target', self.target)):
                if node is not None:
                    error_msg = self._get_message(name, 'needs a graph')
                    raise ValidationError(error_msg)
            return
        if not isinstance(self.graph, nx.Graph) or self.graph.is_directed():
            error_msg = self._get_message(
                'graph',
                f'must be an undirected NetworkX graph or multigraph, not {self.graph!r}',
            )
            raise ValidationError(error_msg)
        for first, second, weight in self.graph.edges(data='weight'):
            if not isinstance(weight, Real) or not np.isfinite(float(weight)) or weight <= 0:
                error_msg = self._get_message(
                    'graph',
                    f'must give every edge a positive weight, not {weight!r} to ({first!r}, {second!r})',
                )
                raise ValidationError(error_msg)
        self._check_node('source', self.source)
        self._check_node('target', self.target)
        if self.source == self.target:
            error_msg = self._get_message('target', f'must differ from the source {self.source!r}')
            raise ValidationError(error_msg)
        if not nx.has_path(self.graph, self.source, self.target):
            error_msg = self._get_message('target', f'must be joined to the source {self.source!r} by a path')
            raise ValidationError(error_msg)

    def _get_network(self) -> tuple[list[tuple[int, int]], list[float], int, int]:
        """Return the segments, their lengths, the start, and the target of the network the ants walk.

        Without a graph it is the Delaunay network of random points between the points nearest the corners `(0, 0)` and
        `(1, 1)`, and with one its edges between the numbers of the source and the target.
        """
        if self.graph is not None:
            number = {node: index for index, node in enumerate(self.graph.nodes)}
            listed = (
                [(first, second, weight) for first, second, _, weight in self.graph.edges(keys=True, data='weight')]
                if self.graph.is_multigraph()
                else list(self.graph.edges(data='weight'))
            )
            return (
                [(number[first], number[second]) for first, second, _ in listed],
                [float(weight) for _, _, weight in listed],
                number[self.source],
                number[self.target],
            )
        points = check_random_state(self.random_state).random((self.n_points, 2))
        triangles = Delaunay(points).simplices
        pairs = {
            (int(min(a, b)), int(max(a, b))) for triangle in triangles for a, b in itertools.combinations(triangle, 2)
        }
        edges = sorted(pairs)
        lengths = [float(np.linalg.norm(points[a] - points[b])) for a, b in edges]
        start = int(np.argmin(np.linalg.norm(points, axis=1)))
        target = int(np.argmin(np.linalg.norm(points - 1.0, axis=1)))
        return edges, lengths, start, target

    def _build_system(self) -> System:
        """Return the system of ants that find the shortest path on a road network."""
        edges, lengths, start, target = self._get_network()
        roads = TrailSegmentElement('roads', n_members=len(edges))
        search = ColonySearchInteraction(
            'search',
            segments='roads',
            edges=tuple(edges),
            lengths=tuple(lengths),
            start=start,
            target=target,
            ants=self.ants,
            steps=self.steps,
            alpha=self.alpha,
            beta=self.beta,
            rho=self.rho,
            Q=self.Q,
            cut=self.cut,
        )
        return System(self.label, elements=[roads], interactions=[search])
