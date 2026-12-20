"""
# Ant colony optimization

Ants walk a road network between their nest and a food source, choosing roads by their pheromone and length, and mark
the paths they find. Pheromone gathers fastest on short paths and fades elsewhere, so the colony settles on a short
route, and after two roads of it are cut, explores again and finds a new one.
"""

# %%
# The example builds `AntColonyOptimizationSystem` on a Delaunay network of 40 points, with the best path cut at round
# 50. The observer saves every round with the default blueprint, whose primary view is the time series of the shortest
# path of every round.

import itertools
from collections.abc import Hashable, Mapping, Sequence
from numbers import Real
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.spatial import Delaunay

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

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
    """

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


SYSTEM = 'ant_colony_optimization'

system = AntColonyOptimizationSystem(cut=50, random_state=0).prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=100)

# %%
# Convergence and healing
# -----------------------
# The shortest path of a round should fall close to the shortest path of the network, computed by Dijkstra's algorithm,
# jump up when the best route is cut, and settle again near the new shortest path.

search = system.interactions[0]
is_open = trajectory.get_agents('roads', 100).values['passable']
tau = trajectory.get_agents('roads', 100).values['tau']
graph = nx.Graph()
for (first, second), length, kept in zip(search.edges, search.lengths, is_open, strict=True):
    graph.add_edge(first, second, weight=length if kept else np.inf)
before = nx.Graph([(a, b, {'weight': length}) for (a, b), length in zip(search.edges, search.lengths, strict=True)])
fig, (series, roads) = plt.subplots(1, 2, figsize=(11, 4.5))
series.plot(trajectory.times, trajectory.get_values('search.shortest'), label='shortest path of a round')
series.axhline(nx.shortest_path_length(before, search.start, search.target, weight='weight'), color='black', ls='--')
series.axhline(nx.shortest_path_length(graph, search.start, search.target, weight='weight'), color='gray', ls=':')
series.axvline(50, color='tab:red', alpha=0.5, label='cut')
series.set_xlabel('round')
series.set_ylabel('path length')
series.set_title('Colony converges, then heals the cut')
series.legend()
points = np.random.default_rng(0).random((40, 2))
for (first, second), level, kept in zip(search.edges, tau, is_open, strict=True):
    style = '-' if kept else ':'
    roads.plot(*points[[first, second]].T, style, color='tab:orange', lw=0.5 + 4 * level / max(tau.max(), 1e-9))
roads.plot(*points[search.start], 's', color='black')
roads.plot(*points[search.target], 'o', color='black')
roads.set_title('Pheromone at the end, cut roads dotted')
roads.set_aspect('equal')
fig.tight_layout()
plt.show()

# %%
# The two-bridge experiment
# -------------------------
# A given graph replaces the Delaunay network. Two bridges of lengths 13.09 and 10.91 join the nest `'A'` and the food
# `'B'`, as parallel edges of a multigraph, the experiment of Goss et al. (1989) and Deneubourg et al. (1990). Member
# `e` of `roads` is edge `e` of the multigraph, so `roads.tau` holds the pheromone of each bridge. A large colony should
# move its pheromone to the short bridge within a few rounds. A small colony follows the first chance trails, so it can
# lock in on the long bridge, and the share of seeds that end there should fall as the colony grows.

bridges = nx.MultiGraph([('A', 'B', {'weight': 13.09}), ('A', 'B', {'weight': 10.91})])


def run_bridges(ants: int, seed: int, until: int = 30):
    """Return the trajectory of the two-bridge experiment for a colony and a seed."""
    system = AntColonyOptimizationSystem(
        graph=bridges,
        source='A',
        target='B',
        ants=ants,
        rho=0.1,
        random_state=seed,
    )
    return system.prepare().simulate(horizon=until)


fig, (shares, locked) = plt.subplots(1, 2, figsize=(11, 4.5))
for ants in (2, 20, 200):
    tau = run_bridges(ants, 0).get_values('roads.tau')
    shares.plot(tau[:, 1] / tau.sum(axis=1), label=f'{ants} ants')
shares.set_xlabel('round')
shares.set_ylabel('share of pheromone on the short bridge')
shares.set_title('Large colonies choose the short bridge')
shares.legend()
colonies = [1, 2, 5, 20, 200]
lock_in = []
for ants in colonies:
    finals = [run_bridges(ants, seed).get_values('roads.tau')[-1] for seed in range(20)]
    lock_in.append(np.mean([tau[0] > tau[1] for tau in finals]))
locked.semilogx(colonies, lock_in, 'o-')
locked.set_xlabel('ants')
locked.set_ylabel('share of 20 seeds locked on the long bridge')
locked.set_title('Small colonies lock in')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the ants settle near the shortest path and again after a cut,
# the pheromone moves to the shorter of two bridges, a given graph finds its shortest path under labels of any type, an
# invalid graph is rejected, and small colonies lock in on the long bridge more often.

BUILT_IN_TAU = [
    0.079464537618,
    0.025721293501,
    4.475415143894,
    4.545085253657,
    0.002007810557,
    0.00532613718,
    10.597576771394,
    6.663735773086,
    5.337516550366,
    1.678830773642,
    2.319093e-06,
    11.178628398134,
    5.305325701223,
    1.514044896158,
    5.06707662326,
    3.919086852531,
    2.62107e-07,
    4.0288415e-05,
    1.842e-09,
    0.001912099546,
    1.957087534723,
    1.842e-09,
    4.947e-09,
    0.002007806541,
    1.7826e-08,
    2.1842e-08,
    0.073195997031,
    0.000145150344,
    2.009993e-06,
    5.802456351325,
    3.217645005797,
    6.501257555493,
    1.32144e-07,
    8.630495514715,
    1.857149664165,
    9.88e-09,
    0.000187164453,
    3.976518167636,
    1.95730839138,
    0.093751503006,
    9.31e-10,
    4.846795594678,
    2.225124625783,
    3.838681768366,
    3.836058437737,
    0.285649643212,
    0.100251827593,
    0.285651473441,
    9.31e-10,
]
BUILT_IN_SHORTEST = [
    np.nan,
    1.41815588346,
    1.448567675564,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.521999010406,
    1.41815588346,
    1.41815588346,
    1.448567675564,
    1.448567675564,
    1.448567675564,
    1.506281050138,
    1.41815588346,
    1.553233505684,
    1.447216153162,
    1.41815588346,
    1.506281050138,
    1.41815588346,
    1.447216153162,
    1.448567675564,
    1.41815588346,
    1.447216153162,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
    1.41815588346,
]
LOCK_IN_RHO = 0.1
LOCK_IN_ROUNDS = 30
BRIDGES = (13.09, 10.91)
DIAMOND = ((0, 1, 1.0), (1, 4, 1.0), (0, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (0, 4, 3.5))


def _shortest(interaction, is_open=None):
    """Return the length of the shortest path between the start and the target through the open segments."""
    graph = nx.Graph()
    for index, ((first, second), length) in enumerate(zip(interaction.edges, interaction.lengths, strict=True)):
        if is_open is None or is_open[index]:
            graph.add_edge(first, second, weight=length)
    return nx.shortest_path_length(graph, interaction.start, interaction.target, weight='weight')


def _tau(trajectory):
    """Return the pheromone of every segment at every frame, one row per frame."""
    return trajectory.get_values('roads.tau')


def _bridges(weights=BRIDGES):
    """Return the two bridges between `'A'` and `'B'` with the given lengths."""
    graph = nx.MultiGraph()
    for weight in weights:
        graph.add_edge('A', 'B', weight=weight)
    return graph


def _invalid_graphs():
    """Return the invalid arguments of a given graph with the parameter each error names."""
    graph = nx.Graph()
    graph.add_weighted_edges_from(DIAMOND)
    unweighted = nx.path_graph(3)
    negative = nx.Graph([(0, 1, {'weight': -1.0})])
    split = nx.Graph([(0, 1, {'weight': 1.0}), (2, 3, {'weight': 1.0})])
    return [
        ({'graph': [(0, 1)], 'source': 0, 'target': 1}, 'graph'),
        ({'graph': nx.DiGraph([(0, 1, {'weight': 1.0})]), 'source': 0, 'target': 1}, 'graph'),
        ({'graph': unweighted, 'source': 0, 'target': 2}, 'graph'),
        ({'graph': negative, 'source': 0, 'target': 1}, 'graph'),
        ({'graph': graph, 'target': 4}, 'source'),
        ({'graph': graph, 'source': 9, 'target': 4}, 'source'),
        ({'graph': graph, 'source': 0}, 'target'),
        ({'graph': graph, 'source': 0, 'target': 'Z'}, 'target'),
        ({'graph': graph, 'source': 0, 'target': 0}, 'target'),
        ({'graph': split, 'source': 0, 'target': 3}, 'target'),
        ({'source': 0}, 'source'),
        ({'target': 1}, 'target'),
    ]


def _locked(ants):
    """Return the share of 50 seeds in which a colony of `ants` ends with more pheromone on the longer bridge."""
    shares = []
    for seed in range(50):
        colony = AntColonyOptimizationSystem(
            graph=_bridges(),
            source='A',
            target='B',
            ants=ants,
            rho=LOCK_IN_RHO,
            random_state=seed,
        )
        tau = _tau(colony.prepare().simulate(horizon=LOCK_IN_ROUNDS))[-1]
        shares.append(tau[0] > tau[1])
    return float(np.mean(shares))


check_system(AntColonyOptimizationSystem(cut=50, random_state=0))

for seed in (0, 2):
    colony = AntColonyOptimizationSystem(cut=50, random_state=seed).prepare().system_
    search = colony.interactions[0]
    run = colony.set_params(random_state=seed).prepare().simulate(horizon=100)
    lengths = run.get_values('search.shortest')
    assert lengths[49] < 1.1 * _shortest(search)
    is_open = run.get_agents('roads', 100).values['passable']
    assert (is_open == 0).sum() == 2
    assert np.nanmin(lengths[80:]) < 1.2 * _shortest(search, is_open)
    assert np.nanmin(lengths[80:]) >= _shortest(search, is_open) - 1e-9

for lengths in (BRIDGES, BRIDGES[::-1]):
    search = ColonySearchInteraction(
        'search',
        segments='roads',
        edges=((0, 1), (0, 1)),
        lengths=lengths,
        start=0,
        target=1,
        ants=200,
    )
    built = System(elements=[TrailSegmentElement('roads', n_members=2)], interactions=[search])
    run = built.set_params(random_state=0).prepare().simulate(horizon=20)
    tau = _tau(run)[-1]
    short = int(np.argmin(lengths))
    assert tau[short] > 2 * tau[1 - short]
    assert abs(run.get_values('search.shortest')[-1] - 10.91) <= 1e-6 * 10.91

search = ColonySearchInteraction('search', segments='roads', edges=((0, 1), (0, 1)), lengths=BRIDGES, target=1)
assert search._disrupt(np.array([True, True]), [1]).tolist() == [True, False]

run = AntColonyOptimizationSystem(n_points=20, random_state=0).prepare().simulate(horizon=30)
np.testing.assert_allclose(_tau(run)[-1], BUILT_IN_TAU, atol=1e-9)
np.testing.assert_allclose(run.get_values('search.shortest'), BUILT_IN_SHORTEST, atol=1e-9)

graph = nx.Graph()
graph.add_weighted_edges_from(DIAMOND)
run = (
    AntColonyOptimizationSystem(graph=graph, source=0, target=4, ants=50, random_state=0).prepare().simulate(horizon=30)
)
tau = _tau(run)
assert tau.shape == (31, 6)
path = [list(graph.edges()).index(edge) for edge in ((0, 1), (1, 4))]
assert sorted(np.argsort(tau[-1])[-2:].tolist()) == sorted(path)
assert run.get_values('search.shortest').shape == (31,)
shortest = nx.shortest_path_length(graph, 0, 4, weight='weight')
assert abs(run.get_values('search.shortest')[-1] - shortest) <= 1e-6 * shortest

named = nx.relabel_nodes(graph, dict(enumerate('ABCDE')))
runs = [
    AntColonyOptimizationSystem(graph=given, source=source, target=target, random_state=3)
    .prepare()
    .simulate(horizon=10)
    for given, source, target in ((graph, 0, 4), (named, 'A', 'E'))
]
np.testing.assert_array_equal(_tau(runs[0]), _tau(runs[1]))

for params, name in _invalid_graphs():
    with expect_error(ValidationError, f'{name} of the system AntColonyOptimizationSystem'):
        AntColonyOptimizationSystem(**params).prepare()

for weights in (BRIDGES, BRIDGES[::-1]):
    colony = AntColonyOptimizationSystem(graph=_bridges(weights), source='A', target='B', ants=200, random_state=0)
    run = colony.prepare().simulate(horizon=20)
    tau = _tau(run)[-1]
    short = weights.index(10.91)
    assert tau[short] > 2 * tau[1 - short]
    assert abs(run.get_values('search.shortest')[-1] - 10.91) <= 1e-6 * 10.91

small, large = _locked(2), _locked(200)
assert small > large
assert small > 0.05
