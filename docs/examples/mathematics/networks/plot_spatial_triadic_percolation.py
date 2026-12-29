"""
# Spatial triadic percolation

Nodes on a torus are linked to nearby nodes, and every link is regulated by nearby nodes, positively or negatively. A
link stays active only while one of its positive regulators lies in the giant component and none of its negative
regulators does. Since the regulation is local, the giant component forms clusters, stripes, and octopus-like shapes
that move and blink instead of settling.
"""

# %%
# Sixteen hundred nodes lie on a torus of side 4 with links of typical length 0.25 and regulators within a typical
# distance of 0.25, as positive as negative, and a link the regulation allows is active with probability `p = 0.8`.
# The nodes keep their positions, so the network view shows the giant component in space.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import SR, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import components, draw, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

CHUNK = 500


ACTIVITY_VISUAL = ('sites', {'states': ['active'], 'low': 0.0, 'high': 1.0})


class PercolatingNodeElement(Element):
    """Node of a network with spatial triadic regulation.

    The node is active when it belongs to the giant component.

    Args:
        label:
            The label of the node group.

        active:
            1 when the node is in the giant component of the active links, and 0 otherwise.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = ACTIVITY_VISUAL

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[float, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.active = active


class SignedLinkElement(Element):
    """Link regulated by signed nodes.

    The link has its activity and the numbers of its negative and positive regulators.

    Args:
        label:
            The label of the link group.

        active:
            1 when the link is active, and 0 otherwise.

        negatives:
            The number of regulating nodes that let the link be active only while they are inactive, the first
            regulators of its hyperedge.

        positives:
            The number of regulating nodes that let the link be active while they are active, the regulators of its
            hyperedge after the negative ones.

        space:
            The network whose links hold one member each, or `None` for one link.
    """

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        negatives: Annotated[object, RealSet.closed_open(0, oo)] = 0,
        positives: Annotated[object, RealSet.closed_open(0, oo)] = 1,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space, on='edges' if space is not None else None)
        self.active = active
        self.negatives = negatives
        self.positives = positives


class SignedRegulationInteraction(Interaction):
    """Regulation of every link by signed regulating nodes.

    The regulators let the link be active with probability `p` in its phase.

    Every hyperedge `(i, j, r_1, ..., r_m)` holds the two ends of the link `(i, j)` and its regulating nodes, first its
    `negatives` negative regulators and then its `positives` positive ones, which the link reads. Further members pad
    the hyperedges to one size and regulate nothing, so links with several numbers of regulators share one size and one
    law writes every link once. In every step the link becomes active with probability `p` when none of its negative
    regulators is active and at least one of its positive regulators is active, or, for a link without positive
    regulators, when none of its negative regulators is active, and inactive otherwise.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='hyperedges')`.

        p:
            The probability that a link the regulation allows is active.

        phase:
            The phase of the step the regulation runs in, or `''` for the default phase.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        group: str = 'nodes',
        space: CellSpace | None = None,
        p: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        phase: str = '',
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.p = p
        self.phase = phase

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='hyperedges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activity of the link from its regulating nodes, the members of the hyperedge after its ends.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        negatives, positives = s.get_value(f'{self.group}.negatives', at='edge'), s.get_value(
            f'{self.group}.positives',
            at='edge',
        )
        blocked, silent = SR(1), SR(1)
        for position, regulator in enumerate(s.get_value(self.group, at='others')[1:]):
            blocked *= 1 - where(negatives > position, regulator.active, 0)
            positive = where(negatives > position, 0, where(negatives + positives > position, 1, 0))
            silent *= 1 - positive * regulator.active
        allowed = blocked * where(positives > 0, 1 - silent, 1)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.active', at='edge'),
                update=draw('retained', 'bernoulli', p=s.p) * allowed,
                label=self.phase,
            ),
        ]


class PercolationInteraction(Interaction):
    """Activity of every node in its phase.

    The activity is 1 in the giant component of the active links and 0 outside it.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        nodes:
            The path of the group on the nodes, whose activity the interaction sets.

        links:
            The path of the group on the edges, whose activity selects the links of the components.

        phase:
            The phase of the step the interaction runs in, or `''` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        links: Role,
        phase: str = '',
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.links = links
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the membership of the giant component of the active links.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        giant = components(context.get_value(f'{self.links}.active'), kind='giant')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(f'{self.nodes}.active'), update=giant, label=self.phase),
        ]


class SpatialTriadicPercolationSystem(BaseSystem):
    """Spatial triadic percolation.

    Nearby signed regulators make the giant component form moving patterns.

    The nodes lie uniformly on a square torus of side `side` with `density` nodes per unit area, and two nodes at the
    distance `d` are linked with probability `c exp(-d / structural_range)`, a Waxman network, Eq. 1 of Millán et al.
    A node regulates a link positively with probability `positive exp(-d / regulatory_range)` and negatively with
    probability `negative exp(-d / regulatory_range)`, never both, from its distance `d` to the midpoint of the link,
    Eq. 2. Every step of the paper runs in two phases. In the phase `regulation` a link is active with probability `p`
    when none of its negative regulators is active and one of its positive regulators is, or, for the rare link
    without positive regulators, when none of its negative regulators is active. In the phase `percolation` a node is
    active when it belongs to the giant component of the active links. All nodes and links start active.

    The regulation is local, so the giant component forms clusters, stripes, and octopus-like patterns that move, and
    its size keeps changing instead of settling. At `p = 0.8` with `positive = negative` the patterns blink: a pattern
    deactivates the links it regulates negatively and the next step activates the region around it, so the active nodes
    of consecutive steps are anti-correlated. For long ranges the model becomes the triadic percolation of Erdős-Rényi
    networks with many regulators per link. The system has the activities `nodes.active` and `links.active`, and
    `links.negatives` and `links.positives`, the numbers of negative and positive regulators of every link, on a network
    whose nodes hold their positions.

    Args:
        side:
            The side of the square torus.

        density:
            The number of nodes per unit area.

        c:
            The prefactor of the probability of a structural link.

        positive:
            The prefactor of the probability of a positive regulation.

        negative:
            The prefactor of the probability of a negative regulation.

        structural_range:
            The typical length of the structural links, `d0`.

        regulatory_range:
            The typical length of the regulations, `dr`.

        p:
            The probability that a link the regulation allows is active.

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
        - Millán, Sun, Torres, and Bianconi 2023
        - Waxman 1988
    """

    _topics = ('network', 'hypergraph', 'percolation', 'triadic interactions', 'spatial network', 'pattern formation')

    def __init__(
        self,
        *,
        side: float = 4.0,
        density: float = 100.0,
        c: float = 0.4,
        positive: float = 0.2,
        negative: float = 0.2,
        structural_range: float = 0.25,
        regulatory_range: float = 0.25,
        p: float = 0.8,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('giant', group='nodes', variable='active'),),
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
        self.side = side
        self.density = density
        self.c = c
        self.positive = positive
        self.negative = negative
        self.structural_range = structural_range
        self.regulatory_range = regulatory_range
        self.p = p

    @staticmethod
    def _get_torus_distances(first: np.ndarray, second: np.ndarray, side: float) -> np.ndarray:
        """Return the distances on a square torus between two arrays of points.

        Every point of the first array is paired with every point of the second.
        """
        offsets = np.abs(first[:, None, :] - second[None, :, :])
        offsets = np.minimum(offsets, side - offsets)
        return np.hypot(offsets[..., 0], offsets[..., 1])

    @staticmethod
    def _get_waxman_torus(n_nodes: int, side: float, c: float, scale: float, rng: np.random.Generator) -> nx.Graph:
        """Return nodes placed uniformly on a square torus.

        Each pair is linked with probability `c exp(-d / scale)`.
        """
        positions = rng.uniform(0.0, side, size=(n_nodes, 2))
        graph = nx.Graph()
        graph.add_nodes_from((node, {'pos': tuple(positions[node])}) for node in range(n_nodes))
        for start in range(0, n_nodes, CHUNK):
            rows = np.arange(start, min(start + CHUNK, n_nodes))
            distances = SpatialTriadicPercolationSystem._get_torus_distances(positions[rows], positions, side)
            linked = (rng.uniform(size=distances.shape) < c * np.exp(-distances / scale)) & (
                np.arange(n_nodes)[None, :] > rows[:, None]
            )
            graph.add_edges_from((int(rows[row]), int(other)) for row, other in zip(*np.nonzero(linked), strict=True))
        return graph

    @staticmethod
    def _get_spatial_regulators(
        graph: nx.Graph,
        side: float,
        chances: tuple[float, float],
        scale: float,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
        """Return a hyperedge of every link with its regulators, padded to one size.

        The negative regulators come first and then the positive ones.

        A node regulates a link positively with probability `c+ exp(-d / scale)` and negatively with probability `c-
        exp(-d / scale)`, never both, from its distance `d` to the midpoint of the link on the torus. Every hyperedge is
        padded with the first end of its link up to the size of the largest one.
        """
        positive, negative = chances
        positions = np.asarray([graph.nodes[node]['pos'] for node in graph.nodes], dtype=float)
        ends = np.asarray(list(graph.edges), dtype=np.intp).reshape(-1, 2)
        steps = positions[ends[:, 1]] - positions[ends[:, 0]]
        midpoints = (positions[ends[:, 0]] + (steps - side * np.round(steps / side)) / 2) % side
        regulators: list[tuple[int, ...]] = []
        negatives, positives = [], []
        for start in range(0, len(ends), CHUNK):
            decay = np.exp(
                -SpatialTriadicPercolationSystem._get_torus_distances(midpoints[start : start + CHUNK], positions, side)
                / scale,
            )
            draws = rng.uniform(size=decay.shape)
            for row, (chance, drawn) in enumerate(zip(decay, draws, strict=True)):
                against = np.flatnonzero((drawn >= positive * chance) & (drawn < (positive + negative) * chance))
                towards = np.flatnonzero(drawn < positive * chance)
                regulators.append((*ends[start + row].tolist(), *against.tolist(), *towards.tolist()))
                negatives.append(against.size)
                positives.append(towards.size)
        width = max((len(item) for item in regulators), default=2)
        hyperedges = [item + (item[0],) * (width - len(item)) for item in regulators]
        return hyperedges, np.asarray(negatives), np.asarray(positives)

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        rng = check_random_state(self.random_state)
        graph = self._get_waxman_torus(
            round(self.density * self.side**2),
            self.side,
            self.c,
            self.structural_range,
            rng,
        )
        hyperedges, negatives, positives = self._get_spatial_regulators(
            graph,
            self.side,
            (self.positive, self.negative),
            self.regulatory_range,
            rng,
        )
        space = NetworkSpace(graph, hyperedges=hyperedges)
        nodes = PercolatingNodeElement('nodes', space=space)
        links = SignedLinkElement('links', negatives=negatives, positives=positives, space=space)
        interactions = [
            SignedRegulationInteraction('regulation', group='nodes', p=self.p, phase='regulation'),
            PercolationInteraction('percolation', nodes='nodes', links='links', phase='percolation'),
        ]
        return System(
            self.label,
            components=[nodes, links, *interactions],
            solver=IterationSolver(
                phases={'regulation': {'laws': ['regulation']}, 'percolation': {'laws': ['percolation']}},
            ),
        )


SYSTEM = 'spatial_triadic_percolation'

system = SpatialTriadicPercolationSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])
active = trajectory.get_values('nodes.active').astype(float)
positions = system.prepare().system_.components[0].space.prepare().positions_

# %%
# Size of the giant component
# ---------------------------
# The share of nodes in the giant component should keep changing, alternating between larger and smaller values as
# the patterns blink.

fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(active.mean(axis=1), 'o-', markersize=3)
axis.set_xlabel('time step of Millán et al.')
axis.set_ylabel('share of nodes in the giant component')
axis.set_title('The giant component does not settle')
fig.tight_layout()
plt.show()

# %%
# Patterns
# --------
# The giant component of consecutive steps should cover complementary regions of the torus, a blinking pattern.

fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for axis, step in zip(axes, (60, 61, 62, 63), strict=True):
    axis.scatter(*positions.T, c=active[step], s=4, cmap='viridis', vmin=0, vmax=1)
    axis.set_title(f'step {step}')
    axis.set_aspect('equal')
    axis.set_xticks([])
    axis.set_yticks([])
fig.suptitle('Active nodes, the giant component, in yellow')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and links follow their signed regulators on both backends,
# and the giant component blinks locally in space.

BACKENDS = [NumpyBackend(), NumbaBackend()]


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Return the Pearson correlation of two activity vectors, or NaN when one of them is constant."""
    first, second = first - first.mean(), second - second.mean()
    scale = np.sqrt((first**2).sum() * (second**2).sum())
    return float((first * second).sum() / scale) if scale > 0 else np.nan


check_system(SpatialTriadicPercolationSystem(random_state=0))

# Check that every hyperedge starts with its link and holds as many regulators as the link counts.
system = SpatialTriadicPercolationSystem(side=1.5, random_state=1).prepare().system_
nodes, links = system.components[:2]
assert isinstance(nodes.space, NetworkSpace)
space = nodes.space.prepare()
counts = np.asarray(links.negatives) + np.asarray(links.positives)
assert [hyperedge[:2] for hyperedge in space.hyperedges_] == list(nodes.space.graph.edges)
assert len({len(hyperedge) for hyperedge in space.hyperedges_}) == 1
assert len(space.hyperedges_[0]) == 2 + counts.max()
np.testing.assert_allclose(np.mean(counts), 2 * np.pi * 100 * 0.4 * 0.25**2, rtol=0.15, atol=0.0)

# Check that a link is active when no negative and some positive regulator is active, on both backends.
for backend in BACKENDS:
    system = SpatialTriadicPercolationSystem(side=1.0, p=1.0, backend=backend, random_state=0).prepare()
    nodes, links = system.system_.components[:2]
    space = nodes.space.prepare()
    trajectory = system.simulate(horizon=2)
    before, after = trajectory.get_values('nodes.active')[1], trajectory.get_values('links.active')[2]
    negatives, positives = (np.asarray(getattr(links, name), dtype=int) for name in ('negatives', 'positives'))
    expected = [
        not before[list(hyperedge[2 : 2 + negative])].any()
        and (positive == 0 or before[list(hyperedge[2 + negative : 2 + negative + positive])].any())
        for hyperedge, negative, positive in zip(space.hyperedges_, negatives, positives, strict=True)
    ]
    assert after.astype(bool).tolist() == expected

# Check that the giant component keeps changing, blinks between steps, and is local in space.
system = SpatialTriadicPercolationSystem(side=4.0, random_state=0).prepare().system_
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=80)
active = trajectory.get_values('nodes.active').astype(float)[20:]
space = system.components[0].space.prepare()
offsets = np.abs(space.positions_[:, None, :] - space.positions_[None, :, :])
distances = np.hypot(*np.moveaxis(np.minimum(offsets, 4.0 - offsets), -1, 0))
near = (distances < 0.25) & (distances > 0)
near = near / np.maximum(near.sum(axis=1, keepdims=True), 1)
assert active.mean(axis=1).std() > 0.1
assert np.nanmean([_correlation(active[step], active[step + 1]) for step in range(len(active) - 1)]) < -0.2
assert np.nanmean([_correlation(active[step], active[step + 2]) for step in range(len(active) - 2)]) > 0.2
assert np.nanmean([_correlation(values, near @ values) for values in active]) > 0.5
