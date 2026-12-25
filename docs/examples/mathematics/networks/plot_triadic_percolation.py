"""
# Triadic percolation

Every link of a random network has a regulating node that switches it on or off. A negative regulator lets its link
be active only while the regulator lies outside the giant component. A large giant component therefore turns its
links off, the network falls apart, and the regulators turn the links on again. Above the percolation point the giant
component alternates between a large and a small size, a cycle of period two.
"""

# %%
# The network is an Erdős-Rényi graph of 1000 nodes with mean degree 4, and every regulator is negative. A link the
# regulation allows is active with probability `p = 0.5`. Every step of the simulation is a time step of Millán et al.
# in two phases: the links follow their regulators, and then the nodes take the giant component of the active links.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system
from shared.mathematics.networks import RegulatedNodeElement
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import components, draw, where
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state


class RegulatedLinkElement(Element):
    """Link of a network with triadic regulation.

    The link has its activity and the sign of its regulating node.

    Args:
        label:
            The label of the link group.

        active:
            1 when the link is active, and 0 otherwise.

        sign:
            1 when the regulating node lets the link be active while the node is active, and -1 when it lets it be
            active while the node is inactive.

        space:
            The network whose links hold one member each, or `None` for one link.
    """

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        sign: Annotated[object, FiniteEnumeratedSet([-1, 1])] = 1,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space, on='edges' if space is not None else None)
        self.active = active
        self.sign = sign


class GiantComponentInteraction(Interaction):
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

    _law_classes = (UpdateLaw,)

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
        giant = components(context.links.active, kind='giant')
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.nodes.active, update=giant, label=self.phase)]


class TriadicRegulationInteraction(Interaction):
    """Regulation of every link by a third node.

    The node lets the link be active with probability `p` in its phase.

    Every hyperedge `(i, j, r)` holds the two ends of the link `(i, j)` and its regulating node `r`. In every step the
    link becomes active with probability `p` when a positive regulator is active or a negative regulator is inactive,
    and inactive otherwise. The laws run once for every hyperedge and change the link on the edge `(i, j)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group on the nodes, whose activity the regulators read.

        along:
            `'hyperedges'`, the hyperedges of the network the regulation runs along.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        p:
            The probability that a link the regulation allows is active.

        phase:
            The phase of the step the regulation runs in, or `''` for the default phase.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role = 'nodes',
        along: str | None = 'hyperedges',
        along_params: dict[str, object] | None = None,
        p: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        phase: str = '',
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.p = p
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activity of the link from its regulating node, the third member of the hyperedge.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        regulator = s.others[1].active
        allowed = where(s.edge.sign > 0, regulator, 1 - regulator)
        retained = draw('retained', 'bernoulli', p=s.p) * allowed
        self.laws_: list[BaseTerm] = [DynamicLaw(target=s.edge.active, update=retained, label=self.phase)]


class TriadicPercolationSystem(BaseSystem):
    """Triadic percolation.

    Regulating nodes switch links on and off from the giant component.

    Every link of an Erdős-Rényi graph has one regulating node, drawn at random among the other nodes, which is
    negative with probability `negative` and positive otherwise. The link and its regulator form a hyperedge of size
    three. Every step is a time step of Millán et al. in two phases. In the phase `regulation` every link is active
    with probability `p` when its positive regulator is active or its negative regulator is inactive, and inactive
    otherwise. In the phase `percolation` a node is active when it belongs to the giant component of the links the
    regulation of the same step left active. All nodes and links start active.

    With the fraction `R` of nodes in the giant component, the links are active with probability `p_L = p ((1 -
    negative) R + negative (1 - R))`, and `R` follows the map `R' = S(c p_L)`, where `S(m)` solves `S = 1 - exp(-m S)`
    for the mean degree `c`. With negative regulators alone the map decreases, so above the percolation point `p = 1 /
    c` its fixed point is unstable and `R` alternates between a large and a small giant component, a cycle of period
    two. Below it the giant component vanishes. The system has the activities `nodes.active` and `links.active` and the
    signs `links.sign`.

    Args:
        n_nodes:
            The number of nodes.

        mean_degree:
            The mean degree of the Erdős-Rényi graph.

        p:
            The probability that a link the regulation allows is active.

        negative:
            The probability that the regulator of a link is negative.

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
        - Sun et al. 2023
        - Millán, Sun, Torres, and Bianconi 2023
    """

    _topics = ('network', 'hypergraph', 'percolation', 'triadic interactions', 'period doubling')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        mean_degree: float = 4.0,
        p: float = 0.5,
        negative: float = 1.0,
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
        self.n_nodes = n_nodes
        self.mean_degree = mean_degree
        self.p = p
        self.negative = negative

    @staticmethod
    def _get_regulated_links(
        graph: nx.Graph,
        negative: float,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, int, int]], np.ndarray]:
        """Return a hyperedge of every link with a regulator drawn among the other nodes.

        The sign of every regulator is returned too.
        """
        size = graph.number_of_nodes()
        hyperedges = []
        for first, second in graph.edges:
            regulator = int(rng.integers(size - 2))
            for end in sorted((first, second)):
                regulator += int(regulator >= end)
            hyperedges.append((first, second, regulator))
        signs = np.where(rng.uniform(size=len(hyperedges)) < negative, -1, 1)
        return hyperedges, signs

    def _build_system(self) -> System:
        """Return triadic percolation, whose regulating nodes switch links from the giant component."""
        rng = check_random_state(self.random_state)
        graph = nx.gnp_random_graph(self.n_nodes, self.mean_degree / (self.n_nodes - 1), seed=rng)
        hyperedges, signs = self._get_regulated_links(graph, self.negative, rng)
        space = NetworkSpace(graph, hyperedges=hyperedges)
        nodes = RegulatedNodeElement('nodes', space=space)
        links = RegulatedLinkElement('links', sign=signs, space=space)
        interactions = [
            TriadicRegulationInteraction('regulation', among='nodes', p=self.p, phase='regulation'),
            GiantComponentInteraction('percolation', nodes='nodes', links='links', phase='percolation'),
        ]
        return System(
            self.label,
            elements=[nodes, links],
            interactions=interactions,
            solver=IterationSolver(
                phases={'regulation': {'laws': ['regulation']}, 'percolation': {'laws': ['percolation']}},
            ),
        )


SYSTEM = 'triadic_percolation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = TriadicPercolationSystem(random_state=0).prepare().simulate(horizon=np.arange(31), observers=[observer])


def giant_fraction(mean_degree):
    """Return the giant component of an Erdős-Rényi graph of a mean degree, the root of `S = 1 - exp(-c S)`."""
    if mean_degree <= 1:
        return 0.0
    return brentq(lambda size: size - 1 + np.exp(-mean_degree * size), 1e-9, 1.0)


def giant(p):
    """Return the fraction of nodes in the giant component after every time step of Millán et al."""
    run = TriadicPercolationSystem(p=p, random_state=0).prepare().simulate(horizon=40)
    return run.get_values('nodes.active').mean(axis=1)


# %%
# Time series
# -----------
# Below the percolation point `p = 1 / c = 0.25` the giant component should vanish. Above it, the giant component
# should alternate between the size of a random network whose links are active with probability `p`, and almost
# nothing.

fig, axis = plt.subplots(figsize=(6, 4))
for p in (0.15, 0.5, 0.9):
    axis.plot(giant(p)[:30], 'o-', markersize=3, label=f'p = {p}')
axis.set_xlabel('time step of Millán et al.')
axis.set_ylabel('fraction of nodes in the giant component')
axis.set_title('Negative regulation turns percolation into a cycle')
axis.legend()
fig.tight_layout()
plt.show()

# %%
# Orbit diagram
# -------------
# The late values of the giant component against `p` should split into two branches at `p = 0.25`. The upper branch
# should follow the giant component `S(c p)` of the links the regulation allows, and the lower branch should stay near
# zero, as the map `R' = S(c p (1 - R))` predicts.

probabilities = np.linspace(0.05, 1.0, 20)
fig, axis = plt.subplots(figsize=(6, 4))
for p in probabilities:
    late = giant(p)[20:]
    axis.plot(np.full(late.size, p), late, '.', color='tab:blue', markersize=3)
grid = np.linspace(0.05, 1.0, 200)
axis.plot(grid, [giant_fraction(4.0 * p) for p in grid], 'k:', label='S(c p)')
axis.axvline(0.25, color='gray', linestyle='--', label='p = 1 / c')
axis.set_xlabel('p')
axis.set_ylabel('late fraction of nodes in the giant component')
axis.set_title('Period two above the percolation point')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and negative regulation above `p = 1 / c` makes the giant
# component alternate with period two, and positive regulation settles.

BACKENDS = [NumpyBackend(), NumbaBackend()]


def _giant(system, backend, until):
    """Return the fraction of nodes in the giant component after every time step of Millán et al., one step each."""
    trajectory = system.set_params(backend=backend, random_state=0).prepare().simulate(horizon=until)
    return trajectory.get_values('nodes.active').mean(axis=1)


def _giant_fraction(mean_degree):
    """Return the giant component of an Erdős-Rényi graph of a mean degree, the root of `S = 1 - exp(-c S)`."""
    if mean_degree <= 1:
        return 0.0
    return brentq(lambda size: size - 1 + np.exp(-mean_degree * size), 1e-9, 1.0)


check_system(TriadicPercolationSystem(random_state=0))

# Check that every link forms one hyperedge with a third node and takes a negative sign at the given rate.
system = TriadicPercolationSystem(n_nodes=500, negative=0.3, random_state=1).prepare().system_
nodes, links = system.elements
space = nodes.space.prepare()
assert isinstance(nodes.space, NetworkSpace)
edges = list(nodes.space.graph.edges)
assert [hyperedge[:2] for hyperedge in space.hyperedges_] == edges
assert all(regulator not in ends for *ends, regulator in space.hyperedges_)
np.testing.assert_allclose(np.mean(np.asarray(links.sign) < 0), 0.3, rtol=0.0, atol=0.05)

# Check that negative regulation above `p = 1 / c` makes the giant component alternate with period two.
for backend in BACKENDS:
    giant = _giant(
        TriadicPercolationSystem(n_nodes=2000, mean_degree=4.0, p=0.5, random_state=0),
        backend,
        until=30,
    )[10:]
    high, low = (giant[::2], giant[1::2]) if giant[0] > giant[1] else (giant[1::2], giant[::2])
    assert np.ptp(high) < 0.1
    assert np.ptp(low) < 0.1
    np.testing.assert_allclose(high.mean(), _giant_fraction(4.0 * 0.5), rtol=0.0, atol=0.05)
    assert low.mean() < 0.05

# Check that negative regulation below `p = 1 / c` leaves no giant component and no cycle.
giant = _giant(
    TriadicPercolationSystem(n_nodes=2000, mean_degree=4.0, p=0.15, random_state=0),
    NumpyBackend(),
    until=30,
)[10:]
assert giant.max() < 0.05

# Check that positive regulation alone settles on the fixed point `R = S(c p R)` of its increasing map.
giant = _giant(
    TriadicPercolationSystem(n_nodes=2000, mean_degree=4.0, p=0.8, negative=0.0, random_state=0),
    NumpyBackend(),
    until=30,
)[10:]
fixed = brentq(lambda size: size - _giant_fraction(4.0 * 0.8 * size), 0.5, 1.0)
assert np.ptp(giant) < 0.1
np.testing.assert_allclose(giant.mean(), fixed, rtol=0.0, atol=0.05)
