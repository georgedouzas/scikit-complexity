"""
# Simplicial contagion

A susceptible node catches an infection from every infected neighbour, and also from every filled triangle whose two
other members are infected. The triangles reinforce the infection where it is already common, so above a strength of
the triangles the epidemic either dies out or settles at a high prevalence, depending on how many nodes it starts from.
"""

# %%
# Two hundred nodes form a random simplicial complex with 20 links and 6 triangles per node on average. The rescaled
# infectivity of the links, 0.75, lies below the epidemic threshold 1 of a network without triangles, and that of the
# triangles is 3. The run starts from 40% infected nodes, and the default blueprint shows the prevalence settling near
# the endemic value.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
import xgi
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

PAIR = 2
TRIANGLE = 3


class InfectiveElement(Element):
    """Nodes of a contagion, susceptible at 0 and infected at 1.

    They recover at a rate, by a `RecoveryInteraction`.

    Args:
        label:
            The label of the node or the group.

        infected:
            The initial state, 0 or 1, one per node or shared.

        space:
            The network with one node per site, or `None` for one node.
    """

    _visual = ('sites', {'states': ['infected'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        infected: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.infected = infected


class RecoveryInteraction(Interaction):
    """Recovery of an infected node at the rate `recovery`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of nodes.

        recovery:
            The rate at which an infected node recovers.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        recovery: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.recovery = recovery

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the recovery of an infected node as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        node = context.get_value(self.target)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('recovery') * where(node.infected == 1, 1, 0),
                        'change': {node.infected: -1},
                    },
                },
            ),
        ]


class SimplicialInfectionInteraction(Interaction):
    """Infection of a susceptible node by the other members of a link or a triangle.

    The triangle is filled, and the infection needs all of them infected. A susceptible node of a link is infected at
    rate `beta` when its neighbour is infected, and a susceptible node of a triangle at rate `beta_triangle` when both
    other members are infected. The laws run once for every link and triangle of the network.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        beta:
            The rate of infection through a link.

        beta_triangle:
            The rate of infection through a triangle.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='hyperedges')`.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        beta_triangle: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.beta = beta
        self.beta_triangle = beta_triangle

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='hyperedges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the infection of the focal node, when every other member of its link or triangle is infected.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        infected = context.get_value(f'{self.group}.infected', at='member')
        rate = (
            context.get_value('beta')
            if len(context.get_value(self.group, at='others')) + 1 == PAIR
            else context.get_value('beta_triangle')
        )
        exposed = math.prod(
            (other.infected for other in context.get_value(self.group, at='others')),
            start=where(infected == 0, 1, 0),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(jumps={'jump': {'frequency': rate * exposed, 'change': {infected: 1}}}),
        ]


class SimplicialContagionSystem(BaseSystem):
    """The simplicial contagion of Iacopini et al.

    It is an SIS process on the links and triangles of a complex. A random simplicial complex joins every pair of nodes
    with probability `p1` and fills every triple with probability `p2`, chosen so that a node has `mean_degree` links
    and `mean_triangles` triangles on average. A susceptible node is infected at rate
    `beta = infectivity * recovery / <k>` by every infected neighbour, and at rate
    `beta_triangle = triangle_infectivity * recovery / <k_triangle>` by every triangle whose two other members are
    infected, and an infected node recovers at rate `recovery`. The mean-field prevalence follows
    `rho' = -rho + infectivity rho (1 - rho) + triangle_infectivity rho^2 (1 - rho)` in units of the recovery time. For
    `triangle_infectivity > 1` and infectivities below the epidemic threshold 1, an endemic state coexists with the
    healthy one, so the epidemic dies out from a small seed and persists from a large one.

    The system has the states `nodes.infected` and the prevalence `prevalence`.

    Args:
        n_nodes:
            The number of nodes.

        infectivity:
            The rescaled rate of infection through links.

        triangle_infectivity:
            The rescaled rate of infection through triangles.

        mean_degree:
            The mean number of links of a node, which sets `p1` together with the sides of the triangles.

        mean_triangles:
            The mean number of triangles of a node, which sets `p2`.

        recovery:
            The rate of recovery.

        share:
            The share of infected nodes at the start.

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
        - Iacopini et al. 2019
        - Majhi et al. 2022
    """

    _topics = ('contagion', 'network', 'hypergraph', 'simplicial complex', 'bistability')
    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        n_nodes: int = 200,
        infectivity: float = 0.75,
        triangle_infectivity: float = 3.0,
        mean_degree: float = 20.0,
        mean_triangles: float = 6.0,
        recovery: float = 1.0,
        share: float = 0.4,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('prevalence', group='nodes', variable='infected'),),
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
        self.infectivity = infectivity
        self.triangle_infectivity = triangle_infectivity
        self.mean_degree = mean_degree
        self.mean_triangles = mean_triangles
        self.recovery = recovery
        self.share = share

    @staticmethod
    def _get_simplicial_complex(
        n_nodes: int,
        links: float,
        triangles: float,
        rng: np.random.Generator,
    ) -> tuple[nx.Graph, list[tuple]]:
        """Return a random simplicial complex.

        It holds random links, and random filled triangles whose sides join the links.
        """
        simplices = xgi.random_simplicial_complex(n_nodes, [links, triangles], seed=rng)
        members = [tuple(sorted(edge)) for edge in simplices.edges.members(dtype=list)]
        graph = nx.Graph()
        graph.add_nodes_from(range(n_nodes))
        graph.add_edges_from(edge for edge in members if len(edge) == PAIR)
        return graph, [*graph.edges, *(edge for edge in members if len(edge) == TRIANGLE)]

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        pairs = math.comb(self.n_nodes - 1, PAIR - 1)
        triples = math.comb(self.n_nodes - 1, TRIANGLE - 1)
        triangles = min(self.mean_triangles / triples, 1.0)
        links = min(max(self.mean_degree - 2 * self.mean_triangles, 0.0) / pairs, 1.0)
        structure, rng = check_random_state(self.random_state).spawn(2)
        graph, hyperedges = self._get_simplicial_complex(self.n_nodes, links, triangles, structure)
        sizes = [len(members) for members in hyperedges]
        degree = max(PAIR * sizes.count(PAIR) / self.n_nodes, 1.0)
        shared = max(TRIANGLE * sizes.count(TRIANGLE) / self.n_nodes, 1.0)
        infected = (rng.permutation(self.n_nodes) < round(self.share * self.n_nodes)).astype(float)
        nodes = InfectiveElement(
            'nodes',
            infected=infected,
            space=NetworkSpace(graph, hyperedges=hyperedges),
        )
        infection = SimplicialInfectionInteraction(
            'infection',
            group='nodes',
            beta=self.infectivity * self.recovery / degree,
            beta_triangle=self.triangle_infectivity * self.recovery / shared,
        )
        return System(
            self.label,
            components=[nodes, RecoveryInteraction('recovery', target='nodes', recovery=self.recovery), infection],
        )


SYSTEM = 'simplicial_contagion'

system = SimplicialContagionSystem(share=0.4, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(61) * 0.5)

# %%
# Two stable prevalences
# ----------------------
# In the mean-field limit the prevalence follows `rho' = -rho + l rho (1 - rho) + l_T rho^2 (1 - rho)`, with the
# infectivities `l` of the links and `l_T` of the triangles. For `l_T = 3` its endemic branch exists from `l ~ 0.46`,
# below the threshold 1 where the healthy state loses stability, so the outcome depends on the initial share of
# infected nodes. Runs from 2% and from 40% infected nodes trace the two branches.


def prevalence(infectivity, share):
    """Return the mean share of infected nodes over the last ten time units of a run."""
    run = (
        SimplicialContagionSystem(infectivity=infectivity, share=share, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(61) * 0.5)
    )
    infected = run.get_values('nodes.infected')
    return infected.reshape(len(infected), -1).mean(axis=1)[-20:].mean()


infectivities = np.linspace(0.3, 1.2, 7)
fig, ax = plt.subplots(figsize=(6, 4.5))
for share in (0.02, 0.4):
    ax.plot(infectivities, [prevalence(item, share) for item in infectivities], 'o', label=f'from {share:.0%} infected')
grid = np.linspace(0.3, 1.2, 200)
roots = [np.roots([-3.0, 3.0 - item, item - 1.0]) for item in grid]
for sign in (1, -1):
    branch = [np.max(root.real) if sign == 1 else np.min(root.real) for root in roots]
    real = [abs(root.imag).max() < 1e-9 for root in roots]
    shown = np.where(real & (np.asarray(branch) > 0), branch, np.nan)
    ax.plot(grid, shown, '-' if sign == 1 else ':', color='black')
ax.set_xlabel('link infectivity l')
ax.set_ylabel('prevalence')
ax.set_title('Triangles make the epidemic bistable')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must. The epidemic dies out from a small seed and stays endemic from
# a large one at the same rates, and without triangles and below the threshold of the links it dies out.


def _configured(system: BaseSystem, **settings: object) -> BaseSystem:
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted and value is not None and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _horizon(until: float, dt: float | None = None) -> float | npt.NDArray[np.float64]:
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system: BaseSystem, until: float, *, dt: float | None = None) -> TrajectoryResult:
    """Return the trajectory of a system prepared and run with a fixed random state."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _prevalence(share: float) -> npt.NDArray[np.float64]:
    """Return the share of infected nodes at every frame of a run from an initial share."""
    infected = _run(SimplicialContagionSystem(share=share, random_state=0), 30.0, dt=0.5).get_values('nodes.infected')
    return infected.reshape(len(infected), -1).mean(axis=1)


check_system(SimplicialContagionSystem(share=0.4, random_state=0))
assert _prevalence(0.02)[-1] == 0
assert _prevalence(0.4)[-10:].mean() > 0.3
links_only = SimplicialContagionSystem(
    n_nodes=100,
    mean_degree=6.0,
    mean_triangles=0.0,
    infectivity=0.5,
    share=0.5,
    random_state=1,
)
assert _run(links_only.prepare().system_, 30.0, dt=0.5).get_values('nodes.infected')[-1].sum() == 0
