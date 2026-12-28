"""
# Growing simplicial complex

The complex starts as one triangle, and every step a node joins and forms a triangle with the ends of an edge drawn
uniformly. A node gains triangles in proportion to its degree, so hubs emerge and the degrees follow the power law of
preferential attachment.
"""

# %%
# The complex grows for 300 steps, logged every second step. The graph view places the nodes with its force layout and
# colors them by degree.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.mathematics.networks import VertexElement
from skcomplex.analysis import distribution, fit_law
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, hyperedge, neighbors
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class SimplexElement(Element):
    """Triangle of a growing simplicial complex, with its age in steps.

    Args:
        label:
            The label of the triangle or the group on the triangles.

        age:
            The number of steps since the triangle joined.

        space:
            The network whose hyperedges hold one triangle each, or `None` for one triangle.

    Attributes:
        default_visual_:
            How the triangle is drawn by default, the `_visual` of its class.
    """

    def __init__(
        self,
        label: str,
        *,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space, on='hyperedges' if space is not None else None)
        self.age = age


class SimplexAgeingInteraction(Interaction):
    """Ageing of every triangle of a simplicial complex by one per step.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group on the triangles.
    """

    def __init__(self, label: str, *, target: Role = 'triangles') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the ageing of every triangle.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        triangles = context.get_value(self.target)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=triangles.age, update=triangles.age + 1)]


class GrowingSimplicialComplexSystem(BaseSystem):
    """A simplicial complex that grows by gluing one triangle per step along an edge.

    The edge is drawn uniformly.

    The complex starts as one triangle, and every step one node joins and forms a triangle with the ends of an edge
    drawn uniformly, adding two edges, as the network geometry with flavor `s = 0` of Bianconi and Rahmede in two
    dimensions. A node gains triangles in proportion to its degree, so the degrees follow the power law `P(k) ~ k^-3` of
    preferential attachment, and every triangle ages by one per step. The system has the groups `nodes`, `links`, and
    `triangles`, and the arrival `growth`.

    Args:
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
        - Bianconi and Rahmede 2016
        - Majhi et al. 2022
    """

    _topics = ('simplicial complex', 'hypergraph', 'growth', 'network geometry', 'scale-free')

    def __init__(
        self,
        *,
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

    @staticmethod
    def _get_bookkeeping() -> list[Interaction]:
        """Return the updates that age every node and read its degree from the edges.

        The updates run at the start of a step.
        """
        return [
            Interaction(
                'ageing',
                laws=lambda s: [DynamicLaw(target=s.get_value('nodes.age'), increment=s.get_value('nodes.age') + 1)],
            ),
            Interaction(
                'degree',
                laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
            ),
        ]

    def _build_system(self) -> System:
        """Return a simplicial complex that grows by gluing one triangle per step along an edge."""
        space = NetworkSpace(nx.complete_graph(3), hyperedges=[[0, 1, 2]])
        nodes = VertexElement('nodes', age=1.0, space=space)
        links = Element('links', space=space.get_cells('edges'))
        triangles = SimplexElement('triangles', space=space)
        growth = Interaction(
            'growth',
            roles={'created': 'nodes'},
            space=space.get_cells('pairs'),
            laws=lambda s: [
                DynamicLaw(
                    jumps={
                        'glue': {
                            'probability': 1,
                            'change': {
                                hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=3): 1,
                                edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
                            },
                            'reset': {s.get_value('nodes.age', at='created'): 0},
                        },
                    },
                ),
            ],
        )
        ageing = SimplexAgeingInteraction('triangle_ageing')
        return System(
            self.label,
            components=[nodes, links, triangles, growth, ageing, *self._get_bookkeeping()],
            space=space,
        )


SYSTEM = 'growing_simplicial_complex'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = (
    GrowingSimplicialComplexSystem(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(151) * 2.0, observers=[observer])
)

# %%
# Degree tail
# -----------
# The degrees should follow `P(k) ~ k^-3`, so the share of nodes of degree at least `k` should fall as `k^-2`.

run = GrowingSimplicialComplexSystem(random_state=0).prepare().simulate(horizon=np.arange(2) * 3000.0)
snapshot = run.get_network(-1)
degrees = np.bincount(np.concatenate([snapshot.sources, snapshot.targets]))
ccdf = distribution(degrees, kind='ccdf')
values, shares = ccdf.support, ccdf.survival
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(values, shares, 'o', markersize=3, label='simulation')
ax.loglog(values, shares[0] * (values / values[0]) ** -2.0, '--', color='black', label='k^-2')
ax.set_xlabel('degree k')
ax.set_ylabel('P(K >= k)')
ax.set_title('Attaching triangles along edges grows hubs')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and triangles glued one per step give a degree tail exponent
# near 3, on both backends.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


def _final_graph(system, until, seed=0):
    """Return the graph of the last frame of a run of a network whose topology changes."""
    trajectory = _run(system, until, dt=max(1, until // 10), random_state=seed)
    return trajectory.get_network(-1).get_graph(), trajectory


check_system(GrowingSimplicialComplexSystem(random_state=0))

# Check that 50 steps from one triangle give 51 triangles along edges, each with its age in steps.
for backend in [NumpyBackend(), NumbaBackend()]:
    trajectory = GrowingSimplicialComplexSystem(backend=backend, random_state=0).prepare().simulate(horizon=50)
    network = trajectory.get_network(-1)
    graph = network.get_graph()
    assert network.hyperedges.shape == (51, 3)
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (53, 3 + 2 * 50)
    assert set(range(3, 53)) <= set(network.hyperedges.ravel().tolist())
    assert all(graph.has_edge(*pair) for row in network.hyperedges for pair in itertools.combinations(row, 2))
    ages = np.asarray(trajectory.get_values('triangles.age')[-1])
    assert sorted(ages[~np.isnan(ages)].tolist()) == list(range(51))

# Check that gluing triangles along uniform edges gives a degree tail exponent near 3.
graph, _ = _final_graph(GrowingSimplicialComplexSystem(), 2000)
assert graph.number_of_edges() == 3 + 2 * 2000
degrees = np.array([degree for _, degree in graph.degree])
fit = fit_law(degrees, kind_params={'minimum': 8, 'discrete': True, 'n_resamples': 0})
assert abs(fit.exponent - 3) < 0.4

# Check that the system holds groups on the nodes, the edges, and the triangles of its network.
system = GrowingSimplicialComplexSystem().prepare().system_
nodes, links, triangles = system.components[:3]
assert (nodes.on, links.space.kind, triangles.on) == (None, 'edges', 'hyperedges')
assert nodes.space is links.space.space is triangles.space is system.space
