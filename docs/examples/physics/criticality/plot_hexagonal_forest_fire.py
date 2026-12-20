"""
# Forest fire on hexagonal lattices and graphs

Trees grow slowly on the hexagonal cells of a triangular lattice and rare lightning sets them on fire. Fire spreads to
the six neighbours of a burning cell, so fronts move as hexagons, and the forest settles into a state with fires of
every size. The view shows the cells colored by cover, empty, tree, or burning, at the end of the run.
"""

# %%
# The example builds `HexagonalForestFireSystem` on a periodic 80 x 80 triangular lattice with half of the cells
# forested. The observer saves every second step with the default blueprint, whose primary view shows the cells.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system
from shared.physics.criticality import FireInteraction, ForestElement
from skcomplex.core.analysis import distribution
from skcomplex.core.components.spaces import LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

SITE_NEIGHBORHOODS: dict[str, Neighborhood] = {
    'triangular': Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True}),
    'graph': Neighborhood('adjacency', {'center': True}),
}


class HexagonalForestFireSystem(BaseSystem):
    """The Drossel-Schwabl forest fire on a hexagonal lattice or on a graph.

    The hexagonal cells form a triangular lattice, and on a graph the sites are its nodes.

    Every site of the periodic triangular lattice has six neighbours, and every node of a graph has the neighbours along
    its edges. Slow growth and rare lightning give fires of every size. Every fire is recorded as a `fire` event, the
    burning sites connected in space and time along the neighbours of the cells or the edges of the graph, whose size
    is the number of trees that burn. The system has the covers `forest.cover`.

    Args:
        shape:
            The number of rows and columns of the triangular lattice, unused on a graph.

        graph:
            The graph whose nodes are the sites, or `None` for the triangular lattice.

        growth:
            The probability that a tree grows on an empty site per step.

        lightning:
            The probability that lightning strikes a tree per step.

        density:
            The initial fraction of sites with a tree.

        cover:
            The initial cover of every site, 0 for empty, 1 for a tree, and 2 for burning, in lattice shape or node
            order, or `None` for random trees at the given density.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial forest.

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

    References:
        - Drossel and Schwabl 1992
        - Argun et al. 2021
    """

    _topics = ('lattice', 'network', 'fire', 'stochastic', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (80, 80),
        graph: nx.Graph | None = None,
        growth: float = 0.02,
        lightning: float = 1e-05,
        density: float = 0.5,
        cover: Sequence[float] | None = None,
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
        self.shape = shape
        self.graph = graph
        self.growth = growth
        self.lightning = lightning
        self.density = density
        self.cover = cover

    def _build_system(self) -> System:
        """Return the forest fire on the cells of a triangular lattice or on the nodes of a graph."""
        space = (
            LatticeSpace(tuple(self.shape), geometry='triangular') if self.graph is None else NetworkSpace(self.graph)
        ).prepare()
        size = int(space.size_ or 0)
        initial = (
            (check_random_state(self.random_state).random(size) < self.density).astype(float)
            if self.cover is None
            else np.ravel(np.asarray(self.cover, dtype=float))
        )
        forest = ForestElement('forest', cover=initial, space=space)
        fire = FireInteraction(
            'fire',
            target='forest',
            growth=self.growth,
            lightning=self.lightning,
            neighborhood=SITE_NEIGHBORHOODS['triangular' if self.graph is None else 'graph'],
        )
        return System(self.label, elements=[forest], interactions=[fire])


SYSTEM = 'hexagonal_forest_fire'

system = HexagonalForestFireSystem(shape=(80, 80), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 2, observers=[observer])

# %%
# Fire activity and fronts on a graph
# -----------------------------------
# Once the forest has reached its steady density, the trees grow back as fast as fires burn them, and the number of
# burning cells per step on a 64 x 64 lattice should spread over decades, from single cells to fronts that sweep the
# lattice. On a graph, fire moves along edges, so on a fully forested Watts-Strogatz graph without growth a fire lit
# at one node should burn, at every step, exactly the nodes at that graph distance from it.

steady = HexagonalForestFireSystem(shape=(64, 64), random_state=1).prepare().simulate(horizon=np.arange(5001.0))
burning = (steady.get_values('forest.cover')[1000:] == 2).sum(axis=1)
histogram = distribution(burning[burning > 0], kind='histogram', kind_params={'bins': 15, 'log': True})
bins, density = histogram.edges, histogram.density
centers = np.sqrt(bins[1:] * bins[:-1])

graph = nx.connected_watts_strogatz_graph(500, 4, 0.1, seed=0)
start = np.ones(500)
start[0] = 2
spread = (
    HexagonalForestFireSystem(graph=graph, growth=0.0, lightning=0.0, cover=start)
    .prepare()
    .simulate(horizon=np.arange(16.0))
)
front = (spread.get_values('forest.cover') == 2).sum(axis=1)
distances = np.bincount(list(nx.single_source_shortest_path_length(graph, 0).values()), minlength=len(front))

fig, (fires, fronts) = plt.subplots(1, 2, figsize=(10, 4))
shown = density > 0
fires.loglog(centers[shown], density[shown], 'o')
fires.set_xlabel('burning cells in one step')
fires.set_ylabel('density')
fires.set_title('Fire activity spreads over decades')
fronts.bar(np.arange(len(front)), distances[: len(front)], color='lightgray', label='nodes at distance t')
fronts.plot(np.arange(len(front)), front, 'o', color='firebrick', label='burning nodes at step t')
fronts.set_xlabel('step t')
fronts.set_ylabel('nodes')
fronts.set_title('Fire on a graph moves one edge per step')
fronts.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a fire on a forested Watts-Strogatz graph reaches
# every node at the step of its graph distance.

check_system(HexagonalForestFireSystem(shape=(80, 80), random_state=0))
graph = nx.connected_watts_strogatz_graph(500, 4, 0.1, seed=0)
cover = np.ones(500)
cover[0] = 2
burning = HexagonalForestFireSystem(graph=graph, growth=0.0, lightning=0.0, cover=cover, random_state=0)
covers = burning.prepare().simulate(horizon=np.arange(41.0)).get_values('forest.cover')
distances = nx.single_source_shortest_path_length(graph, 0)
assert (covers == 2).any(axis=0).all()
assert np.array_equal(np.argmax(covers == 2, axis=0), [distances[node] for node in graph.nodes])
