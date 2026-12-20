"""
# Drossel-Schwabl forest fire

Trees grow slowly on empty sites, lightning strikes very rarely, and a burning tree sets its four neighbours on fire.
Growth fills the forest between fires and each strike burns a whole connected patch, so the forest settles into a
patchwork of stands of every age. The view shows the cells of a 200 x 200 lattice, empty,
tree, or burning, with fire fronts sweeping through the older, denser stands.
"""

# %%
# The example builds `ForestFireSystem` with growth probability `0.02` and lightning probability `1e-5`
# per step. The observer saves every second step with the default blueprint, whose primary view shows the cells.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system, expect_error
from shared.physics.criticality import FireInteraction, ForestElement
from skcomplex.core.analysis import distribution
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

FOREST_BOUNDARIES = ('periodic', 'fixed', 'reflecting')


class ForestFireSystem(BaseSystem):
    """The Drossel-Schwabl forest fire.

    Slow growth and rare lightning give fires of every size.

    Every fire is recorded as a `fire` event, the burning sites connected in space and time, with its size, the number
    of trees that burn, its duration, its area, and its profile, the burning sites of every step. Two fires that touch
    are one fire, the usual cluster of burning sites of a forest fire model, and a fire still burning when the run ends
    is left out. The system has the covers `forest.cover`.

    Args:
        shape:
            The number of rows and columns.

        boundary:
            The edges of the forest. `'periodic'` joins opposite edges, so a fire at one edge reaches the opposite edge
            in one step. `'fixed'` holds no trees beyond the edges, so no fire crosses them, and `'reflecting'` reads
            the mirror image of the forest beyond them.

        growth:
            The probability that a tree grows on an empty site per step.

        lightning:
            The probability that lightning strikes a tree per step.

        density:
            The initial fraction of sites with a tree.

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

    Raises:
        ValidationError:
            The boundary is none of `'periodic'`, `'fixed'`, and `'reflecting'`.

    References:
        - Drossel and Schwabl 1992
        - Charbonneau 2017
    """

    _topics = ('lattice', 'fire', 'stochastic', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        boundary: str = 'periodic',
        growth: float = 0.05,
        lightning: float = 0.0001,
        density: float = 0.5,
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
        self.boundary = boundary
        self.growth = growth
        self.lightning = lightning
        self.density = density

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The boundary is none of `'periodic'`, `'fixed'`, and `'reflecting'`.
        """
        super()._check()
        if self.boundary not in FOREST_BOUNDARIES:
            error_msg = (
                f'The boundary of {self._get_owner()} is {self.boundary!r}. Use one of {", ".join(FOREST_BOUNDARIES)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Drossel-Schwabl forest fire, where slow growth and rare lightning give fires of every size."""
        cover = (check_random_state(self.random_state).random(tuple(self.shape)) < self.density).astype(float)
        forest = ForestElement(
            'forest',
            cover=cover.ravel(),
            space=LatticeSpace(tuple(self.shape), boundary=self.boundary),
        )
        fire = FireInteraction('fire', target='forest', growth=self.growth, lightning=self.lightning)
        return System(self.label, elements=[forest], interactions=[fire])


SYSTEM = 'forest_fire'

system = ForestFireSystem(shape=(200, 200), growth=0.02, lightning=1e-5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=598)

# %%
# Steady density of trees
# -----------------------
# A forest denser than the site percolation threshold `0.593` holds a spanning cluster that a single strike burns
# down, so after a transient of large boom-and-bust cycles the density of trees should hover around a steady value
# well below that threshold, held there by the balance of growth and burning, with fluctuations from the fires.

steady = (
    ForestFireSystem(shape=(128, 128), growth=0.02, lightning=1e-5, random_state=1).prepare().simulate(horizon=5000)
)
trees = (steady.get_values('forest.cover') == 1).mean(axis=1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trees, label='simulation, 128 x 128')
ax.axhline(trees[1000:].mean(), color='black', label=f'steady mean {trees[1000:].mean():.2f}')
ax.axhline(0.593, color='gray', linestyle='--', label='percolation threshold 0.593')
ax.set_xlabel('step')
ax.set_ylabel('density of trees')
ax.set_title('The forest settles below the percolation threshold')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Sizes of fires
# --------------
# Every fire is a `fire` event of the run, the burning trees connected in space and time, with its size, the number of
# trees that burn. Rare lightning lets the forest grow large stands between strikes, so the sizes of the fires should
# spread over several decades.

sizes = np.asarray([event.size for event in steady.events if event.time > 1000])
histogram = distribution(sizes, kind='histogram', kind_params={'bins': 20, 'log': True})
centers = np.sqrt(histogram.edges[1:] * histogram.edges[:-1])

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(centers[histogram.density > 0], histogram.density[histogram.density > 0], 'o')
ax.set_xlabel('size of a fire, trees')
ax.set_ylabel('density')
ax.set_title(f'{sizes.size} fires of the steady forest')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must: a fire from a corner of a full fixed forest is one event
# that burns every tree in diamonds, the boundary decides how a fire crosses a strip, and the fires of a driven
# forest are the clusters of burning site steps.


def _space_time_fires(burning, side):
    """Return the sizes of the clusters of burning sites in space and time that end before the last frame."""
    lattice = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side, periodic=True), ordering='sorted')
    graph = nx.Graph()
    for step, sites in enumerate(burning):
        graph.add_nodes_from((step, int(site)) for site in np.flatnonzero(sites))
    for step, site in list(graph.nodes):
        for other in (site, *lattice[site]):
            graph.add_edges_from(
                ((step, site), (later, other)) for later in (step, step + 1) if (later, other) in graph
            )
    last = len(burning) - 1
    return [len(fire) for fire in nx.connected_components(graph) if max(step for step, _ in fire) < last]


check_system(ForestFireSystem(shape=(200, 200), growth=0.02, lightning=1e-5, random_state=0))
cover = np.ones(100)
cover[0] = 2
forest = ForestFireSystem(shape=(10, 10), boundary='fixed', growth=0.0, lightning=0.0, random_state=0).prepare()
(fire,) = forest.prepare({'forest.cover': cover}).simulate(horizon=np.arange(41.0)).events
assert (fire.label, fire.time, fire.size, fire.duration, fire.area) == ('fire', 0.0, 100, 19, 100)
assert fire.profile == (*range(1, 11), *range(9, 0, -1))
rows = np.arange(5) * 20
for boundary, step in (('periodic', 1), ('fixed', 19)):
    cover = np.ones(100)
    cover[rows] = 2
    strip = ForestFireSystem(shape=(5, 20), boundary=boundary, growth=0.0, lightning=0.0, random_state=0).prepare()
    covers = strip.prepare({'forest.cover': cover}).simulate(horizon=np.arange(26.0)).get_values('forest.cover')
    assert np.argmax(covers[:, rows + 19] == 2, axis=0).tolist() == [step] * 5
with expect_error(ValidationError, 'boundary'):
    ForestFireSystem(boundary='open', random_state=0).prepare()
driven = ForestFireSystem(shape=(32, 32), growth=0.01, lightning=1e-3, random_state=0).prepare()
run = driven.simulate(horizon=np.arange(501.0))
assert run.events
assert sorted(event.size for event in run.events) == sorted(_space_time_fires(run.get_values('forest.cover') == 2, 32))
