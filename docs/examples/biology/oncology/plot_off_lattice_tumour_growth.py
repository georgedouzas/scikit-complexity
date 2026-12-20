"""
# Biphasic growth of an off-lattice tumour

Cell centres in a square are joined by springs along the edges of their Delaunay triangulation. Cancer cells at the
edge of the tumour divide once old enough and invade healthy neighbours, and the age a cell needs to divide drops at a
switch day, so the tumour grows slowly first and fast after the switch.
"""

# %%
# The tissue is a hexagonal layout of healthy cells in a square of 12 cell diameters, with a small cluster of cancer
# cells at its centre. Cancer cells need 20 hours to divide before day 10 and 5 hours after it. Time runs in hours and
# the run lasts 20 days. The observer saves a frame every day with the default blueprint.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role

BINARY = FiniteEnumeratedSet([0, 1])


HOURS_PER_DAY = 24.0


HEXAGON_AREA = math.sqrt(3.0) / 2.0


ROW_SPACING = math.sqrt(3.0) / 2.0


DELAUNAY = Neighborhood('delaunay')


DAUGHTER_DISTANCE = 0.8


SPRING_CUTOFF = 1.5


class SpringCellView(AgentViewProtocol, Protocol):
    """View of a cell of the off-lattice tumour, with its states as attributes.

    The rules of `SpringCellElement` read them with checked types.
    """

    cancer: float
    age: float


class SpringCellElement(Element):
    """Cell of the off-lattice tumour of Wang et al. (2024), a healthy or a cancer cell with its age.

    Args:
        label:
            The label of the cell or the group.

        cancer:
            1 for a cancer cell, 0 for a healthy cell.

        age:
            The hours since the cell was born or last divided.

        values:
            Further values by name, such as the coordinates `x` and `y` of the cells, or `None`.

        n_members:
            The number of cells, or `None` for one.

        space:
            The tissue the cells lie in, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        cancer: Annotated[float | Array, BINARY] = 0,
        age: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.cancer = cancer
        self.age = age


class TumourGrowthInteraction(Interaction):
    """Springs, divisions, and invasions of the cells of an off-lattice tumour, every hour.

    Every cell in turn ages by one hour and moves by Eq. 2.2 of Wang et al. (2024, arXiv 2409.19675), `r_i + lam sum_j
    r_ij / |r_ij| (s - |r_ij|)` over its neighbours `j` of the Delaunay triangulation, with `r_ij = r_i - r_j`, and a
    cell pushed out of the square leaves the tissue it observes. Springs longer than one and a half natural lengths,
    such as the long edges of the hull, are cut, as in Meineke et al. (2001). A cancer cell older than `g_age1` before
    the day `tau` and `g_age2` after it divides with the probability `p0 (1 - d / dmax)`, where `d` is its distance to
    the nearest healthy cell, the edge of the tumour, and splits into two cancer cells 0.8 natural spring lengths apart
    along a drawn direction. A cancer cell then invades a drawn healthy neighbour with the probability `p_psc`, which a
    young cancer cell replaces in its position. The division, the direction, the invasion, and the invaded neighbour
    are named draws, so runs record and replay them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the variable group of cells.

        p0:
            The probability per hour that a cancer cell on the edge of the tumour divides.

        dmax:
            The largest distance from the edge of the tumour at which a cancer cell divides.

        g_age1:
            The age in hours a cancer cell needs to divide before the switch.

        g_age2:
            The age in hours a cancer cell needs to divide after the switch.

        tau:
            The day of the switch of the growth phase.

        p_psc:
            The probability per hour that a cancer cell invades a healthy neighbour.

        lam:
            The mechanical interaction coefficient of the springs.

        s:
            The natural length of the springs, the diameter of a cell.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        p0: Annotated[float, RealSet.closed(0, 1)] = 0.03,
        dmax: Annotated[float, RealSet.open(0, oo)] = 2.0,
        g_age1: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        g_age2: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        tau: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        p_psc: Annotated[float, RealSet.closed(0, 1)] = 0.001,
        lam: Annotated[float, RealSet.closed(0, 1)] = 0.2,
        s: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.p0 = p0
        self.dmax = dmax
        self.g_age1 = g_age1
        self.g_age2 = g_age2
        self.tau = tau
        self.p_psc = p_psc
        self.lam = lam
        self.s = s

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule that every cell runs.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._act)]

    def _act(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Age a cell, divide and invade if it is a cancer cell, and move it by its springs."""
        cell = cast('SpringCellView', agent)
        cell.age += 1.0
        neighbours = cast('list[SpringCellView]', cell.get_neighbors(over=DELAUNAY))
        if cell.cancer:
            self._divide(cell, system)
            self._invade(cell, neighbours, system)
        self._relax(cell, neighbours, system)

    @staticmethod
    def _get_edge_distance(cell: SpringCellView, system: SystemViewProtocol) -> float:
        """Return the distance of a cell to the nearest healthy cell, from a tree kept for the step."""
        storage = system.storage
        if storage.get('time') != system.time:
            cells = cast('list[SpringCellView]', system.get_agents('target'))
            healthy = [item.location for item in cells if not item.cancer]
            storage['time'] = system.time
            storage['tree'] = cKDTree(np.asarray(healthy, dtype=float)) if healthy else None
        tree = storage['tree']
        if not isinstance(tree, cKDTree):
            return math.inf
        return float(tree.query(np.asarray(cell.location, dtype=float))[0])

    def _divide(self, cell: SpringCellView, system: SystemViewProtocol) -> None:
        """Divide a cancer cell old enough with the probability of its distance to the edge of the tumour."""
        switched = system.time >= system.get_parameter('tau') * HOURS_PER_DAY
        if cell.age < system.get_parameter('g_age2' if switched else 'g_age1'):
            return
        distance = self._get_edge_distance(cell, system) / system.get_parameter('dmax')
        probability = max(0.0, system.get_parameter('p0') * (1.0 - distance))
        if not system.draw('divide', 'bernoulli', p=probability):
            return
        angle = system.draw('direction', 'uniform', scale=2.0 * math.pi)
        offset = DAUGHTER_DISTANCE / 2 * system.get_parameter('s') * np.array([math.cos(angle), math.sin(angle)])
        centre = np.asarray(cell.location, dtype=float)
        cell.age = 0.0
        cell.move_to(self._get_inside(centre - offset, system))
        cell.create(location=self._get_inside(centre + offset, system), cancer=1, age=0.0)

    @staticmethod
    def _invade(cell: SpringCellView, neighbours: list[SpringCellView], system: SystemViewProtocol) -> None:
        """Turn a drawn healthy neighbour into a young cancer cell with the probability `p_psc`."""
        healthy = [item for item in neighbours if not item.cancer]
        if not healthy or not system.draw('invade', 'bernoulli', p=system.get_parameter('p_psc')):
            return
        chosen = healthy[min(int(system.draw('invaded', 'uniform', scale=len(healthy))), len(healthy) - 1)]
        chosen.cancer = 1
        chosen.age = 0.0

    def _relax(self, cell: SpringCellView, neighbours: list[SpringCellView], system: SystemViewProtocol) -> None:
        """Move a cell by the forces of the springs to its neighbours, Eq. 2.2.

        The few springs of a cell are summed in plain floats in the order of its neighbours, from a negative zero that
        leaves the first force as it is.
        """
        if not neighbours:
            return
        x, y = cast('tuple[float, float]', cell.location)
        length = system.get_parameter('s')
        cutoff = SPRING_CUTOFF * length
        force_x = force_y = -0.0
        for item in neighbours:
            other_x, other_y = cast('tuple[float, float]', item.location)
            difference_x, difference_y = x - other_x, y - other_y
            distance = max(math.sqrt(difference_x * difference_x + difference_y * difference_y), 1e-9)
            pull = length - distance if distance < cutoff else 0.0
            force_x += difference_x / distance * pull
            force_y += difference_y / distance * pull
        lam = system.get_parameter('lam')
        moved_x, moved_y = x + lam * force_x, y + lam * force_y
        width, height = cast('tuple[float, float]', system.dimensions)
        if moved_x < 0 or moved_y < 0 or moved_x > width or moved_y > height:
            cell.remove()
            return
        cell.move_to((moved_x, moved_y))

    @staticmethod
    def _get_inside(position: np.ndarray, system: SystemViewProtocol) -> tuple[float, ...]:
        """Return a position clipped into the square, a small margin inside its edges."""
        sides = np.asarray(system.dimensions, dtype=float)
        return tuple(float(item) for item in np.clip(position, 1e-6, sides - 1e-6))


def _get_tumour_area(cancer: np.ndarray) -> float:
    """Return the tumour area, the number of cancer cells times the area of a hexagonal cell."""
    return float(np.sum(cancer)) * HEXAGON_AREA


class OffLatticeTumourGrowthSystem(BaseSystem):
    """Biphasic off-lattice tumour growth of cells joined by springs, after Wang et al. (2024).

    The biphasic Voronoi cell-based model of Wang et al. (2024, arXiv 2409.19675, section 2.1.1): healthy cells start on
    a hexagonal layout of a square of `side` cell diameters with a cluster of cancer cells at its centre. Cell centres
    are joined by springs along the edges of their Delaunay triangulation, which relax by Eq. 2.2, and cancer cells
    divide and invade healthy neighbours by `TumourGrowthInteraction`. The age a cancer cell needs to divide switches
    from `g_age1` to `g_age2` at the day `tau`, so the tumour grows in two phases. Time runs in hours. The system has
    the variable group `cells` and the observable `tumour_area`, in squared cell diameters, the summary that ABC-SMC
    compares.

    Args:
        side:
            The side of the square in cell diameters.

        g_age1:
            The age in hours a cancer cell needs to divide before the switch.

        g_age2:
            The age in hours a cancer cell needs to divide after the switch.

        tau:
            The day of the switch.

        p0:
            The probability per hour that a cancer cell on the edge of the tumour divides.

        dmax:
            The largest distance from the edge of the tumour at which a cancer cell divides.

        p_psc:
            The probability per hour that a cancer cell invades a healthy neighbour.

        lam:
            The mechanical interaction coefficient of the springs.

        initial_radius:
            The radius in cell diameters of the cluster of cancer cells at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Wang et al. 2024
        - Jenner et al. 2020
        - Meineke et al. 2001
    """

    _topics = ('tumour growth', 'agents', 'off-lattice', 'springs', 'delaunay', 'stochastic')

    def __init__(
        self,
        *,
        side: float = 12.0,
        g_age1: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        g_age2: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        tau: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        p0: Annotated[float, RealSet.closed(0, 1)] = 0.03,
        dmax: Annotated[float, RealSet.open(0, oo)] = 2.0,
        p_psc: Annotated[float, RealSet.closed(0, 1)] = 0.001,
        lam: Annotated[float, RealSet.closed(0, 1)] = 0.2,
        initial_radius: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('tumour_area', group='cells', variable='cancer', kind=_get_tumour_area),
        ),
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
        self.g_age1 = g_age1
        self.g_age2 = g_age2
        self.tau = tau
        self.p0 = p0
        self.dmax = dmax
        self.p_psc = p_psc
        self.lam = lam
        self.initial_radius = initial_radius

    def _build_system(self) -> System:
        """Return the cells on a hexagonal layout with a cancer cluster at the centre."""
        side = float(self.side)
        rows, columns = np.arange(0.5, side, ROW_SPACING), np.arange(0.5, side - 0.5)
        positions = np.asarray(
            [(column + 0.5 * (index % 2), row) for index, row in enumerate(rows) for column in columns],
        )
        cancer = (np.linalg.norm(positions - side / 2, axis=1) <= self.initial_radius).astype(float)
        parameters = {
            'p0': self.p0,
            'dmax': self.dmax,
            'g_age1': self.g_age1,
            'g_age2': self.g_age2,
            'tau': self.tau,
            'p_psc': self.p_psc,
            'lam': self.lam,
        }
        space = ContinuousSpace(extent=(side, side), boundary='open')
        cells = SpringCellElement(
            'cells',
            cancer=cancer,
            values={'x': positions[:, 0], 'y': positions[:, 1]},
            n_members=len(positions),
            space=space,
        )
        return System(
            self.label,
            elements=[cells],
            interactions=[TumourGrowthInteraction('growth', target='cells', **parameters)],
            space=space,
        )


SYSTEM = 'off_lattice_tumour_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=24)
trajectory = (
    OffLatticeTumourGrowthSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(21) * 24.0)
)

# %%
# Tumour area and the tissue at the end
# -------------------------------------
# The tumour area should rise slowly before day 10 and steeply after it, until the tumour fills the square. The cells
# at the end show the tumour in red among the healthy cells, spaced by their springs.

days = np.asarray(trajectory.times) / 24
locations = trajectory.get_agent_locations('cells')[-1]
cancer = trajectory.get_agents('cells', len(trajectory.times) - 1).values['cancer']
fig, (area, tissue) = plt.subplots(1, 2, figsize=(10, 4.5))
area.plot(days, trajectory.get_values('tumour_area'), color='tab:red')
area.axvline(10, color='black', linestyle='--', label='switch')
area.set_xlabel('time (days)')
area.set_ylabel('tumour area (cell diameters squared)')
area.set_title('Biphasic growth')
area.legend()
tissue.scatter(*locations.T, c=np.where(cancer > 0, 'tab:red', 'tab:blue'), s=40)
tissue.set_aspect('equal')
tissue.set_title('Cells at day 20')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; the tumour grows faster after the switch of the age of division,
# the springs keep the cells apart, and a recorded run holds the division and invasion draws.

check_system(OffLatticeTumourGrowthSystem(random_state=0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


system = OffLatticeTumourGrowthSystem(g_age1=20.0, g_age2=5.0, tau=5.0, random_state=0)
area = np.asarray(system.prepare().simulate(horizon=_frames(240, 24)).get_values('tumour_area'))
before, after = (area[5] - area[0]) / 5, (area[10] - area[5]) / 5
assert after > before > 0

run = OffLatticeTumourGrowthSystem(random_state=0).prepare().simulate(horizon=_frames(240, 24))
for locations in run.get_agent_locations('cells'):
    assert pdist(locations).min() > 0.5

run = OffLatticeTumourGrowthSystem(side=8.0, random_state=0).prepare().simulate(record_draws=True, horizon=48)
assert {'growth.divide', 'growth.invade'} <= set(run.draws.draws)
