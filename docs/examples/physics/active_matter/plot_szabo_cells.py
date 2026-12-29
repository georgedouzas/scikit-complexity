"""
# Szabó cell system

Two hundred motile cells move at a constant speed in a periodic box. No cell reads the heading of another. Each heading
only turns towards the velocity of its own cell, and adhesion and repulsion between touching cells change those
velocities. At a density above the transition the cells end up moving together, as the keratocytes of Szabó et al.
(2006) do. The points are coloured by heading.
"""

# %%
# The cells have the speed `v0 = 1`, the diameter `R_0 = 1`, the equilibrium distance `R_eq = 5 / 6`, the forces
# `F_rep = 30` and `F_adh = 0.75`, and the noise `eta = 0.6` of the paper, with the number density 1 in a box of side
# 14.1. The Euler-Maruyama step is 0.01, not the 0.05 of the paper, since the pair force of slope `F_rep / R_eq = 36`
# makes a step above `1 / 36` unstable and the pairs then heat the cells until they stop ordering.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, I, arcsin, cos, exp, oo, sin, sqrt, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, neighbors, where
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role, check_random_state

SOFTENING = 1e-12


SZABO_CELLS_SOLVER = SDESolver(dt=0.01)


class MotileCellElement(Element):
    """Motile cells of a tissue with the positions `x` and the headings `theta` of their motility.

    Args:
        label:
            The label of the cells.

        x:
            The initial positions, one row per cell or shared.

        theta:
            The initial headings, one per cell or shared.

        n_members:
            The number of cells, or `None` for one.

        space:
            The continuous space of the cells, or `None` for none.
    """

    _visual = ('points', {'position': 'x', 'radius': 0.5, 'color_by': 'theta'})

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.theta = theta


class CellMotilityInteraction(Interaction):
    """Motility of cells that push and pull their neighbours and turn towards their velocity, as Szabó et al. (2006).

    The position follows `x' = v0 n + mu F`, where `n` is the unit vector of the heading and `F` the sum of the pair
    forces of the neighbours within `R_0`. A pair force is `F_rep (d - R_eq) / R_eq` towards the neighbour below the
    distance `R_eq`, and `F_adh (d - R_eq) / (R_0 - R_eq)` towards it up to the distance `R_0`, the cell diameter. The
    heading turns towards the velocity, `theta' = arcsin((n x v / |v|) . e_z) / tau + xi`, with angular noise of
    variance `eta^2 / 12` per unit time. It is a keratocyte in a wound, or a cell of an epithelium that migrates.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, with the positions `x` and the headings `theta`.

        v0:
            The speed of the motility.

        mu:
            The mobility.

        tau:
            The relaxation time of the heading.

        eta:
            The strength of the angular noise.

        R_eq:
            The equilibrium distance of a pair.

        R_0:
            The distance beyond which a pair exerts no force.

        F_rep:
            The largest repulsive force.

        F_adh:
            The largest adhesive force.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        v0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mu: Annotated[float, RealSet.open(0, oo)] = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        R_eq: Annotated[float, RealSet.open(0, oo)] = 5.0 / 6.0,
        R_0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        F_rep: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        F_adh: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.v0 = v0
        self.mu = mu
        self.tau = tau
        self.eta = eta
        self.R_eq = R_eq
        self.R_0 = R_0
        self.F_rep = F_rep
        self.F_adh = F_adh

    def _get_velocity(self, s: SimpleNamespace) -> FreeModuleElement:
        """Return the velocity `v0 n + mu F` of a cell, with the forces of the neighbours within `R_0`."""
        cell = s.get_value(self.target)
        dx, dy = cell.other.x[0] - cell.x[0], cell.other.x[1] - cell.x[1]
        distance = sqrt(dx**2 + dy**2)
        stretch = distance - s.get_value('R_eq')
        strength = where(
            stretch < 0,
            s.get_value('F_rep') * stretch / s.get_value('R_eq'),
            s.get_value('F_adh') * stretch / (s.get_value('R_0') - s.get_value('R_eq')),
        )
        force = neighbors(
            vector([strength * dx / distance, strength * dy / distance]),
            neighborhood=Neighborhood('radius', {'radius': self.R_0}),
        )
        return vector([cos(cell.theta), sin(cell.theta)]) * s.get_value('v0') + force * s.get_value('mu')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion of the cells of the target, and the turning and the noise of their headings.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        theta = s.get_value(f'{self.target}.theta')
        velocity = self._get_velocity(s)
        speed = sqrt(velocity[0] ** 2 + velocity[1] ** 2 + SOFTENING)
        cross = (cos(theta) * velocity[1] - sin(theta) * velocity[0]) / speed
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=velocity),
            DynamicLaw(target=theta.diff(s.get_value('time')), rate=arcsin(clip(cross, -1, 1)) / s.get_value('tau')),
            DynamicLaw(target=theta, noise=s.get_value('eta') / sqrt(12)),
        ]


def _get_heading(member: SimpleNamespace) -> Expression:
    """Return the unit vector `exp(i theta)` of a member's heading.

    The vector lies in the complex plane.
    """
    return exp(I * member.theta)


def _get_polarization(s: SimpleNamespace) -> Expression:
    """Return the modulus of the mean heading."""
    return abs(s.mean_heading)


class SzaboCellsSystem(BaseSystem):
    """The cells of Szabó et al. (2006) in a periodic box.

    The cells move together above a critical density.

    A cell moves at `x' = v0 n + mu F`, where `F` sums the pair forces of the neighbours within `R_0`, the diameter of a
    cell, and its heading turns towards its velocity, `theta' = arcsin((n x v / |v|) . e_z) / tau + xi`. No cell reads
    the headings of the others, and adhesion alone orders them. With `eta = 0.6` the transition lies at the number
    density `rho_c = 0.18 / R_0^2`. The system has the positions `cells.x`, the headings `cells.theta`, and the
    observables `mean_heading` and `polarization`.

    Args:
        n_cells:
            The number of cells.

        density:
            The number of cells per unit area.

        eta:
            The strength of the angular noise.

        v0:
            The speed of the motility.

        mu:
            The mobility.

        tau:
            The relaxation time of the heading.

        R_eq:
            The equilibrium distance of a pair.

        R_0:
            The distance beyond which a pair exerts no force.

        F_rep:
            The largest repulsive force.

        F_adh:
            The largest adhesive force.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and headings.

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
        - Szabó et al. 2006
        - Vicsek and Zafeiris 2012
    """

    _topics = ('active matter', 'sde', 'flocking', 'tissue', 'neighbours')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        density: float = 1.0,
        eta: float = 0.6,
        v0: float = 1.0,
        mu: float = 1.0,
        tau: float = 1.0,
        R_eq: float = 5.0 / 6.0,
        R_0: float = 1.0,
        F_rep: float = 30.0,
        F_adh: float = 0.75,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean_heading', _get_heading, group='cells'),
            Observable('polarization', _get_polarization),
        ),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SZABO_CELLS_SOLVER,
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
        self.n_cells = n_cells
        self.density = density
        self.eta = eta
        self.v0 = v0
        self.mu = mu
        self.tau = tau
        self.R_eq = R_eq
        self.R_0 = R_0
        self.F_rep = F_rep
        self.F_adh = F_adh

    def _build_system(self) -> System:
        """Return the system of the cells of Szabó et al.

        (2006) in a periodic box.
        """
        size = math.sqrt(self.n_cells / self.density)
        rng = check_random_state(self.random_state)
        cells = MotileCellElement(
            'cells',
            x=rng.uniform(0.0, size, (self.n_cells, 2)),
            theta=rng.uniform(0.0, 2 * math.pi, self.n_cells),
            n_members=self.n_cells,
            space=ContinuousSpace(extent=(size, size), boundary='periodic'),
        )
        motility = CellMotilityInteraction(
            'motility',
            target='cells',
            v0=self.v0,
            mu=self.mu,
            tau=self.tau,
            eta=self.eta,
            R_eq=self.R_eq,
            R_0=self.R_0,
            F_rep=self.F_rep,
            F_adh=self.F_adh,
        )
        return System(
            self.label,
            components=[cells, motility],
            backend=NumbaBackend(),
        )


SYSTEM = 'szabo_cells'
SIZE = float(np.sqrt(200.0))
DENSITIES = (0.05, 0.25, 1.0)
CELLS = 100


box = rrb.Spatial2DView(
    origin='/cells',
    name='cells',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, SIZE), y_range=(-SIZE, 0.0)),
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SzaboCellsSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = (
    system.set_params(backend=NumbaBackend())
    .set_params(random_state=1)
    .prepare()
    .simulate(horizon=np.arange(121) * 0.5, observers=[observer])
)


# %%
# Order against density
# ---------------------
# The order parameter is the mean velocity of the cells divided by `v0`, read from their displacements between
# frames. It should grow from the disordered start and level off above 0.8 at the density 1, and it should stay lower in
# a dilute box, where the cells meet too seldom to share a direction. The right panel runs 100 cells at three densities
# and shows that the final order grows with the density.


def order_of(trajectory, size):
    """Return the mean normalized velocity of the cells at every frame."""
    moves = np.diff(trajectory.get_values('cells.x'), axis=0)
    moves -= size * np.round(moves / size)
    return np.linalg.norm(moves.mean(axis=1) / np.diff(trajectory.times)[:, None], axis=-1)


curves = {}
for density in DENSITIES:
    run = SzaboCellsSystem(n_cells=CELLS, density=density, random_state=1).prepare().simulate(np.arange(81) * 0.5)
    curves[density] = order_of(run, np.sqrt(CELLS / density))
finals = [curve[-20:].mean() for curve in curves.values()]

fig, (growth, transition) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(trajectory.times[1:], order_of(trajectory, SIZE), label='200 cells at density 1')
growth.plot(0.5 * np.arange(1, 81), curves[0.05], label='100 cells at density 0.05')
growth.axhline(0.8, color='0.6', linestyle='--', label='0.8')
growth.set_xlabel('time')
growth.set_ylabel('order parameter')
growth.set_title('The order grows above 0.8 at density 1')
growth.legend()
transition.plot(DENSITIES, finals, 'o-')
transition.set_xlabel('number density')
transition.set_ylabel('order over the last 10 time units')
transition.set_title('The final order grows with the density')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The cells order collectively above the transition density and
# less when dilute. A close pair separates and a far one approaches, a pair beyond a diameter exerts no force, and a
# pair across the boundary adheres through it.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


def _order(trajectory, size, start, stop=None):
    """Return the mean normalized velocity of the cells from the displacements between frames, over frames."""
    moves = np.diff(trajectory.get_values('cells.x'), axis=0)
    moves -= size * np.round(moves / size)
    directions = moves / np.linalg.norm(moves, axis=-1, keepdims=True)
    return float(np.linalg.norm(directions.mean(axis=1), axis=-1)[start:stop].mean())


def _still_pair(size, dt):
    """Return two cells without propulsion or noise in a box of a size, under a solver step."""
    return SzaboCellsSystem(n_cells=2, density=2 / size**2, eta=0.0, v0=0.0, solver=SDESolver(dt=dt), random_state=0)


check_system(SzaboCellsSystem())
run = SzaboCellsSystem(random_state=1).prepare().simulate(horizon=60.0)
size = math.sqrt(200 / 1.0)
assert _order(run, size, 0, 2) < 0.5
assert _order(run, size, 80) > 0.8
dilute = SzaboCellsSystem(density=0.05, random_state=1).prepare().simulate(horizon=60.0)
assert _order(dilute, math.sqrt(200 / 0.05), 80) < 0.8
for start, sign in ((0.7, 1), (0.95, -1)):
    pair = np.array([[5.0, 5.0], [5.0 + start, 5.0]])
    gap = _still_pair(10.0, 0.001).prepare({'cells.x': pair}).simulate(horizon=_horizon(0.01, 0.01))
    gap = gap.get_values('cells.x')[-1]
    assert sign * (gap[1, 0] - gap[0, 0] - start) > 0
pair = np.array([[5.0, 5.0], [6.5, 5.0]])
final = _still_pair(10.0, 0.01).prepare({'cells.x': pair}).simulate(horizon=_horizon(0.1, 0.1))
assert np.allclose(final.get_values('cells.x')[-1], pair)
pair = np.array([[0.2, 5.0], [9.25, 5.0]])
final = _still_pair(10.0, 0.001).prepare({'cells.x': pair}).simulate(horizon=_horizon(0.01, 0.01))
assert final.get_values('cells.x')[-1][0, 0] < 0.2
