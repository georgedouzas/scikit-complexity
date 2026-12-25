"""
# Nagel-Schreckenberg traffic

Cars on a ring road accelerate up to a speed limit, keep their distance, and sometimes brake at random. At this density
the random braking sets off jams out of nowhere, which drift backwards against the traffic as cars leave their front
and join their back.
"""

# %%
# The example builds `NagelSchreckenbergSystem` on a ring of 1000 cells at the density 0.2, with the speed limit 5 and
# the braking probability 0.3, and runs for 200 steps. The default blueprint shows the road over time, where the jams
# appear as dense stripes that lean backwards.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state


class RoadElement(Element):
    """Cell of the Nagel-Schreckenberg road.

    It holds the velocity of the car on it, or -1 when it is empty. The local rules of the road make cars accelerate by
    one up to the largest velocity, brake to the gap ahead, slow down by one at random, and move forward by their
    velocity, every step.

    Args:
        label:
            The label of the cell or the lattice group.

        velocity:
            The initial velocity, or -1 for an empty cell.

        space:
            The lattice of the cells of the road, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        velocity: Annotated[object, ZZ] = -1,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.velocity = velocity


class NagelSchreckenbergInteraction(Interaction):
    """Driving rules of the Nagel-Schreckenberg road: accelerate, brake, slow down, and move.

    Every step, a car accelerates by one up to `vmax`, brakes to the gap ahead, slows down by one with the probability
    `slowdown`, and then moves forward by its velocity. Both rules read the ordered cells ahead or behind
    up to `vmax` cells away. The movement records every jam as a `jam` event, the stopped cars connected in space and
    time after the cars move, which a jam follows as it moves back one cell per step.

    Args:
        label:
            The label of the interaction.

        target:
            The cells of the road whose state `velocity` the rules update.

        vmax:
            The largest velocity, in cells per step.

        slowdown:
            The probability of random braking.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'road',
        vmax: int = 5,
        slowdown: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.vmax = vmax
        self.slowdown = slowdown

    @staticmethod
    def _accelerate(velocity: Array, *ahead: Array, slowdown: Array | float, random: Array, **kwargs: object) -> Array:
        """Return the velocities after the cars accelerate, brake, and slow down at random.

        The cars brake to the gap ahead.
        """
        vmax = len(ahead)
        gap = np.full(velocity.shape, float(vmax))
        for distance in range(vmax, 0, -1):
            gap = np.where(ahead[distance - 1] >= 0, distance - 1, gap)
        following = np.minimum(np.minimum(velocity + 1, vmax), gap)
        following = np.where(random < slowdown, np.maximum(following - 1, 0), following)
        return np.where(velocity >= 0, following, -1.0)

    @staticmethod
    def _move(*behind: Array, **kwargs: object) -> Array:
        """Return the velocities after every car moves forward by its velocity."""
        following = np.full(behind[0].shape, -1.0)
        for distance, velocity in enumerate(behind):
            following = np.where(velocity == distance, velocity, following)
        return following

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration and the movement of the cars as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        velocity = context.target.velocity
        ahead = Neighborhood('lattice', {'offsets': tuple((distance,) for distance in range(self.vmax + 1))})
        behind = Neighborhood('lattice', {'offsets': tuple((-distance,) for distance in range(self.vmax + 1))})
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=velocity,
                update=self._accelerate,
                update_params={'neighborhood': ahead, 'stochastic': True},
                label='acceleration',
            ),
            DynamicLaw(
                target=velocity,
                update=self._move,
                update_params={'neighborhood': behind, 'activity': where(velocity == 0, 1, 0)},
                label='jam',
            ),
        ]


class NagelSchreckenbergSystem(BaseSystem):
    """The Nagel-Schreckenberg traffic system on a ring road.

    Jams emerge above a critical density. Every jam is recorded as a `jam` event, the stopped cars connected in space
    and time, with its size, the number of stopped car steps, its duration, its area, the number of cells it covers, and
    its profile, the stopped cars of every step. A jam still standing when the run ends is left out. The system has the
    velocities `road.velocity`, -1 on empty cells.

    Args:
        length:
            The number of cells of the road.

        density:
            The fraction of cells with a car.

        slowdown:
            The probability of random braking.

        vmax:
            The largest velocity.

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
        - Nagel and Schreckenberg 1992
        - Charbonneau 2017
    """

    _topics = ('lattice', 'traffic', 'jams', 'stochastic')

    def __init__(
        self,
        *,
        length: int = 1000,
        density: float = 0.2,
        slowdown: float = 0.3,
        vmax: int = 5,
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
        self.length = length
        self.density = density
        self.slowdown = slowdown
        self.vmax = vmax

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        velocity = np.full(self.length, -1.0)
        velocity[rng.choice(self.length, size=round(self.density * self.length), replace=False)] = 0.0
        road = RoadElement('road', velocity=velocity, space=LatticeSpace(self.length))
        return System(
            self.label,
            elements=[road],
            interactions=[
                NagelSchreckenbergInteraction('driving', target='road', vmax=self.vmax, slowdown=self.slowdown),
            ],
        )


SYSTEM = 'nagel_schreckenberg'

system = NagelSchreckenbergSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# The fundamental diagram
# -----------------------
# The flow is the density times the mean speed of the cars. At low densities every car drives near the speed limit less
# the random braking, so the flow should grow as `(vmax - p) rho`. Above a critical density near 0.15 jams take over and
# the flow should fall as the road fills up.

densities = np.linspace(0.02, 0.8, 27)
flows = []
for density in densities:
    run = NagelSchreckenbergSystem(density=float(density), random_state=1).prepare().simulate(horizon=np.arange(201))
    speeds = run.get_lattice('road.velocity')[100:]
    flows.append(density * speeds[speeds >= 0].mean())
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(densities, flows, 'o-', markersize=3, label='simulation')
ax.plot(densities[:6], (5 - 0.3) * densities[:6], color='black', linestyle='--', label='free flow (vmax - p) rho')
ax.axvline(0.2, color='C3', linewidth=0.8, label='density of the run above')
ax.set_xlabel('density of cars')
ax.set_ylabel('flow (cars per step)')
ax.set_title('Free flow below and jams above a critical density')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, dense traffic flows less and its jams move backward, it
# conserves the cars, its equations name its rules, and a queue dissolves as one jam.


def _road(velocities: dict[int, float]):
    """Return the run of a ring of 100 cells with no random braking and cars of given velocities at given cells."""
    velocity = np.full(100, -1.0)
    velocity[list(velocities)] = list(velocities.values())
    system = NagelSchreckenbergSystem(length=100, slowdown=0.0, random_state=0).prepare()
    return system.prepare({'road.velocity': velocity}).simulate(horizon=np.arange(31.0))


check_system(NagelSchreckenbergSystem(random_state=0))

# Check that dense traffic flows less than near the critical density and its jams move backward.
flows, velocities = {}, {}
for density in (0.15, 0.5):
    trajectory = (
        NagelSchreckenbergSystem(length=1000, density=density, random_state=0)
        .prepare()
        .system_.set_params(random_state=0)
        .prepare()
        .simulate(horizon=np.arange(601.0))
    )
    velocities[density] = trajectory.get_values('road.velocity')[100:]
    flows[density] = np.where(velocities[density] >= 0, velocities[density], 0).sum(axis=1).mean() / 1000
assert flows[0.5] < flows[0.15]
stopped = (velocities[0.5] == 0).astype(float)
backward = np.mean(stopped[1:] * np.roll(stopped[:-1], -1, axis=1))
forward = np.mean(stopped[1:] * np.roll(stopped[:-1], 1, axis=1))
assert backward > 1.5 * forward

# Check that the number of cars on the ring never changes.
trajectory = (
    NagelSchreckenbergSystem(length=200, density=0.3, random_state=1).prepare().simulate(horizon=np.arange(101.0))
)
assert np.all((trajectory.get_values('road.velocity') >= 0).sum(axis=1) == 60)

# Check that the equations name the acceleration and the movement of the cars in the order they run.
reads = "neighbors(road.velocity, kind='each')"
equations = NagelSchreckenbergSystem(length=50, random_state=0).prepare().equations_
assert equations == {'road.velocity[i]': f'accelerate({reads}), then move({reads})'}

# Check that ten stopped cars bumper to bumper leave one by one as one jam of profile `10, 9, ..., 1`.
(jam,) = _road(dict.fromkeys(range(10), 0.0)).events
assert (jam.label, jam.time, jam.size, jam.duration) == ('jam', 0.0, 55, 10)
assert jam.profile == tuple(range(10, 0, -1))

# Check that a stopped car at cell 10 followed by a stopped car at cell 9 at the next step is one jam.
(jam,) = _road({9: 1.0, 10: 0.0}).events
assert (jam.size, jam.duration, jam.area, jam.profile) == (2, 2, 2, (1, 1))
