"""
# Charbonneau traffic

Cars on a one-way road speed up to the limit while the road ahead is clear and brake hard when they come too close.
Every step each driver brakes for no reason with a probability of 0.1, and the cars behind brake in turn: jams form and
travel backwards along the road while the cars themselves keep moving forwards.
"""

# %%
# One hundred cars start at rest with random spacings. The default blueprint plots the position of every car against
# time, a space-time diagram in which a car in a jam runs flat for a while.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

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
from skcomplex.core.types import Observable, Role, check_random_state

BRAKING_MODES = ('driver', 'single')


class MotoristView(AgentViewProtocol, Protocol):
    """View of a car of Charbonneau's traffic system, with its states as attributes."""

    x: float
    v: float
    rank: float


class MotoristElement(Element):
    """Car of Charbonneau's traffic system.

    It brakes when it is closer than a safe distance to the car ahead, by the rule of `SafeDistanceInteraction`.

    Args:
        label:
            The label of the agent or group.

        x:
            The position along the road.

        v:
            The speed.

        rank:
            The order of the car along the road, 0 for the last car.

        n_members:
            The number of cars, or `None` for one.
    """

    _visual = ('agents', {'position': 'x', 'color_by': 'v'})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        v: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        rank: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.v = v
        self.rank = rank


class SafeDistanceInteraction(Interaction):
    """Speed rule of the cars of Charbonneau's traffic system.

    Every step a driver brakes by the braking when the car ahead is closer than the safe distance, and accelerates by
    the acceleration otherwise, within the speed limit. The lead car keeps its distance to the car behind it instead.
    The interaction holds the parameters of the rule and sets no law of its own. The road law of
    `CarelessBrakingInteraction` applies the rule to every car and reads the parameters as `adjust.<name>`, so the label
    of this interaction is `adjust`.

    Args:
        label:
            The label of the interaction, `adjust` in Charbonneau's traffic system.

        target:
            The path of the group of cars.

        safe_distance:
            The distance to the car ahead below which the driver brakes.

        braking:
            The speed lost when braking.

        acceleration:
            The speed gained when accelerating.

        speed_limit:
            The largest speed.
    """

    _law_classes = ()

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        safe_distance: Annotated[float, RealSet.open(0, oo)] = 5.0,
        braking: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        acceleration: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        speed_limit: Annotated[float, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.safe_distance = safe_distance
        self.braking = braking
        self.acceleration = acceleration
        self.speed_limit = speed_limit

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set no law, since the road law of `CarelessBrakingInteraction` applies the speed rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = []


class CarelessBrakingInteraction(Interaction):
    """Road law of Charbonneau's traffic system.

    Every step the cars, sorted by rank, first take the speed rule of the interaction `adjust`, a
    `SafeDistanceInteraction`. Then, under the mode `'driver'`, each driver brakes by `braking` with the probability
    `probability`, whatever the distance to the car ahead. Under the mode `'single'`, one random driver brakes with the
    probability instead. Then every car moves by its speed, but no closer than `gap` to the car ahead.

    Args:
        label:
            The label of the interaction.

        cars:
            The path of the group of cars.

        probability:
            The probability that a driver brakes at random in a step.

        gap:
            The smallest distance a car keeps to the car ahead.

        braking:
            The speed a careless driver loses.

        mode:
            `'driver'` for each driver to brake with the probability, or `'single'` for one random driver to brake with
            the probability.

    Raises:
        ValidationError:
            The mode is unknown.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        cars: Role,
        probability: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        gap: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        braking: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        mode: Annotated[str, FiniteEnumeratedSet(list(BRAKING_MODES))] = 'driver',
    ) -> None:
        super().__init__(label)
        self.cars = cars
        self.probability = probability
        self.gap = gap
        self.braking = braking
        self.mode = mode

    def _check(self) -> None:
        """Raise an error for an unknown mode.

        Raises:
            ValidationError:
                The mode is unknown.
        """
        super()._check()
        self._check_variant('mode', self.mode, BRAKING_MODES)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of random braking and motion of the whole road.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._drive)]

    @staticmethod
    def _get_adjusted_speeds(
        positions: npt.NDArray[np.float64],
        speeds: npt.NDArray[np.float64],
        system: SystemView,
    ) -> npt.NDArray[np.float64]:
        """Return the speeds after the speed rule of the interaction `adjust`, for cars sorted by rank."""
        distances = np.append(np.diff(positions), positions[-1] - positions[-2] if len(positions) > 1 else np.inf)
        braking, acceleration = system.get_parameter('adjust.braking'), system.get_parameter('adjust.acceleration')
        changes = np.where(distances < system.get_parameter('adjust.safe_distance'), -braking, acceleration)
        return np.clip(speeds + changes, 0.0, system.get_parameter('adjust.speed_limit'))

    def _get_careless(self, n_cars: int, system: SystemView) -> npt.NDArray[np.bool_]:
        """Return the mask of the drivers who brake at random in a step."""
        if self.mode == 'driver':
            return system.random_state.random(n_cars) < self.probability
        careless = np.zeros(n_cars, dtype=bool)
        if system.random_state.random() < self.probability:
            careless[int(system.random_state.integers(n_cars))] = True
        return careless

    def _drive(self, system: SystemView) -> None:
        """Adjust the speeds, make careless drivers brake, then move every car.

        Args:
            system:
                The system.
        """
        cars = sorted(cast(list[MotoristView], system.get_agents(self.cars)), key=lambda car: car.rank)
        if not cars:
            return
        positions = np.array([car.x for car in cars], dtype=float)
        former = np.array([car.v for car in cars], dtype=float)
        speeds = self._get_adjusted_speeds(positions, former, system)
        careless = self._get_careless(len(cars), system)
        speeds[careless] = np.maximum(speeds[careless] - self.braking, 0.0)
        moved = positions + speeds
        moved[:-1] = np.minimum(moved[:-1], positions[1:] - self.gap)
        for index in np.flatnonzero(moved != positions):
            cars[index].x = float(moved[index])
        for index in np.flatnonzero(speeds != former):
            cars[index].v = float(speeds[index])


class CharbonneauTrafficSystem(BaseSystem):
    """Charbonneau's traffic system.

    Random braking of single drivers sets off traffic jams. Cars on a one-way road start at rest with random spacings
    between 3 and 17. Every step, each driver brakes by 3 when the car ahead is closer than the safe distance and
    accelerates by 1 otherwise, within the speed limit. Each driver then brakes by 3 with a probability, independently
    of the others, and then every car moves by its speed. The system has the group `cars` of positions `x`, speeds `v`,
    and ranks `rank`.

    Args:
        n_cars:
            The number of cars.

        probability:
            The probability that each driver brakes at random in a step.

        safe_distance:
            The distance to the car ahead below which drivers brake.

        speed_limit:
            The largest speed.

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
        - Charbonneau 2017
    """

    _topics = ('traffic', 'jams', 'agents', 'avalanches', 'stochastic')

    def __init__(
        self,
        *,
        n_cars: int = 100,
        probability: float = 0.1,
        safe_distance: float = 5.0,
        speed_limit: float = 10.0,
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
        self.n_cars = n_cars
        self.probability = probability
        self.safe_distance = safe_distance
        self.speed_limit = speed_limit

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        positions = np.cumsum(rng.uniform(3.0, 17.0, self.n_cars))
        cars = MotoristElement(
            'cars',
            x=positions,
            v=np.zeros(self.n_cars),
            rank=np.arange(self.n_cars, dtype=float),
            n_members=self.n_cars,
        )
        adjust = SafeDistanceInteraction(
            'adjust',
            target='cars',
            safe_distance=self.safe_distance,
            speed_limit=self.speed_limit,
        )
        return System(
            self.label,
            elements=[cars],
            interactions=[
                adjust,
                CarelessBrakingInteraction('braking', cars='cars', probability=self.probability),
            ],
        )


SYSTEM = 'charbonneau_traffic'

system = CharbonneauTrafficSystem(probability=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=200)

# %%
# Jams travel backwards
# ---------------------
# In the space-time diagram every car is a line rising to the right, and slow cars are dark. Jams should show as dark
# bands that drift to the left, against the traffic, as cars leave a jam at its front and join it at its back. Since
# every driver brakes at random, the mean speed over the second half of the run stays well below the limit of 10.

frames = range(len(trajectory.times))
positions = np.array([trajectory.get_agents('cars', frame).values['x'] for frame in frames])
speeds = np.array([trajectory.get_agents('cars', frame).values['v'] for frame in frames])
times = np.repeat(np.asarray(trajectory.times)[:, None], positions.shape[1], axis=1)
fig, ax = plt.subplots(figsize=(8, 5))
points = ax.scatter(positions, times, c=speeds, s=0.5, cmap='viridis')
ax.set_xlabel('position along the road')
ax.set_ylabel('step')
ax.set_title(f'Jams drift backwards while the cars drive on, mean speed {speeds[100:].mean():.2f}')
fig.colorbar(points, label='speed')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its cars keep their order and distance, random braking
# jams a crowded road at the rate of its probability, the rule matches the one by hand, and unknown modes are refused.


def _ordered(trajectory, frame):
    """Return the positions and the speeds of the cars at a frame, sorted by rank."""
    snapshot = trajectory.get_agents('cars', frame)
    order = np.argsort(snapshot.values['rank'])
    return snapshot.values['x'][order], snapshot.values['v'][order]


def _mean_speed(trajectory, start, stop):
    """Return the mean speed of the cars over the frames from `start` to `stop`."""
    return float(np.mean([trajectory.get_agents('cars', frame).values['v'].mean() for frame in range(start, stop + 1)]))


check_system(CharbonneauTrafficSystem(probability=0.1, random_state=0))

# Check that cars never pass each other or come closer than one unit, and that random braking stops some cars.
trajectory = CharbonneauTrafficSystem(n_cars=50, random_state=0).prepare().simulate(horizon=100)
snapshot = trajectory.get_agents('cars', 100)
order = np.argsort(snapshot.values['rank'])
assert np.diff(snapshot.values['x'][order]).min() >= 1.0 - 1e-9
assert snapshot.values['v'].min() < snapshot.values['v'].max()

# Check that each driver brakes with the probability, so a crowded road averages below 9.5 in its late frames.
crowded = CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1)
trajectory = crowded.prepare().simulate(horizon=3000)
assert _mean_speed(trajectory, 2000, 3000) < 9.5

# Check that braking one random driver per step keeps the mean speed of the crowded road above 9.9.
components = CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1).prepare().system_
trajectory = components.set_params(braking__mode='single', random_state=1).prepare().simulate(horizon=3000)
assert _mean_speed(trajectory, 2000, 3000) > 9.9

# Check that without random braking no car passes another and the cars with a free road reach the limit.
trajectory = CharbonneauTrafficSystem(n_cars=30, probability=0.0, random_state=0).prepare().simulate(horizon=200)
for frame in range(201):
    x, _ = _ordered(trajectory, frame)
    assert np.diff(x).min() >= 1.0 - 1e-9
x, v = _ordered(trajectory, 200)
free = np.append(np.diff(x) >= 5.0 + 10.0, True)
assert free.any()
np.testing.assert_array_equal(v[free], 10.0)

# Check that 200 drivers with the probability 0.1 brake at random about 20 times per step.
busy = CharbonneauTrafficSystem(n_cars=200, probability=0.1, safe_distance=0.5, random_state=0)
trajectory = busy.prepare().simulate(horizon=1000)
counts = []
for frame in range(1000):
    _, before = _ordered(trajectory, frame)
    _, after = _ordered(trajectory, frame + 1)
    counts.append(np.count_nonzero(after < np.minimum(before + 1.0, 10.0)))
assert math.isclose(np.mean(counts), 20.0, abs_tol=2.0)

# Check that three cars without random braking follow the speed rule and the gap as computed by hand.
cars = MotoristElement('cars', x=[0.0, 4.0, 20.0], v=[5.0, 5.0, 5.0], rank=[0.0, 1.0, 2.0], n_members=3)
adjust = SafeDistanceInteraction('adjust', target='cars')
braking = CarelessBrakingInteraction('braking', cars='cars', probability=0.0)
trajectory = System(elements=[cars], interactions=[adjust, braking], random_state=0).prepare().simulate(horizon=2)
np.testing.assert_allclose(_ordered(trajectory, 1), [[2.0, 10.0, 26.0], [2.0, 6.0, 6.0]])
np.testing.assert_allclose(_ordered(trajectory, 2), [[5.0, 17.0, 33.0], [3.0, 7.0, 7.0]])

# Check that 300 cars run 5000 steps with the cars in order and at least the gap apart.
trajectory = CharbonneauTrafficSystem(n_cars=300, random_state=0).prepare().simulate(horizon=5000)
for frame in range(5001):
    x, _ = _ordered(trajectory, frame)
    assert np.diff(x).min() >= 1.0 - 1e-9

# Check that a mode other than one driver at a time or every driver is refused.
cars = MotoristElement('cars', x=[0.0, 5.0], rank=[0.0, 1.0], n_members=2)
adjust = SafeDistanceInteraction('adjust', target='cars')
braking = CarelessBrakingInteraction('braking', cars='cars', mode='bogus')
with expect_error(ValidationError, 'mode'):
    System(elements=[cars], interactions=[adjust, braking]).prepare()
