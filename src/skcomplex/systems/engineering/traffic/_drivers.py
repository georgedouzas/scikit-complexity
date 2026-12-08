"""Driver agents: cars whose drivers choose their speed.

The speed depends on the distance to the car ahead.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import SimulationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

ROAD_WIDTH = 1.0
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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import MotoristElement
        >>> MotoristElement('cars', x=[0.0, 10.0, 20.0], n_members=3).n_members
        3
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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import SafeDistanceInteraction
        >>> SafeDistanceInteraction('adjust', target='cars').target
        'cars'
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


class DriverView(AgentViewProtocol, Protocol):
    """View of a driver on a ring road, with its states as attributes."""

    speed: float
    rank: float


class DriverElement(Element):
    """Driver on a ring road who accelerates as much as allowed.

    The driver stops when the speed would cause a collision, by the rule of `RingRoadDrivingInteraction`.

    Args:
        label:
            The label of the agent or group.

        speed:
            The speed.

        rank:
            The order of the car along the ring.

        values:
            Further values by name, such as the position `x` and `y` of every driver on the road.

        n_members:
            The number of drivers, or `None` for one.

        space:
            The road, a continuous space whose axes `x` and `y` place the drivers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import DriverElement
        >>> DriverElement('drivers', values={'x': [0.0, 10.0], 'y': 0.5}, n_members=2).n_members
        2
    """

    _visual = ('agents', {'color_by': 'speed'})

    def __init__(
        self,
        label: str,
        *,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        rank: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.speed = speed
        self.rank = rank


class RingRoadDrivingInteraction(Interaction):
    """Driving rule of the drivers on a ring road.

    The speed of a driver changes by its acceleration, bounded by `min_acc` and `max_acc`, is multiplied by a random
    factor between `1 - eps` and `1 + eps`, and stays between 0 and the speed limit. A speed larger than the distance to
    the car ahead becomes 0. The car then moves along the ring by its speed, and the ring is as long as the width of
    the space.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of drivers.

        acceleration:
            The acceleration every driver chooses.

        min_acc:
            The largest braking, as a negative acceleration.

        max_acc:
            The largest acceleration.

        speed_limit:
            The largest speed.

        eps:
            The relative amplitude of the random error of speed.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import RingRoadDrivingInteraction
        >>> RingRoadDrivingInteraction('drive', target='drivers').target
        'drivers'
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        acceleration: float = 1.0,
        min_acc: float = -10.0,
        max_acc: float = 1.0,
        speed_limit: Annotated[float, RealSet.open(0, oo)] = 40.0,
        eps: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.acceleration = acceleration
        self.min_acc = min_acc
        self.max_acc = max_acc
        self.speed_limit = speed_limit
        self.eps = eps

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the driving rule of every driver.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._drive)]

    def _drive(self, agent: DriverView, system: SystemView) -> None:
        """Choose the speed from the distance to the car ahead and move along the ring.

        Args:
            agent:
                The driver.

            system:
                The system.
        """
        cars = cast(list[DriverView], system.get_agents(self.target))
        if system.dimensions is None:
            error_msg = 'Drivers move along a ring road, a continuous space with an extent.'
            raise SimulationError(error_msg)
        length = system.dimensions[0]
        ahead = self._get_car_ahead(agent, system, len(cars))
        x, y = RingRoadDrivingInteraction._get_position(agent)
        distance = (RingRoadDrivingInteraction._get_position(ahead)[0] - x) % length if ahead is not None else length
        acceleration = min(
            max(system.get_parameter('acceleration'), system.get_parameter('min_acc')),
            system.get_parameter('max_acc'),
        )
        eps = system.get_parameter('eps')
        speed = (agent.speed + acceleration) * system.random_state.uniform(1 - eps, 1 + eps)
        speed = min(max(speed, 0.0), system.get_parameter('speed_limit'))
        agent.speed = 0.0 if speed > distance else speed
        agent.move_to(((x + agent.speed) % length, y))

    @staticmethod
    def _get_position(agent: AgentViewProtocol) -> tuple[float, float]:
        """Return the position of an agent in a continuous space."""
        x, y = np.asarray(agent.location, dtype=float)
        return float(x), float(y)

    def _get_car_ahead(self, agent: DriverView, system: SystemView, n_cars: int) -> DriverView | None:
        """Return the car whose rank follows the agent's rank on a road of `n_cars` cars.

        It is `None` for the last car.
        """
        rank = (int(agent.rank) + 1) % n_cars if n_cars else 0
        return next(
            (
                car
                for car in cast(list[DriverView], system.get_agents(self.target))
                if int(car.rank) == rank and car != agent
            ),
            None,
        )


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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import CarelessBrakingInteraction
        >>> CarelessBrakingInteraction('bozo', cars='cars').probability
        0.1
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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.engineering.traffic import CharbonneauTrafficSystem
        >>> CharbonneauTrafficSystem(n_cars=5, random_state=0).prepare().system_.elements[0].n_members
        5
    """

    _horizon = 100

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


class RingRoadDriversSystem(BaseSystem):
    """Drivers on a circular highway.

    Small random errors of speed set off traffic jams. The cars start at rest, equally spaced. Every driver accelerates
    by 1 per step up to the speed limit, the speed takes a random relative error of up to `eps`, and a speed that would
    reach the car ahead becomes 0. The system has the group `drivers` of speeds `speed` on a ring road of length
    `length`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_cars:
            The number of cars.

        length:
            The length of the ring road.

        eps:
            The relative amplitude of the random error of speed.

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
        - Downey 2018
        - Resnick 1994

    Examples:
        >>> from skcomplex.systems.engineering.traffic import RingRoadDriversSystem
        >>> RingRoadDriversSystem(n_cars=10).prepare().system_.space.extent[0]
        1000.0
    """

    _horizon = 100

    _topics = ('traffic', 'jams', 'agents', 'stochastic')

    def __init__(
        self,
        *,
        n_cars: int = 30,
        length: float = 1000.0,
        eps: float = 0.02,
        speed_limit: float = 40.0,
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
        self.length = length
        self.eps = eps
        self.speed_limit = speed_limit

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        positions = np.linspace(0.0, self.length, self.n_cars, endpoint=False)
        road = ContinuousSpace(extent=(self.length, ROAD_WIDTH), boundary='periodic')
        drivers = DriverElement(
            'drivers',
            rank=np.arange(self.n_cars, dtype=float),
            values={'x': positions, 'y': ROAD_WIDTH / 2},
            n_members=self.n_cars,
            space=road,
        )
        drive = RingRoadDrivingInteraction('drive', target='drivers', speed_limit=self.speed_limit, eps=self.eps)
        return System(
            self.label,
            elements=[drivers],
            interactions=[drive],
            space=road,
        )
