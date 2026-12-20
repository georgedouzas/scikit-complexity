"""
# Ring-road driver agents

Thirty drivers on a circular highway accelerate towards the speed limit, but every speed carries a small random error,
and a driver who would reach the car ahead stops dead. Those stops set off jams that never clear, so the traffic never
reaches the speed limit.
"""

# %%
# The example builds `RingRoadDriversSystem` with 30 cars on a ring of 1000, the speed limit 40, and speed errors up
# to 2%, and runs for 300 steps. The road is 1000 long and 1 wide, so the blueprint frames the whole road with a
# margin above and below it and draws the cars as large dots, which bunch together where a jam holds them.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import SimulationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

ROAD_WIDTH = 1.0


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


class RingRoadDriversSystem(BaseSystem):
    """Drivers on a circular highway.

    Small random errors of speed set off traffic jams. The cars start at rest, equally spaced. Every driver accelerates
    by 1 per step up to the speed limit, the speed takes a random relative error of up to `eps`, and a speed that would
    reach the car ahead becomes 0. The system has the group `drivers` of speeds `speed` on a ring road of length
    `length`.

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
    """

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


SYSTEM = 'ring_road_drivers'

road = rrb.Spatial2DView(
    origin='/drivers',
    name='ring road',
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 1000.0), y_range=(-150.0, 150.0)),
    overrides={'drivers': rr.Points2D.from_fields(radii=9.0).visualizer()},
)
blueprint = rrb.Blueprint(
    road,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = RingRoadDriversSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(301.0))

# %%
# Jams keep the traffic slow
# --------------------------
# On a sparse ring of 10 cars the gaps are wide enough to absorb the speed errors, so the mean speed should reach the
# speed limit 40. With 30 or 60 cars, drivers keep stopping behind the car ahead, so the mean speed should level off
# far below the limit, lower for more cars.

fig, ax = plt.subplots(figsize=(7, 4.5))
for n_cars in (10, 30, 60):
    run = RingRoadDriversSystem(n_cars=n_cars, random_state=1).prepare().simulate(horizon=np.arange(301.0))
    speeds = [run.get_agents('drivers', frame).values['speed'].mean() for frame in range(len(run.times))]
    ax.plot(run.times, speeds, label=f'{n_cars} cars')
ax.axhline(40.0, color='black', linestyle='--', linewidth=0.8, label='speed limit')
ax.set_xlabel('step')
ax.set_ylabel('mean speed')
ax.set_title('Speed errors set off jams that keep traffic slow')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, sparse drivers without errors reach the speed limit while
# errors of speed jam a denser road, and the drivers stay on the ring of the width of the space.

check_system(RingRoadDriversSystem(random_state=0))

# Check that sparse drivers without errors reach the speed limit, and errors of speed jam a denser road.
for n_cars, eps, free in [(20, 0.0, True), (30, 0.02, False)]:
    trajectory = RingRoadDriversSystem(n_cars=n_cars, eps=eps, random_state=0).prepare().simulate(horizon=100)
    speeds = trajectory.get_agents('drivers', 100).values['speed']
    assert math.isclose(speeds.min(), 40.0, rel_tol=1e-6) == free

# Check that drivers keep no road length of their own and stay on the ring of the width of the space.
built = RingRoadDriversSystem(n_cars=10, length=500.0).prepare().system_
assert 'road_length' not in built.elements[0].get_params()
trajectory = built.set_params(random_state=0).prepare().simulate(horizon=100)
positions = np.concatenate([trajectory.get_agents('drivers', frame).locations[:, 0] for frame in range(101)])
assert positions.min() >= 0.0
assert positions.max() < 500.0
