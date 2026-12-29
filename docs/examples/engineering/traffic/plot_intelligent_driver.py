"""
# Intelligent driver

Twenty cars start at rest on a ring road and accelerate together. Each keeps a safe time gap to the car ahead, so the
platoon settles at the one speed where the gap that the ring leaves to every car equals the desired gap at that
speed.
"""

# %%
# The example builds `IntelligentDriverSystem` with 20 cars of length 5 on a ring of 500 m, the desired speed 30 m/s,
# and the time gap 1.5 s, and runs for 100 s. The blueprint shows the speeds of all cars in one time series view,
# without a legend.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system
from shared.engineering.traffic import CarElement, OptimalVelocityInteraction
from shared.engineering.traffic_rings import get_ring_positions
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import shift_member
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class IntelligentDriverInteraction(Interaction):
    """Acceleration of every car of a ring road by the intelligent driver system.

    The acceleration depends on its speed and the car ahead. The speed `v = x'` follows
    `v' = a (1 - (v / v0)^δ - (s*(v, Δv) / (h - l))^2)`, with the desired gap `s* = s0 + v T + v Δv / (2 sqrt(a b))`,
    the approach rate `Δv` to the next car, and the headway `h` less the car length `l`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of cars, in the order they drive.

        v0:
            The desired speed.

        T:
            The safe time headway.

        a:
            The largest acceleration.

        b:
            The comfortable deceleration.

        s0:
            The jam distance.

        delta:
            The acceleration exponent.

        length:
            The length of a car.

        road_length:
            The length of the ring road.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        v0: Annotated[float, RealSet.open(0, oo)] = 30.0,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b: Annotated[float, RealSet.open(0, oo)] = 1.5,
        s0: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        delta: Annotated[float, RealSet.open(0, oo)] = 4.0,
        length: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        road_length: Annotated[float, RealSet.open(0, oo)] = 500.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.v0 = v0
        self.T = T
        self.a = a
        self.b = b
        self.s0 = s0
        self.delta = delta
        self.length = length
        self.road_length = road_length

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the intelligent driver system.

        Args:
            context:
                The namespace of the cars, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        v = x.diff(t)
        gap = (
            s.get_value('s0')
            + v * s.get_value('T')
            + v * (v - shift_member(v, 1)) / (2 * sqrt(s.get_value('a') * s.get_value('b')))
        )
        headway = OptimalVelocityInteraction._get_headway(x, s.get_value('road_length'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=s.get_value('a')
                * (
                    1 - (v / s.get_value('v0')) ** s.get_value('delta') - (gap / (headway - s.get_value('length'))) ** 2
                ),
            ),
        ]


class IntelligentDriverSystem(BaseSystem):
    """The intelligent driver system of cars on a ring road.

    Car `i` of speed `v = x'` accelerates as `v' = a (1 - (v / v0)^δ - (s* / s)^2)` with the gap `s` to the car ahead
    and the desired gap `s* = s0 + v T + v Δv / (2 sqrt(a b))`, where `Δv` is the speed difference to the car ahead.
    Cars start at rest. The cars are one group, and the car ahead of car `i` is member `i + 1` along the ring. The
    system has the group `cars` of positions `cars.x` and speeds `cars.x'`, car `i + 1` ahead of car `i`.

    Args:
        n_cars:
            The number of cars.

        length:
            The length of the ring road.

        v0:
            The desired speed.

        T:
            The safe time headway.

        a:
            The largest acceleration.

        b:
            The comfortable deceleration.

        s0:
            The jam distance.

        delta:
            The acceleration exponent.

        car_length:
            The length of a car, subtracted from the headway to give the gap.

        perturbation:
            The forward shift of the first car from uniform spacing.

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
        - Treiber, Hennecke, and Helbing 2000
        - Chowdhury, Santen, and Schadschneider 2000
    """

    _topics = ('traffic', 'jams', 'ode', 'car following')

    def __init__(
        self,
        *,
        n_cars: int = 20,
        length: float = 500.0,
        v0: float = 30.0,
        T: float = 1.5,
        a: float = 1.0,
        b: float = 1.5,
        s0: float = 2.0,
        delta: float = 4.0,
        car_length: float = 5.0,
        perturbation: float = 1.0,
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
        self.v0 = v0
        self.T = T
        self.a = a
        self.b = b
        self.s0 = s0
        self.delta = delta
        self.car_length = car_length
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        cars = CarElement(
            'cars',
            get_ring_positions(self.n_cars, self.length, self.perturbation),
            n_members=self.n_cars,
            space=ContinuousSpace(extent=(self.length,)),
        )
        following = IntelligentDriverInteraction(
            'follow',
            target='cars',
            v0=self.v0,
            T=self.T,
            a=self.a,
            b=self.b,
            s0=self.s0,
            delta=self.delta,
            length=self.car_length,
            road_length=self.length,
        )
        return System(self.label, components=[cars, following])


SYSTEM = 'intelligent_driver'

speeds = rrb.TimeSeriesView(
    origin="/cars/x\\'",
    name='speeds',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
    plot_legend=rrb.PlotLegend(visible=False),
)
blueprint = rrb.Blueprint(
    speeds,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = IntelligentDriverSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# The equilibrium speed of the ring
# ---------------------------------
# In uniform flow the acceleration vanishes when `1 - (v / v0)^delta = ((s0 + v T) / s)^2`, with the gap
# `s = length / n_cars - car_length`. Rings with more cars leave smaller gaps, so the final speed should fall with the
# number of cars and match the root of that equation.

v0, T, s0, delta, car_length, length = 30.0, 1.5, 2.0, 4.0, 5.0, 500.0


def equilibrium(gap):
    """Return the speed at which the desired gap equals the gap."""
    return brentq(lambda v: 1 - (v / v0) ** delta - ((s0 + v * T) / gap) ** 2, 0.0, v0)


counts = np.arange(10, 61, 5)
finals = [
    IntelligentDriverSystem(n_cars=int(n)).prepare().simulate(horizon=np.arange(201.0)).get_values("cars.x'")[-1].mean()
    for n in counts
]
grid = np.arange(10, 61)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(grid, [equilibrium(length / n - car_length) for n in grid], color='black', label='equilibrium of the IDM')
ax.plot(counts, finals, 'o', label='simulation, mean speed at 200 s')
ax.set_xlabel('number of cars on the ring')
ax.set_ylabel('speed (m/s)')
ax.set_title('Denser rings settle at lower speeds')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its cars at low density reach the equilibrium speed of
# their gap, and its one group of cars runs as one car per element.


class _PerCarDriverInteraction(Interaction):
    """Intelligent driver of one car behind the car ahead, for the ring of one element per car."""

    def __init__(
        self,
        label: str,
        *,
        leader: Role,
        follower: Role,
        v0=30.0,
        T=1.5,
        a=1.0,
        b=1.5,
        s0=2.0,
        delta=4.0,
        length=5.0,
        offset=0.0,
    ) -> None:
        super().__init__(label)
        self.leader = leader
        self.follower = follower
        self.v0 = v0
        self.T = T
        self.a = a
        self.b = b
        self.s0 = s0
        self.delta = delta
        self.length = length
        self.offset = offset

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the per car driver interaction."""
        super()._prepare(context)
        s = context
        t, leader, follower = s.get_value('time'), s.get_value(f'{self.leader}.x'), s.get_value(f'{self.follower}.x')
        v, ahead = follower.diff(t), leader.diff(t)
        gap = (
            s.get_value('s0') + v * s.get_value('T') + v * (v - ahead) / (2 * sqrt(s.get_value('a') * s.get_value('b')))
        )
        headway = leader - follower + s.get_value('offset') - s.get_value('length')
        self.laws_ = [
            DynamicLaw(
                target=follower.diff(t, 2),
                rate=s.get_value('a') * (1 - (v / s.get_value('v0')) ** s.get_value('delta') - (gap / headway) ** 2),
            ),
        ]


def _cars(trajectory, n_cars, variable):
    """Return a variable of every car as an array of shape (frames, cars)."""
    return np.array([trajectory.get_values(f'car_{index}.{variable}') for index in range(n_cars)]).T


def _per_car(system, interaction):
    """Return the ring road of a group of cars rebuilt as one element and one interaction per car."""
    cars, following = system.components[0], system.components[1]
    n_cars, road = cars.n_members, following.road_length
    speeds = np.broadcast_to((cars.values or {}).get("x'", 0.0), n_cars)
    elements = [
        CarElement(f'car_{index}', cars.x[index], states={"x'": float(speeds[index])}) for index in range(n_cars)
    ]
    settings = {
        key: value for key, value in following.get_params().items() if key not in {'label', 'target', 'road_length'}
    }
    interactions = [
        interaction(
            f'follow_{index}',
            leader=f'car_{(index + 1) % n_cars}',
            follower=f'car_{index}',
            offset=road if index == n_cars - 1 else 0.0,
            **settings,
        )
        for index in range(n_cars)
    ]
    return System(components=[*elements, *interactions], solver=ScipyODESolver(method='RK45'))


def _check_one_interaction_per_car(factory, interaction, until):
    """Check that the ring road of one group runs as the ring of one element and one interaction per car under RK45."""
    system = factory(n_cars=20).prepare().system_
    group = (
        system.set_params(solver=ScipyODESolver(method='RK45'))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + 1.0 / 2, 1.0))
    )
    per_car = _per_car(system, interaction).prepare().simulate(horizon=np.arange(0.0, until + 1.0 / 2, 1.0))
    for variable in ('x', "x'"):
        np.testing.assert_allclose(
            group.get_values(f'cars.{variable}'),
            _cars(per_car, 20, variable),
            rtol=1e-8,
            atol=1e-12,
        )


check_system(IntelligentDriverSystem())

# Check that cars at low density reach the equilibrium speed of their gap, `s = s*(v) / sqrt(1 - (v / v0)^4)`.
trajectory = IntelligentDriverSystem(n_cars=10, length=250.0).prepare().simulate(horizon=np.arange(101.0))
speed = trajectory.get_values("cars.x'")[-1].mean()
gap = 250.0 / 10 - 5.0
assert math.isclose(gap, (2.0 + speed * 1.5) / math.sqrt(1 - (speed / 30.0) ** 4), rel_tol=1e-3)

# Check that the ring road of one group runs as the ring of one element and one interaction per car.
_check_one_interaction_per_car(IntelligentDriverSystem, _PerCarDriverInteraction, 100.0)
