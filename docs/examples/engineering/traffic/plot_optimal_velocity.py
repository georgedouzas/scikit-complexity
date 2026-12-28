"""
# Optimal velocity system

Twenty cars start in uniform flow on a ring road, with one car slightly displaced. The uniform flow is unstable: the
small disturbance grows into a stop-and-go wave, where cars alternately crawl through a jam and race to the next.
"""

# %%
# The example builds `OptimalVelocitySystem` with 20 cars on a ring of length 40, the sensitivity `a = 1`, and the
# safety distance `hc = 2`, so that the uniform headway 2 is unstable, and runs for 200 time units. The blueprint shows
# the speeds of all cars in one time series view, without a legend.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import tanh

from shared.checks import check_system
from shared.engineering.traffic import CarElement, OptimalVelocityInteraction
from shared.engineering.traffic_rings import get_ring_positions
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class OptimalVelocitySystem(BaseSystem):
    """The optimal velocity system of cars on a ring road.

    Uniform flow breaks into stop-and-go waves. Car `i` relaxes its speed towards the optimal velocity of its headway
    `h`, `x_i'' = a (V(h) - x_i')` with `V(h) = V0 (tanh(h - hc) + tanh(hc))`. Uniform flow with headway
    `b = length / n_cars` is unstable when `V'(b) > a / 2`, and then a jam forms that moves against the direction of
    travel. The cars are one group, and the headway of car `i` is the distance along the ring to member `i + 1`. The
    system has the group `cars` of positions `cars.x` and speeds `cars.x'`, car `i + 1` ahead of car `i`.

    Args:
        n_cars:
            The number of cars.

        length:
            The length of the ring road.

        a:
            The sensitivity of drivers.

        V0:
            The scale of the optimal velocity, which tends to `V0 (1 + tanh(hc))` on an empty road.

        hc:
            The headway at which the optimal velocity changes fastest.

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
        - Bando et al. 1995
        - Chowdhury, Santen, and Schadschneider 2000
    """

    _topics = ('traffic', 'jams', 'ode', 'car following')

    def __init__(
        self,
        *,
        n_cars: int = 20,
        length: float = 40.0,
        a: float = 1.0,
        V0: float = 1.0,
        hc: float = 2.0,
        perturbation: float = 0.1,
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
        self.a = a
        self.V0 = V0
        self.hc = hc
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        headway = self.length / self.n_cars
        speed = self.V0 * (np.tanh(headway - self.hc) + np.tanh(self.hc))
        cars = CarElement(
            'cars',
            get_ring_positions(self.n_cars, self.length, self.perturbation),
            values={"x'": float(speed)},
            n_members=self.n_cars,
            space=ContinuousSpace(extent=(self.length,)),
        )
        following = OptimalVelocityInteraction(
            'follow',
            target='cars',
            a=self.a,
            V0=self.V0,
            hc=self.hc,
            road_length=self.length,
        )
        return System(self.label, components=[cars, following])


SYSTEM = 'optimal_velocity'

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
system = OptimalVelocitySystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Instability of uniform flow
# ---------------------------
# With `V(h) = V0 (tanh(h - hc) + tanh(hc))`, uniform flow at the headway `b` is unstable when `V'(b) > a / 2`. At
# `b = hc = 2`, `V'(b) = V0 = 1 > 0.5`, so the spread of speeds should grow from the initial disturbance and saturate
# in a stop-and-go wave. A ring with a larger headway, where `V'(b) < a / 2`, should instead return to uniform flow.

stable = OptimalVelocitySystem(length=80.0).prepare().simulate(horizon=np.arange(201))
fig, (spread, cycle) = plt.subplots(1, 2, figsize=(10, 4))
spread.semilogy(trajectory.times, trajectory.get_values("cars.x'").std(axis=1) + 1e-12, label='headway 2, unstable')
spread.semilogy(stable.times, stable.get_values("cars.x'").std(axis=1) + 1e-12, label='headway 4, stable')
spread.set_xlabel('time')
spread.set_ylabel('spread of speeds')
spread.set_title('The disturbance grows or decays')
spread.legend()
headways = np.mod(np.roll(trajectory.get_values('cars.x'), -1, axis=1) - trajectory.get_values('cars.x'), 40.0)
late = trajectory.times > 150
cycle.plot(
    headways[late].ravel(),
    trajectory.get_values("cars.x'")[late].ravel(),
    '.',
    markersize=2,
    label='all cars, t > 150',
)
grid = np.linspace(0.0, 5.0, 200)
cycle.plot(grid, np.tanh(grid - 2.0) + np.tanh(2.0), color='black', label='V(h)')
cycle.set_xlabel('headway h')
cycle.set_ylabel('speed v')
cycle.set_title('Stop-and-go loop around V(h)')
cycle.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its uniform flow breaks into a jam that moves backwards
# above the critical density and stays uniform below it, and its one group of cars runs as one car per element.


class _PerCarVelocityInteraction(Interaction):
    """Optimal velocity of one car behind the car ahead, for the ring of one element per car."""

    def __init__(self, label: str, *, leader: Role, follower: Role, a=1.0, V0=1.0, hc=2.0, offset=0.0) -> None:
        super().__init__(label)
        self.leader = leader
        self.follower = follower
        self.a = a
        self.V0 = V0
        self.hc = hc
        self.offset = offset

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the per car velocity interaction."""
        super()._prepare(context)
        s = context
        t, leader, follower = s.get_value('time'), s.get_value(f'{self.leader}.x'), s.get_value(f'{self.follower}.x')
        optimal = s.get_value('V0') * (
            tanh(leader - follower + s.get_value('offset') - s.get_value('hc')) + tanh(s.get_value('hc'))
        )
        self.laws_ = [DynamicLaw(target=follower.diff(t, 2), rate=s.get_value('a') * (optimal - follower.diff(t)))]


def _cars(trajectory, n_cars, variable):
    """Return a variable of every car as an array of shape (frames, cars)."""
    return np.array([trajectory.get_values(f'car_{index}.{variable}') for index in range(n_cars)]).T


def _per_car(system, interaction):
    """Return the ring road of a group of cars rebuilt as one element and one interaction per car."""
    cars, following = system.components[0], system.components[1]
    n_cars, road = cars.n_members, following.road_length
    speeds = np.broadcast_to((cars.values or {}).get("x'", 0.0), n_cars)
    elements = [
        CarElement(f'car_{index}', cars.x[index], values={"x'": float(speeds[index])}) for index in range(n_cars)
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


check_system(OptimalVelocitySystem())

# Check that uniform flow above the critical density breaks into a stop-and-go wave that moves backwards.
n_cars, length = 12, 24.0
trajectory = OptimalVelocitySystem(n_cars=n_cars, length=length).prepare().simulate(horizon=np.arange(151.0))
positions, speeds = trajectory.get_values('cars.x'), trajectory.get_values("cars.x'")
assert np.ptp(speeds[0]) < 0.01
assert speeds[-1].min() < 0.2
assert speeds[-1].max() > 1.5
jam = np.array([positions[frame, np.argmin(speeds[frame])] % length for frame in range(100, 151)])
shifts = (np.diff(jam) + length / 2) % length - length / 2
assert shifts.sum() < -5.0
assert speeds[100:].mean() > 0.5

# Check that a perturbed uniform flow with large headways relaxes back to uniform flow.
n_cars, length = 8, 32.0
trajectory = OptimalVelocitySystem(n_cars=n_cars, length=length).prepare().simulate(horizon=np.arange(81.0))
assert np.ptp(trajectory.get_values("cars.x'")[-1]) < 0.01

# Check that a ring road holds one group and one interaction whatever the number of cars.
built = OptimalVelocitySystem(n_cars=50).prepare().system_
assert [element.n_members for element in built.components[:1]] == [50]
assert len(built.components[1:2]) == 1
trajectory = built.simulate(horizon=np.arange(3.0))
assert trajectory.get_values('cars.x').shape == trajectory.get_values("cars.x'").shape == (3, 50)

# Check that the ring road of one group runs as the ring of one element and one interaction per car.
_check_one_interaction_per_car(OptimalVelocitySystem, _PerCarVelocityInteraction, 200.0)
