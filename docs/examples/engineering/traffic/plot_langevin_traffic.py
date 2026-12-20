"""
# Langevin car-following toward a density-dependent speed

Fifty cars drive around a ring road at the density 0.5. The speeds of all cars fluctuate in a narrow band around the
desired speed 0.5 of that density, so the cars keep flowing at about half the free speed.
"""

# %%
# The cars start evenly spaced at the desired speed `u(rho) = 1 - rho`, relax to it at the rate `gamma = 3`, and feel
# noise of intensity `D1 rho` with `D1 = 0.05`, where `rho` is the inverse headway. The blueprint shows the speeds of
# all cars on the range from standstill to the free speed, without a legend.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.engineering.traffic import CarElement
from shared.engineering.traffic_rings import LangevinDrivingInteraction
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

LANGEVIN_TRAFFIC_SOLVER = SDESolver(dt=0.01)


class LangevinTrafficSystem(BaseSystem):
    """Cars on a ring road whose speeds relax with noise towards a desired speed.

    The local density sets the desired speed. Car `i` follows `dv_i = -gamma (v_i - u(rho_i)) dt + sqrt(2 D(rho_i)) dW`
    with the desired speed `u(rho) = u0 (1 - rho / rho_max)` and the noise intensity `D(rho) = D1 rho`, where the local
    density `rho_i` is the inverse of the headway to the car ahead. Cars start evenly spaced at the speed `u(rho)` of
    the mean density `rho = n_cars / length`. The mean speed stays at `u(rho)`, so the mean flow follows the fundamental
    diagram `rho u(rho)`, and the speeds fluctuate with the variance `D1 rho / gamma`. The uniform flow is linearly
    stable while `u0 rho^2 / rho_max < gamma / 2`, as for the optimal velocity system. Strong noise lets cars pass each
    other, and the headway of a car that has passed the car ahead wraps around the ring.

    The system has the group `cars` of positions `cars.x` and speeds `cars.x'`, car `i + 1` ahead of car `i`.

    Args:
        n_cars:
            The number of cars.

        length:
            The length of the ring road.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density, at which the desired speed vanishes.

        D1:
            The noise intensity per unit density.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
    """

    _topics = ('traffic', 'sde', 'langevin', 'car following')

    def __init__(
        self,
        *,
        n_cars: int = 50,
        length: float = 100.0,
        gamma: float = 3.0,
        u0: float = 1.0,
        rho_max: float = 1.0,
        D1: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LANGEVIN_TRAFFIC_SOLVER,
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
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        density = self.n_cars / self.length
        positions = np.arange(self.n_cars) * self.length / self.n_cars
        cars = CarElement(
            'cars',
            positions,
            values={"x'": np.full(self.n_cars, self.u0 * (1 - density / self.rho_max))},
            n_members=self.n_cars,
            space=ContinuousSpace(extent=(self.length,)),
        )
        driving = LangevinDrivingInteraction(
            'drive',
            target='cars',
            gamma=self.gamma,
            u0=self.u0,
            rho_max=self.rho_max,
            D1=self.D1,
            road_length=self.length,
        )
        return System(self.label, elements=[cars], interactions=[driving])


SYSTEM = 'langevin_traffic'

speeds = rrb.TimeSeriesView(
    origin="/cars/x\\'",
    name='speeds',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
    axis_y=rrb.ScalarAxis(range=(0.0, 1.0)),
    plot_legend=rrb.PlotLegend(visible=False),
)
blueprint = rrb.Blueprint(
    speeds,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = LangevinTrafficSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# The fundamental diagram and the speed fluctuations
# ---------------------------------------------------
# Every car relaxes to `u(rho)`, so the mean flow of a ring road should follow the fundamental diagram `rho u(rho)`,
# and the speeds of an Ornstein-Uhlenbeck process with the noise intensity `D1 rho` should have the variance
# `D1 rho / gamma` if the headways were fixed. Short runs at several densities should match the fundamental diagram,
# and the speed variance should follow the line at low densities and rise above it at high densities, where the
# fluctuating headways add to the noise.

gamma, D1, length = 3.0, 0.05, 100.0
densities = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
flows, variances = [], []
for density in densities:
    cars = LangevinTrafficSystem(n_cars=round(density * length), length=length, gamma=gamma, D1=D1, random_state=1)
    run = cars.prepare().simulate(horizon=np.arange(101.0))
    speeds = run.get_values("cars.x'")
    flows.append(density * speeds[25:].mean())
    variances.append(speeds[25:].var())
grid = np.linspace(0.0, 1.0, 100)
fig, (diagram, noise) = plt.subplots(1, 2, figsize=(10, 4))
diagram.plot(grid, grid * (1 - grid), color='black', label='rho u(rho)')
diagram.plot(densities, flows, 'o', label='simulation')
diagram.set_xlabel('density rho')
diagram.set_ylabel('flow')
diagram.set_title('Fundamental diagram')
diagram.legend()
noise.plot(grid, D1 * grid / gamma, color='black', label='D1 rho / gamma')
noise.plot(densities, variances, 'o', label='simulation')
noise.set_xlabel('density rho')
noise.set_ylabel('speed variance')
noise.set_title('Speed fluctuations grow with the density')
noise.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the mean speed of its cars is the desired speed of
# their density, with a variance of the speeds of `D1 rho / gamma`.

check_system(LangevinTrafficSystem())

# Check that the mean speed is the desired speed of the density and the speed variance is `D1 rho / gamma`.
gamma, D1, density = 3.0, 0.05, 0.5
built = LangevinTrafficSystem(n_cars=50, length=100.0, gamma=gamma, D1=D1).prepare().system_
trajectory = built.set_params(random_state=0).prepare().simulate(horizon=np.arange(201.0))
speeds = trajectory.get_values("cars.x'")[50:]
assert abs(speeds.mean() - (1 - density)) < 0.02
assert abs(speeds.var() / (D1 * density / gamma) - 1) < 0.2
