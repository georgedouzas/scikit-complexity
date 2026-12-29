"""
# Closed traffic density equation with a jam instability

The space-time diagram of the density on a ring road shows uniform traffic at the density 0.5 that is unstable: small
density waves grow at a preferred wavelength and form a train of dense jams separated by light traffic.
"""

# %%
# The density and the flux start uniform, with relative perturbations of `1e-4` in every cell, on a ring of length 50
# with 100 cells. The threshold density `D1 gamma rho_max^2 / u0^2` is 0.2 here, so the flow at 0.5 is unstable. The
# default blueprint draws each field of a one-dimensional lattice as a space-time diagram, with the density first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.traffic_rings import LangevinDrivingInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

TRAFFIC_DENSITY_EQUATION_SOLVER = RungeKuttaSolver(dt=0.1)


class TrafficMomentsElement(Element):
    """Density `rho` and flow `w` of Langevin traffic on a road.

    They are the first two moments of its speeds.

    Args:
        label:
            The label of the road.

        rho:
            The initial density, one value per cell or one for all.

        w:
            The initial flow, one value per cell or one for all.

        space:
            The lattice of the cells of the road, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        w: object = 0.25,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.w = w


class TrafficMomentsInteraction(Interaction):
    """Closed moment equations of the density `rho` and the flow `w` of Langevin traffic.

    They are `rho_t + w_x = (D rho_x)_x` and `w_t + (2 u w - rho u^2)_x = -gamma (w - rho u) + (D w_x)_x`, with the
    desired speed `u(rho) = u0 (1 - rho / rho_max)` and the diffusion coefficient `D = D1 rho`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the road.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density.

        D1:
            The diffusion coefficient per unit density.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        u0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the closed moment equations of the density and the flow.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        rho, w = context.get_value(f'{self.target}.rho'), context.get_value(f'{self.target}.w')
        diffusion = context.get_value('D1')
        speed = LangevinDrivingInteraction._get_target_speed(rho, context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.rho', order=1),
                rate=-divergence([w]) + laplacian(diffusion * rho**2 / 2),
            ),
            DynamicLaw(
                target=context.get_value(f'{self.target}.w', order=1),
                rate=-divergence([2 * speed * w - rho * speed**2])
                - context.get_value('gamma') * (w - rho * speed)
                + diffusion * (laplacian(rho * w) + rho * laplacian(w) - w * laplacian(rho)) / 2,
            ),
        ]


class TrafficDensityEquationSystem(BaseSystem):
    """The density and flux equations of Langevin traffic on a ring road.

    Their uniform flow breaks into jams. The density `rho` and the flux `w` of cars that relax to the desired speed
    `u(rho) = u0 (1 - rho / rho_max)` at the rate `gamma`, with the diffusion coefficient `D(rho) = D1 rho`, follow the
    moment equations `rho_t + w_x = (D rho_x)_x` and `w_t + (2 u w - rho u^2)_x = -gamma (w - rho u) + (D w_x)_x`,
    closed by expanding the velocity distribution around `u(rho)`. A long density wave of the uniform flow grows when
    the effective diffusion coefficient `D(rho) + ((rho u^2)' - (rho u)'^2) / gamma = D(rho) - rho^2 u'(rho)^2 / gamma`
    is negative, so the flow is unstable above the density `D1 gamma rho_max^2 / u0^2`, and the perturbation grows into
    dense jams. The uniform density starts with independent Gaussian perturbations of relative size `perturbation` in
    every cell, at the flux `rho u(rho)`.

    The system has the density `road.rho` and the flux `road.w`.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the ring road.

        density:
            The mean density.

        gamma:
            The relaxation rate of the speed.

        u0:
            The desired speed on an empty road.

        rho_max:
            The jam density, at which the desired speed vanishes.

        D1:
            The diffusion coefficient per unit density.

        perturbation:
            The relative standard deviation of the initial density perturbations.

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

    _topics = ('traffic', 'field', 'jams', 'instability', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 100,
        length: float = 50.0,
        density: float = 0.5,
        gamma: float = 1.0,
        u0: float = 1.0,
        rho_max: float = 1.0,
        D1: float = 0.2,
        perturbation: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TRAFFIC_DENSITY_EQUATION_SOLVER,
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
        self.length = length
        self.density = density
        self.gamma = gamma
        self.u0 = u0
        self.rho_max = rho_max
        self.D1 = D1
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        rng = check_random_state(self.random_state)
        rho = self.density * (1 + self.perturbation * rng.standard_normal(self.n_cells))
        space = LatticeSpace(self.n_cells, spacing=self.length / self.n_cells)
        road = TrafficMomentsElement('road', rho=rho, w=rho * self.u0 * (1 - rho / self.rho_max), space=space)
        moments = TrafficMomentsInteraction(
            'moments',
            target='road',
            gamma=self.gamma,
            u0=self.u0,
            rho_max=self.rho_max,
            D1=self.D1,
        )
        return System(self.label, components=[road, moments])


SYSTEM = 'traffic_density_equation'

system = TrafficDensityEquationSystem(perturbation=1e-4, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(101) * 4, observers=[observer])

# %%
# Growth rates of the density waves
# ---------------------------------
# Linearizing the moment equations around the uniform flow gives a 2x2 matrix for each wavenumber `q`, and the larger
# real part of its eigenvalues is the growth rate of the density wave. While the waves are small, the logarithm of each
# Fourier amplitude of the simulated density should grow at that rate, with the fastest growth near `q = 0.9`.

times, rho = trajectory.times, trajectory.get_values('road.rho')
length, D1, gamma, density = 50.0, 0.2, 1.0, 0.5
speed, slope = 1 - density, 1 - 2 * density
amplitudes = np.abs(np.fft.rfft(rho - rho.mean(axis=1, keepdims=True), axis=1))
wavenumbers = 2 * np.pi * np.arange(amplitudes.shape[1]) / length


def growth_rate(q: float) -> float:
    """Return the growth rate of the density wave of wavenumber `q` of the linearized moment equations."""
    diffusion = D1 * density
    matrix = np.array(
        [
            [-diffusion * q**2, -1j * q],
            [1j * q * speed**2 + gamma * slope, -2j * q * speed - gamma - diffusion * q**2],
        ],
    )
    return float(np.linalg.eigvals(matrix).real.max())


grid = np.linspace(0.01, 2.0, 200)
predicted = np.array([growth_rate(q) for q in wavenumbers])
unstable = (predicted > 0.005) & (wavenumbers > 0)
linear = (times >= 20) & (times <= 150)
measured = np.polyfit(times[linear], np.log(amplitudes[linear][:, unstable]), 1)[0]
fig, (spectrum, profile) = plt.subplots(1, 2, figsize=(10, 4))
spectrum.plot(grid, [growth_rate(q) for q in grid], color='black', label='linear theory')
spectrum.plot(wavenumbers[unstable], measured, 'o', label='simulation')
spectrum.axhline(0.0, color='grey', linewidth=0.5)
spectrum.set_xlabel('wavenumber q')
spectrum.set_ylabel('growth rate')
spectrum.set_title('Growth of density waves at rho = 0.5')
spectrum.legend()
cells = np.arange(rho.shape[1]) * length / rho.shape[1]
profile.plot(cells, rho[-1])
profile.axhline(density, color='grey', linestyle='--', label='uniform density')
profile.set_xlabel('position')
profile.set_ylabel('density')
profile.set_title(f'Jams at t = {times[-1]:.0f}')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its density waves decay below the density `D1 gamma`
# and grow into jams above it, while the cars are conserved.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(TrafficDensityEquationSystem(perturbation=1e-4, random_state=0))

# Check that density waves decay below the density `D1 gamma` and grow into jams above it.
spreads = []
for density in (0.1, 0.5):
    built = (
        TrafficDensityEquationSystem(n_cells=50, length=25.0, density=density, D1=0.2, random_state=0).prepare().system_
    )
    rho = built.simulate(horizon=_horizon(300, 10)).get_values('road.rho')
    spreads.append(rho[-1].std() / rho[0].std())
    assert abs(rho[-1].mean() - rho[0].mean()) < 1e-9
stable, unstable = spreads
assert stable < 0.5
assert unstable > 10
