"""
# Gas-kinetic-based traffic

Drivers of the gas-kinetic-based traffic system brake on the traffic at an interaction point ahead of them, read at a
distance that grows with their own speed. Between about 24 and 51 vehicles per kilometre, uniform traffic is unstable:
a small dipole of density grows into stop-and-go waves, jams of about 57 vehicles per kilometre whose fronts travel
against the traffic.
"""

# %%
# The example builds `GktTrafficSystem` on a ring of 10 kilometres in 200 cells, at 35 vehicles per kilometre
# with a perturbation of 2, with the calibrated constants of Treiber, Hennecke, and Helbing. Lengths are in kilometres
# and times in hours, and SSPRK integrates it for one hour. The default blueprint puts the history of the density first,
# where the jams are the bright bands that lean against the traffic.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, erf, exp, oo, pi, sqrt, tanh
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, shifted
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

GKT_TRAFFIC_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01, method_params={'cfl': 0.4})


class GasKineticTrafficElement(Element):
    """Cell of a road with the density `rho` and the flow `Q` of the GKT system.

    The GKT system is the gas-kinetic-based traffic system. The density and the flow are conserved by conservation
    interactions, and the flow relaxes to a dynamic equilibrium speed that brakes on the density and the speed read
    ahead at the interaction point. Lengths are in kilometres and times in hours. The flow interaction of
    `GktTrafficSystem` holds the speeds, times, densities, and the variance prefactor of the traffic.

    Args:
        label:
            The label of the cell or the road.

        rho:
            The initial density in vehicles per kilometre.

        Q:
            The initial flow in vehicles per hour.

        space:
            The lattice of the cells of the road, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.open(0, oo)] = 20.0,
        Q: object = 1800.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.Q = Q


class GktTrafficSystem(BaseSystem):
    """The gas-kinetic-based traffic system.

    Drivers brake on the traffic at an interaction point ahead. The density and the flow `Q = rho V` on a ring road
    follow `rho_t + Q_x = 0` and `Q_t + (Q**2 / rho + rho A(rho) V**2)_x = rho (Ve* - V) / tau`, where the dynamic
    equilibrium speed

        Ve* = V0 (1 - (theta + theta_a) / (2 A(rho_max)) (rho_a T / (1 - rho_a / rho_max))**2 B(dV))

    reads the density `rho_a` and the speed `V_a` at the interaction point `x + gamma (1 / rho_max + T V)`, with the
    variances `theta = A(rho) V**2`, the variance prefactor `A(rho) = A0 + dA (tanh((rho - rho_c) / d_rho) + 1)`, the
    dimensionless speed difference `dV = (V - V_a) / sqrt(theta + theta_a)`, and the Boltzmann factor
    `B(d) = 2 (d phi(d) + (1 + d**2) Phi(d))` of the standard normal density `phi` and distribution `Phi`. Lengths are
    in kilometres and times in hours, and the defaults are the calibrated values of Treiber, Hennecke, and Helbing. The
    flow starts in equilibrium with their dipole perturbation of the density, of height `amplitude`. Homogeneous
    traffic is unstable between about 24 and 51 vehicles per kilometre, where the perturbation grows into stop-and-go
    waves whose downstream fronts move against the traffic.

    The system has the density `road.rho` and the flow `road.Q`.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the ring road in kilometres.

        density:
            The mean density in vehicles per kilometre.

        amplitude:
            The height of the dipole perturbation in vehicles per kilometre.

        V0:
            The desired speed in kilometres per hour.

        T:
            The safe time headway in hours.

        tau:
            The relaxation time of the speed in hours.

        rho_max:
            The maximum density in vehicles per kilometre.

        gamma:
            The anticipation factor.

        A0:
            The variance prefactor of free traffic.

        dA:
            The increase of the variance prefactor from free to congested traffic, halved.

        rho_c:
            The density of the transition of the variance prefactor, in vehicles per kilometre.

        d_rho:
            The width of the transition of the variance prefactor, in vehicles per kilometre.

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
        - Treiber, Hennecke, and Helbing 1999
        - arXiv:cond-mat/0012229
    """

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'non-local', 'stop-and-go', 'pde')

    @staticmethod
    def _get_variance_prefactor(s: SimpleNamespace, rho: object) -> Expression:
        """Return the variance prefactor at the density `rho`, with the constants of the namespace of the flow.

        It is `A0 + dA (tanh((rho - rho_c) / d_rho) + 1)`.
        """
        prefactor: Expression = s.get_value('A0') + s.get_value('dA') * (
            tanh((rho - s.get_value('rho_c')) / s.get_value('d_rho')) + 1
        )
        return prefactor

    def __init__(
        self,
        *,
        n_cells: int = 200,
        length: float = 10.0,
        density: float = 35.0,
        amplitude: float = 2.0,
        V0: float = 110.0,
        T: float = 1.8 / 3600,
        tau: float = 35 / 3600,
        rho_max: float = 160.0,
        gamma: float = 1.2,
        A0: float = 0.008,
        dA: float = 0.02,
        rho_c: float = 43.2,
        d_rho: float = 8.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = GKT_TRAFFIC_SOLVER,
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
        self.amplitude = amplitude
        self.V0 = V0
        self.T = T
        self.tau = tau
        self.rho_max = rho_max
        self.gamma = gamma
        self.A0 = A0
        self.dA = dA
        self.rho_c = rho_c
        self.d_rho = d_rho

    def _check(self) -> None:
        """Raise an error for a variance prefactor or a transition the system cannot take.

        Raises:
            ValidationError:
                The prefactor `A0`, the density `rho_c`, or the width `d_rho` is not positive, or the increase `dA` is
                negative, named in the message.
        """
        super()._check()
        for name, value in (('A0', self.A0), ('rho_c', self.rho_c), ('d_rho', self.d_rho)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        if self.dA < 0:
            error_msg = f'The dA of the system {self.label!r} must not be negative, not {self.dA!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_gkt_momentum_flux(s: SimpleNamespace) -> Expression:
        """Return the flux of the flow.

        It is `Q**2 / rho` plus the traffic pressure `rho A(rho) V**2`.
        """
        road = s.get_value('road')
        flux: Expression = (1 + GktTrafficSystem._get_variance_prefactor(s, road.rho)) * road.Q**2 / road.rho
        return flux

    @staticmethod
    def _get_gkt_relaxation(s: SimpleNamespace) -> Expression:
        """Return the relaxation `rho (Ve* - V) / tau` of the flow.

        The flow relaxes to the dynamic equilibrium speed of the GKT system. The density and the speed are read at the
        interaction point `x + gamma (1 / rho_max + T V)`, and the braking term grows with the variances
        `theta = A(rho) V**2` of both points and with the Boltzmann factor of their dimensionless speed difference.
        """
        road = s.get_value('road')
        speed = road.Q / road.rho
        ahead = [s.get_value('gamma') * (1 / s.get_value('rho_max') + s.get_value('T') * speed)]
        density_ahead = shifted(road.rho, ahead)
        speed_ahead = shifted(road.Q / road.rho, ahead)
        variances = GktTrafficSystem._get_variance_prefactor(
            s,
            road.rho,
        ) * speed**2 + GktTrafficSystem._get_variance_prefactor(s, density_ahead) * (speed_ahead**2)
        difference = (speed - speed_ahead) / sqrt(variances)
        boltzmann = 2 * (
            difference * exp(-(difference**2) / 2) / sqrt(2 * pi)
            + (1 + difference**2) * (1 + erf(difference / sqrt(2))) / 2
        )
        gap = density_ahead * s.get_value('T') / (1 - density_ahead / s.get_value('rho_max'))
        braking = (
            variances / (2 * GktTrafficSystem._get_variance_prefactor(s, s.get_value('rho_max'))) * gap**2 * boltzmann
        )
        relaxation: Expression = road.rho * (s.get_value('V0') * (1 - braking) - speed) / s.get_value('tau')
        return relaxation

    def _get_gkt_equilibrium_speed(self, rho: np.ndarray) -> np.ndarray:
        """Return the equilibrium speed of homogeneous GKT traffic.

        It is `Vt**2 / (2 V0) (sqrt(1 + 4 V0**2 / Vt**2) - 1)`.
        """
        prefactors = [
            self.A0 + self.dA * (np.tanh((value - self.rho_c) / self.d_rho) + 1) for value in (rho, self.rho_max)
        ]
        squared = prefactors[1] / prefactors[0] * ((1 / rho - 1 / self.rho_max) / self.T) ** 2
        return np.asarray(squared / (2 * self.V0) * (np.sqrt(1 + 4 * self.V0**2 / squared) - 1))

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        centers = (np.arange(self.n_cells) + 0.5) * self.length / self.n_cells
        start, width, wake = 0.3 * self.length, 0.20125, 0.805
        rho = self.density + self.amplitude * (
            np.cosh((centers - start) / width) ** -2 - width / wake * np.cosh((centers - start - 1.00625) / wake) ** -2
        )
        road = GasKineticTrafficElement(
            'road',
            rho=rho,
            Q=rho * self._get_gkt_equilibrium_speed(rho),
            space=LatticeSpace(self.n_cells, spacing=self.length / self.n_cells, discretization='finite-volume'),
        )
        vehicles = Interaction(
            'density',
            laws=lambda s: [DynamicLaw(target=s.get_value('road.rho'), rate=-divergence([s.get_value('road.Q')]))],
        )
        momentum = Interaction(
            'flow',
            constants={
                'V0': self.V0,
                'T': self.T,
                'tau': self.tau,
                'rho_max': self.rho_max,
                'gamma': self.gamma,
                'A0': self.A0,
                'dA': self.dA,
                'rho_c': self.rho_c,
                'd_rho': self.d_rho,
            },
            laws=lambda s: [
                DynamicLaw(target=s.get_value('road.Q'), rate=-divergence([self._get_gkt_momentum_flux(s)])),
                DynamicLaw(target=s.get_value('road.Q'), rate=self._get_gkt_relaxation(s)),
            ],
        )
        return System(
            self.label,
            components=[road, vehicles, momentum],
        )


SYSTEM = 'gkt_traffic'

system = GktTrafficSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(61) * (1 / 60), observers=[observer])

# %%
# Fronts that move upstream
# -------------------------
# The profile should travel without changing shape, so the shift that best aligns two profiles 10 minutes apart gives
# its velocity. The review of Helbing reports upstream fronts of 15 plus or minus 5 kilometres per hour on real
# freeways, and this system should give about 20, from the jump between the jam and its outflow. The density should stay
# conserved.

rho = trajectory.get_lattice('road.rho')
shifts = []
for earlier, later in zip(rho[30:-10], rho[40:], strict=True):
    correlation = np.fft.irfft(np.conj(np.fft.rfft(earlier - earlier.mean())) * np.fft.rfft(later - later.mean()))
    shift = int(np.argmax(correlation))
    shifts.append((shift - 200 if shift > 100 else shift) * 0.05)
velocity = np.mean(shifts) * 6

fig, (history, profile) = plt.subplots(1, 2, figsize=(10, 4))
image = history.imshow(rho, aspect='auto', origin='lower', extent=(0, 10, 0, 60))
fig.colorbar(image, ax=history, label='vehicles per kilometre')
history.set_xlabel('position on the ring (km)')
history.set_ylabel('time (min)')
history.set_title(f'Fronts move at {velocity:.1f} km/h')
profile.plot((np.arange(200) + 0.5) * 0.05, rho[-1])
profile.axhline(rho[0].mean(), color='black', linestyle='--', linewidth=0.8, label='mean density')
profile.set_xlabel('position on the ring (km)')
profile.set_ylabel('density')
profile.set_title('Jams between stretches of free traffic')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a perturbation decays in light traffic and grows into
# clusters with upstream-moving fronts at unstable densities, and its constants lie on its flow interaction.

check_system(GktTrafficSystem())

# Check that a perturbation decays in light traffic and grows into clusters with upstream-moving fronts. The light
# traffic runs half an hour, and the dense traffic is the run of the example.
light = np.asarray(
    GktTrafficSystem(density=15.0, amplitude=10.0)
    .prepare()
    .simulate(horizon=np.arange(31) / 60)
    .get_values('road.rho'),
)
assert np.ptp(light[-1]) < 0.5 * np.ptp(light[0])
density = np.asarray(trajectory.get_values('road.rho'))
assert np.ptp(density[-1]) > 20.0
assert math.isclose(density.sum(axis=1)[-1], density.sum(axis=1)[0], rel_tol=1e-6)
spacing, lag = 10.0 / 200, 10
shifts = []
for earlier, later in zip(density[30:-lag], density[30 + lag :], strict=True):
    correlation = np.fft.irfft(np.conj(np.fft.rfft(earlier - earlier.mean())) * np.fft.rfft(later - later.mean()))
    shift = int(np.argmax(correlation))
    shifts.append((shift - 200 if shift > 100 else shift) * spacing)
velocity = np.mean(shifts) / (lag / 60)
assert -25.0 <= velocity <= -10.0

# Check that the relaxation rate is a constant of the flow interaction, set by nested name.
gkt = GktTrafficSystem(n_cells=20, gamma=1.0).prepare().system_
assert gkt.get_params()['flow__gamma'] == 1.0
