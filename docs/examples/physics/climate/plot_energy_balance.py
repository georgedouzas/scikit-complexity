"""
# Energy balance with ice-albedo feedback

The global temperature has two stable climates: a warm one near 286 K and a frozen one near 232 K, because ice raises
the albedo and keeps a cold planet cold. Started at 290 K, the temperature settles in the warm climate.
"""

# %%
# The example builds `EnergyBalanceSystem` with the default constants and the initial temperature of 290 K. The
# default blueprint shows the temperature in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import tanh

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class IceAlbedoBalanceInteraction(Interaction):
    """Global energy balance of a planet with the ice-albedo feedback.

    In units of the mean insolation, the temperature `T` of the target follows `T' = s (1 - a(T)) - sigma epsilon T^4`,
    with the albedo `a(T) = albedo - contrast tanh((T - T_ice) / width)`, high on an icy planet and low on a warm one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the planet.

        s:
            The insolation relative to the present one.

        epsilon:
            The effective emissivity, lowered by the greenhouse effect.

        sigma:
            The Stefan-Boltzmann constant divided by the mean insolation.

        albedo:
            The albedo at the middle of the transition from ice to no ice.

        contrast:
            Half the difference between the albedos of a frozen and of a warm planet.

        T_ice:
            The temperature of the middle of the transition.

        width:
            The width of the transition in kelvin.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s: float = 1.0,
        epsilon: float = 0.65,
        sigma: float = 1.6e-10,
        albedo: float = 0.5,
        contrast: float = 0.2,
        T_ice: float = 263.0,
        width: float = 4.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s = s
        self.epsilon = epsilon
        self.sigma = sigma
        self.albedo = albedo
        self.contrast = contrast
        self.T_ice = T_ice
        self.width = width

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the temperature, the absorbed insolation minus the outgoing radiation.

        Args:
            context:
                The namespace of the planet, the time `t`, and the constants.
        """
        super()._prepare(context)
        T = context.get_value(f'{self.target}.T')
        albedo = context.get_value('albedo') - context.get_value('contrast') * tanh(
            (T - context.get_value('T_ice')) / context.get_value('width'),
        )
        radiation = context.get_value('sigma') * context.get_value('epsilon') * T**4
        self.laws_ = [
            DynamicLaw(
                target=T.diff(context.get_value('time')),
                rate=context.get_value('s') * (1 - albedo) - radiation,
            ),
        ]


class EnergyBalanceSystem(BaseSystem):
    """The zero-dimensional energy balance of the Earth.

    The balance is bistable through the ice-albedo feedback.

    In units of the mean insolation, the global temperature follows `dT/dt = s (1 - a(T)) - sigma epsilon T^4`, with the
    albedo `a(T) = albedo - contrast tanh((T - T_ice) / width)`, high on an icy planet and low on a warm one. For the
    default constants a warm climate near 286 K and a frozen climate near 232 K are both stable. The system has the
    temperature `earth.T`.

    Args:
        T:
            The initial global mean temperature in kelvin.

        s:
            The insolation relative to the present one.

        epsilon:
            The effective emissivity, lowered by the greenhouse effect.

        sigma:
            The Stefan-Boltzmann constant divided by the mean insolation.

        albedo:
            The albedo at the middle of the transition from ice to no ice.

        contrast:
            Half the difference between the albedos of a frozen and of a warm planet.

        T_ice:
            The temperature of the middle of the transition.

        width:
            The width of the transition in kelvin.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Budyko 1969
        - Sellers 1969
        - Datseris and Parlitz 2022
        - Ghil and Lucarini 2020
    """

    _topics = ('ode', 'bistability', 'ice-albedo feedback', 'energy balance')

    def __init__(
        self,
        *,
        T: float = 290.0,
        s: float = 1.0,
        epsilon: float = 0.65,
        sigma: float = 1.6e-10,
        albedo: float = 0.5,
        contrast: float = 0.2,
        T_ice: float = 263.0,
        width: float = 4.0,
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
        self.T = T
        self.s = s
        self.epsilon = epsilon
        self.sigma = sigma
        self.albedo = albedo
        self.contrast = contrast
        self.T_ice = T_ice
        self.width = width

    def _build_system(self) -> System:
        """Return the system of the global temperature and its energy balance."""
        balance = IceAlbedoBalanceInteraction(
            'balance',
            target='earth',
            s=self.s,
            epsilon=self.epsilon,
            sigma=self.sigma,
            albedo=self.albedo,
            contrast=self.contrast,
            T_ice=self.T_ice,
            width=self.width,
        )
        return System(self.label, components=[Element('earth', values={'T': self.T}), balance])


SYSTEM = 'energy_balance'

system = EnergyBalanceSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(101) * 5, observers=[observer])

# %%
# Two climates
# ------------
# The net heating `s (1 - a(T)) - sigma epsilon T^4` vanishes at three temperatures: the warm and the frozen climates
# are stable, and the climate between them is unstable. Runs started on either side of the unstable one should end in
# different climates.

s, epsilon, sigma, albedo, contrast, T_ice, width = 1.0, 0.65, 1.6e-10, 0.5, 0.2, 263.0, 4.0
grid = np.linspace(200.0, 310.0, 1000)
heating = s * (1 - (albedo - contrast * np.tanh((grid - T_ice) / width))) - sigma * epsilon * grid**4
roots = grid[np.nonzero(np.diff(np.sign(heating)))[0]]
fig, (balance, runs) = plt.subplots(1, 2, figsize=(10, 4))
balance.plot(grid, heating)
balance.axhline(0.0, color='gray', linewidth=0.8)
balance.plot(roots[[0, 2]], [0, 0], 'o', color='black', label='stable')
balance.plot(roots[1], 0, 'o', color='white', markeredgecolor='black', label='unstable')
balance.set_xlabel('temperature T (K)')
balance.set_ylabel('dT/dt')
balance.set_title('Three climates balance the energy')
balance.legend()
for T0 in np.linspace(220.0, 300.0, 17):
    run = EnergyBalanceSystem(T=T0).prepare().simulate(horizon=np.arange(101) * 5)
    runs.plot(run.times, run.get_values('earth.T'), color='C1' if roots[1] < T0 else 'C0', linewidth=0.8)
for root in roots:
    runs.axhline(root, color='gray', linestyle='--', linewidth=0.8)
runs.set_xlabel('time')
runs.set_ylabel('temperature T (K)')
runs.set_title('Runs split at the unstable climate')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and at the same solar constant it settles in a warm
# climate near 286.4 K and in a frozen one near 231.7 K.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(EnergyBalanceSystem())
warm = _run_default(EnergyBalanceSystem(T=300.0), until=1000.0, dt=10.0).get_values('earth.T')[-1]
cold = _run_default(EnergyBalanceSystem(T=220.0), until=1000.0, dt=10.0).get_values('earth.T')[-1]
assert abs(warm - 286.4) < 0.5
assert abs(cold - 231.7) < 0.5
