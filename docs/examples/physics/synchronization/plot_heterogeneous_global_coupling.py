"""
# Heterogeneous global coupling

Fifty oscillators with time scales spread between 0.2 and 1.8 turn on their limit cycles until the global coupling
`k = 2` is switched on, and then all of them come to rest at the fixed point that each one alone leaves. Without the
spread of time scales the coupling could not stabilize it.
"""

# %%
# Each system is the Hopf normal form with the unstable focus `0.1 ± 2i`, sped up or slowed down by its time scale. The
# schedule keeps the systems uncoupled for 15 time units. The default blueprint shows the variables `x_j` of all
# systems as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.physics.amplitude_death import GlobalCouplingInteraction, OscillatorDeathSystem, _get_amplitude
from shared.physics.oscillators import StuartLandauInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


def _get_time_scale_deviation_x(member: SimpleNamespace) -> Expression:
    """Return the time scale deviation from its mean 1 times the first variable."""
    return (member.flow.tau - 1) * member.x


def _get_time_scale_deviation_y(member: SimpleNamespace) -> Expression:
    """Return the time scale deviation from its mean 1 times the second variable."""
    return (member.flow.tau - 1) * member.y


class HeterogeneousGlobalCouplingSystem(BaseSystem):
    """Globally coupled oscillators with heterogeneous time scales.

    The coupling restabilizes their fixed point.

    System `j` follows `x_j' = τ_j g(x_j, y_j) + k (X - x_j)` and `y_j' = τ_j h(x_j, y_j) + k (Y - y_j)`, where `X` and
    `Y` are the population means and `g + ih = (beta + i gamma) z - |z|² z` is the Hopf normal form of `z = x + iy`. Its
    fixed point 0 is an unstable focus with eigenvalues `beta ± i gamma`. The time scales `τ_j` are spread evenly over
    `[1 - heterogeneity, 1 + heterogeneity]`, with mean 1 and variance `sigma²`. The order parameters `X`, `Y`, `V = <δτ
    δx>`, and `W = <δτ δy>` close on four equations. The global fixed point is stable when their eigenvalues `nu - k / 2
    ± √(k² / 4 + sigma² nu²)`, for `nu = beta ± i gamma`, have negative real parts, which holds roughly for `2 beta (1 +
    sigma) < k < (gamma² - beta²) sigma² / beta`. The system has the states `systems.x` and `systems.y` and the
    observables `amplitude`, the mean amplitude, and the order parameters `X`, `Y`, `V`, and `W`.

    Args:
        n_systems:
            The number of coupled systems.

        k:
            The coupling constant.

        beta:
            The growth rate `β` of the unstable focus.

        gamma:
            The rotation rate `gamma` of the unstable focus.

        heterogeneity:
            The half width of the interval of time scales, below 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial phases.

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
        - De Monte, d'Ovidio, and Mosekilde 2003
        - Bertin 2021
    """

    _topics = ('synchronization', 'oscillators', 'amplitude death', 'mean field', 'heterogeneity', 'ode')

    def __init__(
        self,
        *,
        n_systems: int = 100,
        k: float = 2.0,
        beta: float = 0.1,
        gamma: float = 2.0,
        heterogeneity: float = 0.8,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('amplitude', _get_amplitude, group='systems'),
            Observable('X', group='systems', variable='x'),
            Observable('Y', group='systems', variable='y'),
            Observable('V', _get_time_scale_deviation_x, group='systems'),
            Observable('W', _get_time_scale_deviation_y, group='systems'),
        ),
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
        self.n_systems = n_systems
        self.k = k
        self.beta = beta
        self.gamma = gamma
        self.heterogeneity = heterogeneity

    def _build_system(self) -> System:
        """Return the system of globally coupled oscillators with heterogeneous time scales."""
        taus = 1 + self.heterogeneity * (2 * (np.arange(self.n_systems) + 1 / 2) / self.n_systems - 1)
        x, y = OscillatorDeathSystem._spread_on_circle(self.n_systems, self.random_state)
        radius = math.sqrt(abs(self.beta))
        values = {'x': radius * x, 'y': radius * y}
        return System(
            self.label,
            elements=[Element('systems', values=values, n_members=self.n_systems)],
            interactions=[
                StuartLandauInteraction('flow', target='systems', mu=self.beta, omega=self.gamma, tau=taus),
                *[
                    GlobalCouplingInteraction(f'coupling_{state}', target='systems', state=state, K=self.k)
                    for state in 'xy'
                ],
            ],
        )


SYSTEM = 'heterogeneous_global_coupling'

system = HeterogeneousGlobalCouplingSystem(n_systems=50, k=2.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)


def coupling_at(time):
    """Return no coupling for the first 15 time units and the coupling 2 afterwards."""
    return 0.0 if time < 15.0 else 2.0


frames = np.arange(201) * 0.2
coupling = (frames, np.array([coupling_at(time) for time in frames]))
trajectory = system.prepare().simulate(
    horizon=frames,
    data={'coupling_x.K': coupling, 'coupling_y.K': coupling},
    observers=[observer],
)

# %%
# The window of stability
# -----------------------
# The order parameters `X`, `Y`, `V`, and `W` close on four linear equations near the fixed point, whose eigenvalues
# `nu - k / 2 ± √(k² / 4 + sigma² nu²)` for `nu = 0.1 ± 2i` decide its stability. Their largest real part should be
# negative only in a window of coupling, roughly `2 beta (1 + sigma) < k < (gamma² - beta²) sigma² / beta`. Inside the
# window, the decay rate of the mean amplitude of runs at each coupling should follow that eigenvalue, closely towards
# the upper end and roughly near its minimum, where the neglected terms of order `δτ² δx` matter. Outside the window,
# the oscillations saturate and the measured rate is 0. At the weakest coupling the closure, which assumes that every
# system stays close to the mean, does not hold, and the fixed point is stable once `k` exceeds the largest growth rate
# `beta max(tau)` of a single system.

beta, gamma = 0.1, 2.0
sigma = float(np.std(system.prepare().system_.interactions[0].tau))
nu = complex(beta, gamma)
grid = np.linspace(0.01, 16.0, 400)
leading = [max((nu - k / 2 + sign * np.sqrt(k**2 / 4 + sigma**2 * nu**2)).real for sign in (1, -1)) for k in grid]
couplings = [0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
rates = []
for k in couplings:
    system_system = HeterogeneousGlobalCouplingSystem(n_systems=50, k=k)
    run = system_system.prepare().simulate(horizon=np.arange(201) * 0.5)
    times, amplitude = np.asarray(run.times), np.asarray(run.get_values('amplitude'))
    late = (times >= 10.0) & (amplitude > 1e-8)
    rates.append(np.polyfit(times[late], np.log(amplitude[late]), 1)[0])
fig, ax = plt.subplots(figsize=(7, 4))
ax.axvspan(2 * beta * (1 + sigma), (gamma**2 - beta**2) * sigma**2 / beta, alpha=0.15, label='estimated window')
ax.plot(grid, leading, color='black', label='order-parameter equations')
ax.plot(couplings, rates, 'o', label='simulated decay rate')
ax.axhline(0.0, color='grey', linewidth=0.8)
ax.set_xlabel('coupling k')
ax.set_ylabel(r'largest Re $\lambda$')
ax.set_title(f'Restabilization of the fixed point, sigma = {sigma:.2f}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, intermediate coupling kills the oscillations while weak
# and very strong coupling do not, and the amplitude decays at the rate the order-parameter equations predict.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _decay_rate(times, values, start):
    """Return the slope of the logarithm of positive values after a start time."""
    selected = times >= start
    return np.polyfit(times[selected], np.log(values[selected]), 1)[0]


check_system(HeterogeneousGlobalCouplingSystem(n_systems=50, k=2.0, random_state=0))
amplitudes = {
    k: HeterogeneousGlobalCouplingSystem(n_systems=100, k=k, random_state=0)
    .prepare()
    .simulate(horizon=_horizon(60, 0.5))
    .get_values('amplitude')[-1]
    for k in (0.0, 2.0, 15.0)
}
assert amplitudes[0.0] > 0.1
assert amplitudes[2.0] < 1e-3
assert amplitudes[15.0] > 0.01
prepared = HeterogeneousGlobalCouplingSystem(n_systems=100, k=4.0, random_state=0).prepare()
taus = prepared.system_.interactions[0].tau
nu, variance = complex(0.1, 2.0), float(np.var(taus))
predicted = max((nu - 2.0 + sign * np.sqrt(4.0 + variance * nu**2)).real for sign in (1, -1))
run = prepared.simulate(horizon=_horizon(60, 0.5))
rate = _decay_rate(np.asarray(run.times), np.asarray(run.get_values('amplitude')), start=20.0)
assert predicted < 0
assert math.isclose(rate, predicted, rel_tol=0.15)
