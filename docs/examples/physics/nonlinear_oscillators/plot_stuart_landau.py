"""
# Stuart-Landau

Past a Hopf bifurcation the rest state is unstable: a small perturbation grows into a sinusoidal oscillation whose
amplitude saturates at `sqrt(μ)`, the universal behaviour near the onset of any oscillation.
"""

# %%
# The oscillator starts with amplitude 0.01, with `μ = 1`, `ω = 2`, and `β = 1`. The default blueprint shows the real
# and imaginary parts of `z`, which swell from almost nothing to steady oscillations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class StuartLandauInteraction(Interaction):
    """Stuart-Landau dynamics `z' = (mu + i omega) z - (1 + i beta) |z|² z` of a complex amplitude.

    The amplitude `z = x + i y` of the target is written as two real values `x` and `y`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator.

        mu:
            The distance from the Hopf bifurcation.

        omega:
            The linear frequency.

        beta:
            The nonlinear frequency shift.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 1.0,
        omega: float = 1.0,
        beta: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.omega = omega
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and imaginary parts of the amplitude.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, y, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value('time'),
        )
        mu, omega, beta = context.get_value('mu'), context.get_value('omega'), context.get_value('beta')
        saturation = x**2 + y**2
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=mu * x - omega * y - saturation * (x - beta * y)),
            DynamicLaw(target=y.diff(t), rate=mu * y + omega * x - saturation * (y + beta * x)),
        ]


class StuartLandauSystem(BaseSystem):
    """The Stuart-Landau oscillator `z' = (μ + i ω) z - (1 + i β) |z|² z`.

    It is the normal form of a Hopf bifurcation.

    The complex amplitude `z = x + i y` is written as two real states. For `μ > 0` every orbit except the origin settles
    on the circle of radius `sqrt(μ)`, turning at the frequency `ω - β μ`. The system has the real part `oscillator.x`
    and the imaginary part `oscillator.y` of the amplitude.

    Args:
        x:
            The initial real part of the amplitude.

        y:
            The initial imaginary part of the amplitude.

        mu:
            The distance from the Hopf bifurcation.

        omega:
            The linear frequency.

        beta:
            The nonlinear frequency shift.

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
        - Gros 2015
        - Dilão 2023
    """

    _topics = ('limit cycle', 'ode', 'hopf bifurcation', 'oscillation')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        mu: float = 1.0,
        omega: float = 1.0,
        beta: float = 0.0,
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
        self.x = x
        self.y = y
        self.mu = mu
        self.omega = omega
        self.beta = beta

    def _build_system(self) -> System:
        """Return the system of the normal form of a Hopf bifurcation."""
        oscillator = Element('oscillator', states={'x': self.x, 'y': self.y})
        hopf = StuartLandauInteraction('hopf', target='oscillator', mu=self.mu, omega=self.omega, beta=self.beta)
        return System(self.label, components=[oscillator, hopf])


SYSTEM = 'stuart_landau'

mu, omega, beta = 1.0, 2.0, 1.0
system = StuartLandauSystem(x=0.01, y=0.0, mu=mu, omega=omega, beta=beta)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(401) * 0.05)

# %%
# Amplitude and frequency
# -----------------------
# The amplitude `r = |z|` obeys `r' = μ r - r^3`, solved by `r(t)^2 = μ / (1 + (μ / r0^2 - 1) exp(-2 μ t))`, and on
# the cycle the phase turns at the frequency `ω - β μ`. The simulated amplitude should lie on the exact curve, and
# the phase should advance at the predicted rate once the amplitude has saturated.

times = np.asarray(trajectory.times)
z = np.ravel(trajectory.get_values('oscillator.x')) + 1j * np.ravel(
    trajectory.get_values('oscillator.y'),
)
exact = np.sqrt(mu / (1 + (mu / 0.01**2 - 1) * np.exp(-2 * mu * times)))
phase = np.unwrap(np.angle(z))
fig, (amplitude, rotation) = plt.subplots(1, 2, figsize=(10, 4))
amplitude.plot(times, np.abs(z), label='simulated')
amplitude.plot(times, exact, '--', color='black', label='exact')
amplitude.set_xlabel('time')
amplitude.set_ylabel('|z|')
amplitude.set_title('Growth and saturation at sqrt(μ)')
amplitude.legend()
rotation.plot(times, phase, label='simulated')
rotation.plot(times, phase[-1] + (omega - beta * mu) * (times - times[-1]), '--', color='black', label='ω - β μ')
rotation.set_xlabel('time')
rotation.set_ylabel('unwrapped phase of z')
rotation.set_title('Frequency shifted by the nonlinearity')
rotation.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the oscillator settles on the circle of radius
# `sqrt(mu)` turning at `omega - beta mu`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(StuartLandauSystem(x=0.01, y=0.0, mu=1.0, omega=2.0, beta=1.0))
x, y = _series(_run(StuartLandauSystem(mu=0.5, beta=0.5), 40.0, 0.1), 'oscillator.x', 'oscillator.y')
phase = np.unwrap(np.arctan2(y, x))
assert math.isclose(np.hypot(x, y)[-1], math.sqrt(0.5), rel_tol=1e-6)
assert math.isclose(np.diff(phase[-20:]).mean() / 0.1, 1.0 - 0.25, rel_tol=1e-4)
