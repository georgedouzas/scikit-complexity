"""
# Langevin equation with colored noise

The velocity of the particle fluctuates around zero, driven by a noise that keeps its value for about its correlation
time, and it follows the noise smoothly with a smaller amplitude.
"""

# %%
# The example builds `ColoredNoiseLangevinSystem` with one particle, unit friction and noise intensity, and a noise
# correlation time `tau = 1`, and simulates it for 60 relaxation times. The observer saves every frame with the default
# blueprint, whose primary view holds the velocity `v` and the noise `xi` of the particle.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

COLORED_NOISE_LANGEVIN_SOLVER = SDESolver(dt=0.01)


class ColoredNoiseParticleElement(Element):
    """Particles with the velocities `v`, driven by the noise `xi`.

    Args:
        label:
            The label of the particles.

        v:
            The initial velocity, one per particle or shared.

        xi:
            The initial noise, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.
    """

    def __init__(self, label: str, *, v: object = 0.0, xi: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.v = v
        self.xi = xi


class ColoredNoiseInteraction(Interaction):
    """Friction and Ornstein-Uhlenbeck noise `xi` of finite correlation time on the velocity `v`.

    The velocity follows `dv/dt = -gamma v + xi` and the noise `tau dxi = -xi dt + sqrt(2 D) dW`. It is a colloid in an
    active bath, or a particle pushed by a fluctuating field with a memory.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        gamma:
            The friction coefficient.

        D:
            The noise intensity.

        tau:
            The correlation time of the noise.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.D = D
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the velocity and the noise of the target, and the noise of the noise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        v, xi = s.target.v, s.target.xi
        self.laws_ = [
            DynamicLaw(target=v.diff(t), rate=-s.gamma * v + xi),
            DynamicLaw(target=xi.diff(t), rate=-xi / s.tau),
            DynamicLaw(target=xi, noise=sqrt(2 * s.D) / s.tau),
        ]


class ColoredNoiseLangevinSystem(BaseSystem):
    """Particles whose velocity is driven by Ornstein-Uhlenbeck noise `xi`.

    The velocity follows `dv/dt = -gamma v + xi`.

    The noise follows `tau dxi = -xi dt + sqrt(2 D) dW`, so its correlation is `<xi(t) xi(t')> = D / tau exp(-|t - t'| /
    tau)`, and it tends to the white noise of intensity `2 D` as `tau` goes to 0. The stationary velocity variance is
    `<v^2> = D / (gamma (1 + gamma tau))`, which is `D / gamma` in the white noise limit. The velocities start at 0 and
    the noise starts in its stationary state. Solver steps must be short against `tau`. The system has the velocities
    `particles.v` and the noise `particles.xi`.

    Args:
        n_particles:
            The number of independent particles.

        gamma:
            The friction coefficient.

        D:
            The noise intensity.

        tau:
            The correlation time of the noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise values.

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
        - Bertin 2021
        - Hänggi and Jung 1995
    """

    _topics = ('noise', 'sde', 'colored noise', 'langevin equation')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        gamma: float = 1.0,
        D: float = 1.0,
        tau: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = COLORED_NOISE_LANGEVIN_SOLVER,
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
        self.n_particles = n_particles
        self.gamma = gamma
        self.D = D
        self.tau = tau

    def _build_system(self) -> System:
        """Return the system of particles whose velocity is driven by Ornstein-Uhlenbeck noise."""
        noise = check_random_state(self.random_state).normal(0.0, math.sqrt(self.D / self.tau), self.n_particles)
        return System(
            self.label,
            elements=[ColoredNoiseParticleElement('particles', xi=noise, n_members=self.n_particles)],
            interactions=[
                ColoredNoiseInteraction('langevin', target='particles', gamma=self.gamma, D=self.D, tau=self.tau),
            ],
        )


SYSTEM = 'colored_noise_langevin'

system = ColoredNoiseLangevinSystem(n_particles=1, gamma=1.0, D=1.0, tau=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 0.2)

# %%
# Velocity variance and noise correlation
# ---------------------------------------
# For the noise correlation `<xi(t) xi(t')> = D / tau exp(-|t - t'| / tau)`, the stationary velocity variance is
# `<v^2> = D / (gamma (1 + gamma tau))`, which tends to the white noise value `D / gamma` as `tau` goes to 0. The
# variances measured in ensembles of 500 particles over a range of correlation times should follow this curve, and the
# correlation of the noise in the ensemble at `tau = 1` should decay as `exp(-t / tau)`.

taus = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
variances = []
for tau in taus:
    solver = SDESolver(dt=min(0.01, tau / 20))
    ensemble = ColoredNoiseLangevinSystem(n_particles=500, tau=tau, random_state=0, solver=solver).prepare()
    run = ensemble.simulate(horizon=np.arange(41) * 0.5)
    variances.append(np.mean(run.get_values('particles.v')[20:] ** 2))
    if tau == 1.0:
        noise = run.get_values('particles.xi')

lags = np.arange(11) * 0.5
correlation = np.array([np.mean(noise[: len(noise) - lag] * noise[lag:]) for lag in range(11)]) / np.mean(noise**2)

fig, (variance, decay) = plt.subplots(1, 2, figsize=(10, 4))
grid = np.logspace(-1.5, 0.7, 100)
variance.semilogx(grid, 1 / (1 + grid), color='black', label='D / (gamma (1 + gamma tau))')
variance.semilogx(taus, variances, 'o', label='simulated')
variance.axhline(1.0, color='grey', linestyle='--', label='white noise D / gamma')
variance.set_xlabel('correlation time tau')
variance.set_ylabel('stationary <v^2>')
variance.set_title('Colored noise lowers the velocity variance')
variance.legend()
decay.plot(lags, correlation, 'o', label='simulated')
decay.plot(lags, np.exp(-lags), color='black', label='exp(-t / tau)')
decay.set_xlabel('lag t')
decay.set_ylabel('<xi(0) xi(t)> / <xi^2>')
decay.set_title('The noise forgets in its correlation time')
decay.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the velocity variance is `D / (gamma (1 + gamma tau))`, the
# noise decays in `tau`, and a short correlation time gives the white noise limit.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ColoredNoiseLangevinSystem(n_particles=1, gamma=1.0, D=1.0, tau=1.0, random_state=0))

# Check that the stationary velocity variance is D / (gamma (1 + gamma tau)) and the noise decays in tau.
for tau in [0.1, 2.0]:
    solver = SDESolver(dt=min(0.01, tau / 50))
    system = ColoredNoiseLangevinSystem(n_particles=500, gamma=1.0, D=1.0, tau=tau, solver=solver, random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(40, 0.5))
    velocities, noise = trajectory.get_values('particles.v')[20:], trajectory.get_values('particles.xi')[20:]
    np.testing.assert_allclose(np.mean(velocities**2), 1 / (1 + tau), rtol=0.05)
    np.testing.assert_allclose(np.mean(noise**2), 1 / tau, rtol=0.05)
    shift = round(tau / 0.5) or 1
    correlation = np.mean(noise[:-shift] * noise[shift:]) / np.mean(noise**2)
    np.testing.assert_allclose(correlation, math.exp(-shift * 0.5 / tau), rtol=0, atol=0.05)

# Check that a short correlation time gives the white noise variance D / gamma.
system = ColoredNoiseLangevinSystem(
    n_particles=1000,
    gamma=1.0,
    D=1.0,
    tau=0.02,
    solver=SDESolver(dt=0.002),
    random_state=0,
)
trajectory = system.prepare().simulate(horizon=_horizon(15, 0.5))
np.testing.assert_allclose(np.mean(trajectory.get_values('particles.v')[10:] ** 2), 1.0, rtol=0.05)
