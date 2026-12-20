"""
# Ornstein-Uhlenbeck process

Brownian particles are pulled back to a mean at a rate `k`, as velocities of particles in a fluid relax by friction
while molecules kick them. Their positions follow a Gaussian law at every time, so the default solver samples them
exactly at the time between frames, however coarse it is, with no error of an integration scheme.
"""

# %%
# Four particles start at the mean 0 with `k = 1` and `D = 0.25`, and are recorded every half time unit for 50 time
# units. The default blueprint shows their positions as time series.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import RelaxationInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class OrnsteinUhlenbeckSystem(BaseSystem):
    """Brownian particles pulled back to a mean, sampled exactly at the time between frames.

    The particles follow the Ornstein-Uhlenbeck process `dx = -k (x - mu) dt + √(2D) dW`, each on its own, from `mu`.
    Over a time `h` the process moves exactly to a Gaussian of mean `mu + a (x - mu)` and variance `D (1 - a²) / k`,
    with `a = e^(-k h)`, so the default solver, `ExactLinearSDESolver`, draws every frame from this law and the time
    between frames is the sampling step and nothing else. The variance settles at `D / k`, and the autocorrelation of
    a particle decays as `e^(-k |t|)`. The system has the positions `particles.x`.

    Args:
        n_particles:
            The number of independent particles, all started at `mu`.

        k:
            The rate at which a particle returns to the mean.

        mu:
            The mean the particles return to.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: `'exact_linear_sde'`, the default, for exact samples, `'auto'` for the one the
            system chooses, the name of another solver, such as `'sde'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Uhlenbeck and Ornstein 1930
        - Gillespie 1996
    """

    _topics = ('random walk', 'sde', 'mean reversion')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: float = 1.0,
        mu: float = 0.0,
        D: float = 0.25,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'exact_linear_sde',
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
        self.k = k
        self.mu = mu
        self.D = D

    def _build_system(self) -> System:
        """Return the system of the particles and the relaxation that pulls them to the mean with noise."""
        particles = Element('particles', values={'x': self.mu}, n_members=self.n_particles)
        relaxation = RelaxationInteraction(
            'relaxation',
            target='particles',
            goal=self.mu,
            time=1 / self.k,
            noise=float(np.sqrt(2 * self.D)),
        )
        return System(self.label, elements=[particles], interactions=[relaxation])


SYSTEM = 'ornstein_uhlenbeck'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=16)
trajectory = (
    OrnsteinUhlenbeckSystem(n_particles=4, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101) * 0.5, observers=[observer])
)

# %%
# Exact samples at a coarse step
# ------------------------------
# The autocorrelation of the process is `exp(-k |t|)`. A series of 20000 frames recorded every time unit keeps it when
# the exact solver draws every frame, while Euler-Maruyama steps of the same length set `x` to its noise alone, since a
# step of `x' = -x` of length 1 forgets the state, and the autocorrelation falls to 0 after one lag.


def autocorrelation(series, lags):
    """Return the autocorrelation of a series at every lag."""
    centred = series - series.mean()
    return np.array([np.dot(centred[: centred.size - lag], centred[lag:]) for lag in lags]) / np.dot(centred, centred)


process, frames = OrnsteinUhlenbeckSystem(n_particles=1, random_state=1), np.arange(20001.0)
exact = process.prepare().simulate(frames).get_values('particles.x')[:, 0]
stepped = process.set_params(solver=SDESolver(dt=1.0)).prepare().simulate(frames).get_values('particles.x')[:, 0]
lags = np.arange(7)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(lags, np.exp(-lags), 'k', label=r'$e^{-k |t|}$')
ax.plot(lags, autocorrelation(exact, lags), 'o', label='exact solver')
ax.plot(lags, autocorrelation(stepped, lags), 's', label='Euler-Maruyama')
ax.set_xlabel('lag t')
ax.set_ylabel('autocorrelation')
ax.set_title('Autocorrelation of series sampled every time unit')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Ornstein-Uhlenbeck mean decays as `e^-kt` to a
# variance `D / k`.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(OrnsteinUhlenbeckSystem(n_particles=4, random_state=0))

# Check that 2000 particles sampled every 5 time units end with the variance D / k within 5%.
system = OrnsteinUhlenbeckSystem(n_particles=2000, k=1.0, D=0.25, random_state=2)
positions = system.prepare().simulate(horizon=_horizon(50, 5)).get_values('particles.x')
np.testing.assert_allclose(float(np.var(positions[-1])), 0.25, rtol=0.05, atol=0.0)

# Check that the mean of particles started at 1 decays as e^-kt to the mean 0 at every frame.
system = OrnsteinUhlenbeckSystem(n_particles=10000, k=1.0, mu=0.0, random_state=0)
trajectory = system.prepare({'particles.x': 1.0}).simulate(horizon=_horizon(5, 0.5))
means = trajectory.get_values('particles.x').mean(axis=1)
np.testing.assert_allclose(means, np.exp(-trajectory.times), rtol=0, atol=0.02)
