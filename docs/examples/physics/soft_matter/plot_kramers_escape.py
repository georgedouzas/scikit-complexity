"""
# Kramers escape

Particles start at the bottom of the left well of `U = x^4 / 4 - x^2 / 2` and wait there, jiggled by thermal noise,
until a rare large fluctuation carries them over the barrier of height `1 / 4` into the right well. The escapes are
independent rare events, so the left well empties exponentially at the rate Kramers computed. The view shows the
positions of six particles that rattle around `-1` or `+1` for long stretches and jump between the wells at random
times.
"""

# %%
# The example builds `KramersEscapeSystem` with six particles and noise intensity `D = 0.07`. The Euler-Maruyama
# stepper takes steps of 0.01 and the observer saves every frame of 1.5 with the default blueprint, whose primary view
# is the time series of the positions.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.particles import DoubleWellElement, DoubleWellInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

SDE_SOLVER = SDESolver(dt=0.01)


class KramersEscapeSystem(BaseSystem):
    """Particles that escape over the barrier of `U = x^4 / 4 - x^2 / 2` by noise.

    The noise is thermal with the intensity `D`.

    The particles start in the left well, and they hop between the wells at the Kramers rate `sqrt(U''(-1) |U''(0)|) /
    (2 pi) exp(-1 / (4 D))`, which is `sqrt(2) / (2 pi) exp(-1 / (4 D))`. The system has the positions `particles.x`.

    Args:
        n_particles:
            The number of independent particles.

        D:
            The noise intensity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small initial spread in the left well.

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
        - Kramers 1940
        - Hänggi, Talkner, and Borkovec 1990
        - Gros 2015
    """

    _topics = ('noise', 'sde', 'escape', 'double well', 'rates')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        D: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.D = D

    def _build_system(self) -> System:
        """Return the system of particles in a double well that start in the left well."""
        positions = -1.0 + check_random_state(self.random_state).normal(0.0, 0.1, self.n_particles)
        return System(
            self.label,
            elements=[DoubleWellElement('particles', x=positions, n_members=self.n_particles)],
            interactions=[DoubleWellInteraction('well', target='particles', amplitude=0.0, D=self.D)],
        )


SYSTEM = 'kramers_escape'

system = KramersEscapeSystem(n_particles=6, D=0.07, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(201) * 1.5)

# %%
# Exponential survival at the Kramers rate
# ----------------------------------------
# A particle has escaped once it first reaches the bottom of the right well at `x = 1`. For a low noise the share of
# particles that have not yet escaped should decay as `exp(-r t)`, a straight line on a semi-log plot. Kramers' rate
# `r = sqrt(U''(-1) |U''(0)|) / (2 pi) exp(-1 / (4 D))` is exact only for barriers much higher than `D`. At barriers
# of 2.5 to 3 times `D`, as for these 2000 particles, the measured slopes should fall about 15% below it.

fig, ax = plt.subplots(figsize=(7, 4))
for intensity, color in ((0.08, 'tab:blue'), (0.1, 'tab:orange')):
    particles = KramersEscapeSystem(n_particles=2000, D=intensity, solver=solver, random_state=1).prepare()
    run = particles.simulate(horizon=np.arange(401.0))
    times = run.times
    escaped = np.maximum.accumulate(run.get_values('particles.x') >= 1.0, axis=0)
    rate = np.sqrt(2) / (2 * np.pi) * np.exp(-1 / (4 * intensity))
    ax.semilogy(times, 1 - escaped.mean(axis=1), color=color, label=f'simulation, D = {intensity}')
    ax.semilogy(times, np.exp(-rate * times), '--', color=color, label=f'Kramers, r = {rate:.4f}')
ax.set_xlabel('time t')
ax.set_ylabel('share of particles not yet escaped')
ax.set_title('The left well empties at the Kramers rate')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, particles hop between the wells at the Kramers rate.

check_system(KramersEscapeSystem(n_particles=6, D=0.07, random_state=0))

# Check that particles hop between the wells at the Kramers rate within 25%.
D, size, until = 0.1, 200, 400
solver = SDESolver(dt=0.01)
system = KramersEscapeSystem(n_particles=size, D=D, random_state=0).set_params(solver=solver, random_state=0).prepare()
trajectory = system.simulate(horizon=np.arange(0.0, until + 0.1 / 2, 0.1))
positions = trajectory.get_values('particles.x')
wells = np.sign(positions[0])
hops = 0
for row in positions[1:]:
    following = np.where(row > 0.5, 1, np.where(row < -0.5, -1, wells))
    hops += (following != wells).sum()
    wells = following
expected = np.sqrt(2) / (2 * np.pi) * np.exp(-1 / (4 * D))
np.testing.assert_allclose(hops / (size * until), expected, rtol=0.25)
