"""
# Harmonic oscillator

A mass on a spring swings back and forth through its rest position forever: the displacement is a cosine of constant
amplitude and period `2π sqrt(m / k)`, and the velocity follows a quarter of a period behind.
"""

# %%
# The mass starts at rest one unit from equilibrium on an undamped spring with `k = m = 1`, so its period is `2π`. The
# run covers a little more than three periods, and the default blueprint shows the displacement first, with the
# velocity in a second time series view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.particles import InertiaInteraction, LinearDragInteraction, RestoringForceInteraction
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import BaseInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable


class HarmonicOscillatorSystem(systems.BaseSystem):
    """A particle on a spring, optionally damped.

    The system has the particle `mass` in one dimension, with the displacement `mass.x` and the velocity `mass.x'`,
    and the interaction `inertia` holds its mass.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity.

        k:
            The stiffness.

        mass:
            The mass.

        damping:
            The linear damping coefficient.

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
        - Hooke 1678
    """

    _topics = ('mechanics', 'ode', 'oscillation')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.0,
        k: float = 1.0,
        mass: float = 1.0,
        damping: float = 0.0,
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
        self.v = v
        self.k = k
        self.mass = mass
        self.damping = damping

    def _build_system(self) -> systems.System:
        """Return the system of a particle on a spring, optionally damped."""
        interactions: list[BaseInteraction] = [
            InertiaInteraction('inertia', target='mass', mass=self.mass),
            RestoringForceInteraction('spring', target='mass', k=self.k),
        ]
        if self.damping:
            interactions.append(LinearDragInteraction('damping', target='mass', gamma=self.damping))
        mass = Element('mass', values={'x': self.x, "x'": self.v})
        return systems.System(self.label, elements=[mass], interactions=interactions)


SYSTEM = 'harmonic_oscillator'

system = HarmonicOscillatorSystem(x=1.0, v=0.0, k=1.0, mass=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.05, observers=[observer])

# %%
# Exact solution and energy
# -------------------------
# The exact motion is `x(t) = cos t`. The simulated displacement should lie on it, and the energy
# `E = m v^2 / 2 + k x^2 / 2` should stay at its initial value `1 / 2` up to the error of the solver.

times = np.asarray(trajectory.times)
position = np.ravel(trajectory.get_values('mass.x'))
velocity = np.ravel(trajectory.get_values("mass.x'"))
energy = velocity**2 / 2 + position**2 / 2
fig, (motion, drift) = plt.subplots(1, 2, figsize=(10, 4))
motion.plot(times, position, label='simulated')
motion.plot(times, np.cos(times), '--', color='black', label='cos t')
motion.set_xlabel('time')
motion.set_ylabel('displacement')
motion.set_title('Displacement against the exact solution')
motion.legend()
drift.plot(times, (energy - energy[0]) / energy[0])
drift.set_xlabel('time')
drift.set_ylabel('relative change of the energy')
drift.set_title('The energy is conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(HarmonicOscillatorSystem(x=1.0, v=0.0, k=1.0, mass=1.0))
