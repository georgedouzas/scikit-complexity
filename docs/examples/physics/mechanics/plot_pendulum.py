"""
# Pendulum

A bob on a rigid rod swings back and forth under gravity. Small swings keep the period `2π sqrt(l / g)` whatever their
amplitude, but large swings take longer, and the period diverges as the amplitude approaches the upside-down position.
"""

# %%
# The pendulum is released from rest at 2.5 radians, a large swing. The default blueprint draws the rod and the bob,
# with the fading trace of the bob.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipk

from shared.checks import check_system
from shared.physics.mechanics import PendulumSwingInteraction
from skcomplex.core import systems
from skcomplex.core.analysis import symbolic
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable


class PendulumSystem(systems.BaseSystem):
    """A pendulum, whose angle follows Newton's second law `m l θ'' = -m g sin θ`.

    The system has the pendulum `bob`, with the angle `bob.theta` and the angular velocity `bob.theta'`, and the
    interaction `swing` holds the mass of the bob and the length of the rod.

    Args:
        theta:
            The initial angle, in radians.

        omega:
            The initial angular velocity.

        m:
            The mass of the bob.

        g:
            The gravitational acceleration.

        l:
            The length of the rod.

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
        - Newton 1687
    """

    _topics = ('mechanics', 'ode', 'second order', 'oscillation')

    def __init__(
        self,
        *,
        theta: float = 0.5,
        omega: float = 0.0,
        m: float = 1.0,
        g: float = 9.81,
        l: float = 1.0,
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
        self.theta = theta
        self.omega = omega
        self.m = m
        self.g = g
        self.l = l

    def _build_system(self) -> systems.System:
        """Return the system of a pendulum, whose angle follows Newton's second law `m l θ'' = -m g sin θ`."""
        bob = Element('bob', values={'theta': self.theta, "theta'": self.omega})
        swing = PendulumSwingInteraction('swing', target='bob', mass=self.m, length=self.l, g=self.g)
        return systems.System(self.label, elements=[bob], interactions=[swing])


SYSTEM = 'pendulum'
system = PendulumSystem(theta=2.5, omega=0.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=5)

# %%
# Period against amplitude
# ------------------------
# The exact period of a pendulum released from rest at `θ0` is `T = 4 K(sin^2(θ0 / 2)) sqrt(l / g)`, with `K` the
# complete elliptic integral of the first kind. The periods measured from the upward zero crossings of the angular
# velocity should lie on this curve, which starts at `2π sqrt(l / g)` and diverges at `θ0 = π`.


def measured_period(amplitude):
    """Return the mean period of a pendulum released from rest at an amplitude."""
    run = PendulumSystem(theta=amplitude, omega=0.0).prepare().simulate(horizon=np.arange(6001) * 0.005)
    times, velocity = np.asarray(run.times), np.ravel(run.get_values("bob.theta'"))
    crossings = times[1:][(velocity[:-1] < 0) & (velocity[1:] >= 0)]
    return np.diff(crossings).mean()


amplitudes = np.linspace(0.2, 3.0, 12)
grid = np.linspace(0.01, 3.1, 300)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, 4 * ellipk(np.sin(grid / 2) ** 2) / np.sqrt(9.81), color='black', label='exact period')
ax.plot(amplitudes, [measured_period(amplitude) for amplitude in amplitudes], 'o', label='simulated')
ax.axhline(2 * np.pi / np.sqrt(9.81), linestyle='--', color='grey', label='small swings')
ax.set_xlabel('amplitude θ0 (radians)')
ax.set_ylabel('period')
ax.set_title('Large swings take longer')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and it compiles Newton's law into one second-order
# equation of the angle.

check_system(PendulumSystem(theta=2.5, omega=0.0))
equations = symbolic(PendulumSystem().prepare().system_).equations
assert list(equations) == ['bob.theta']
assert 'sin(theta_bob(t))' in str(equations['bob.theta'].rhs())
