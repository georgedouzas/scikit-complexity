"""
# Driven damped oscillator

A weakly damped mass on a spring is pushed at its natural frequency: the transient dies away and the oscillation grows
to a steady amplitude far larger than the push, the resonance of the response curve.
"""

# %%
# The mass starts at rest and the force `F = 0.5` drives it at its natural frequency `ω = 1` with the damping
# `c = 0.1`. The default blueprint shows the displacement swelling to its steady amplitude `F / (c ω) = 5`.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.physics.particles import (
    InertiaInteraction,
    LinearDragInteraction,
    PeriodicForceInteraction,
    RestoringForceInteraction,
)
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System
from skcomplex.core.types import Observable


class DrivenDampedOscillatorSystem(systems.BaseSystem):
    """A mass on a spring with damping and a periodic force.

    The mass follows `m x'' = -k x - c x' + F cos(ω t)`.

    The system has the mass `mass` in one dimension, with the displacement `mass.x` and the velocity `mass.x'`, and
    the interaction `inertia` holds its mass.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity.

        m:
            The mass.

        k:
            The stiffness.

        c:
            The damping coefficient.

        F:
            The amplitude of the driving force.

        omega:
            The angular frequency of the driving force.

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

    _topics = ('mechanics', 'ode', 'second order', 'oscillation', 'forcing')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.0,
        m: float = 1.0,
        k: float = 1.0,
        c: float = 0.1,
        F: float = 0.0,
        omega: float = 1.0,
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
        self.m = m
        self.k = k
        self.c = c
        self.F = F
        self.omega = omega

    def _build_system(self) -> systems.System:
        """Return the system of a mass on a spring with damping and a periodic force."""
        return systems.System(
            self.label,
            elements=[Element('mass', values={'x': self.x, "x'": self.v})],
            interactions=[
                InertiaInteraction('inertia', target='mass', mass=self.m),
                RestoringForceInteraction('spring', target='mass', k=self.k),
                LinearDragInteraction('damping', target='mass', gamma=self.c),
                PeriodicForceInteraction('drive', target='mass', F=self.F, omega=self.omega),
            ],
        )


SYSTEM = 'driven_damped_oscillator'

system = DrivenDampedOscillatorSystem(x=0.0, v=0.0, c=0.1, F=0.5, omega=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(1801) * 0.05)

# %%
# Resonance curve
# ---------------
# After the transient the response has the driving frequency and the amplitude
# `F / sqrt((k - m ω^2)^2 + (c ω)^2)`. The steady amplitudes measured over a sweep of the driving frequency should lie
# on that curve, with its sharp peak at the natural frequency.

frequencies = np.linspace(0.5, 1.5, 21)
amplitudes = []
for frequency in frequencies:
    run = (
        DrivenDampedOscillatorSystem(x=0.0, v=0.0, c=0.1, F=0.5, omega=frequency)
        .prepare()
        .simulate(horizon=np.arange(3001) * 0.05)
    )
    steady = np.ravel(run.get_values('mass.x'))[np.asarray(run.times) > 100]
    amplitudes.append(np.abs(steady).max())
grid = np.linspace(0.5, 1.5, 300)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, 0.5 / np.sqrt((1 - grid**2) ** 2 + (0.1 * grid) ** 2), color='black', label='theory')
ax.plot(frequencies, amplitudes, 'o', label='simulated')
ax.set_xlabel('driving frequency ω')
ax.set_ylabel('steady amplitude')
ax.set_title('Resonance of the driven damped oscillator')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the particle forces it is built of each give their
# exact solution: one inertia holds the mass of every member, drag decays the velocity at the rate `gamma / m`, a
# periodic force moves a free mass as a cosine, and a restoring force oscillates about its center.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(DrivenDampedOscillatorSystem(x=0.0, v=0.0, c=0.1, F=0.5, omega=1.0))
TIGHT = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _springs(mass):
    """Return balls on springs whose masses one inertia holds."""
    return System(
        elements=[PointElement('balls', x=1.0, n_members=3)],
        interactions=[
            InertiaInteraction('inertia', target='balls', mass=mass),
            RestoringForceInteraction('spring', target='balls', k=1.0),
            LinearDragInteraction('air', target='balls', gamma=0.0),
        ],
        solver=TIGHT,
    )


balls = _springs([1.0, 4.0, 9.0]).prepare().simulate(horizon=_horizon(3, 0.5))
expected = np.cos(balls.times[:, None] / np.array([1.0, 2.0, 3.0]))
np.testing.assert_allclose(balls.get_values('balls.x'), expected, atol=1e-6)
shared_mass = _springs(1.0)
assert [name for name in shared_mass.get_params() if name.endswith('mass')] == ['inertia__mass']
shared_mass.set_params(inertia__mass=[4.0, 4.0, 4.0])
balls = shared_mass.prepare().simulate(horizon=_horizon(3, 0.5))
np.testing.assert_allclose(balls.get_values('balls.x')[:, 0], np.cos(balls.times / 2.0), atol=1e-6)

ball, inertia = Element('ball', values={'x': 0.0, 'y': 0.0}), InertiaInteraction('inertia', target='ball', mass=4.0)
drag = LinearDragInteraction('air', target='ball', gamma=2.0, coordinates=('x', 'y'))
dragged = System(elements=[ball], interactions=[inertia, drag], solver=TIGHT).prepare()
dragged = dragged.prepare({"ball.x'": 2.0, "ball.y'": -1.0}).simulate(horizon=_horizon(4, 0.5))
decay = np.exp(-0.5 * dragged.times)
np.testing.assert_allclose(dragged.get_values("ball.x'"), 2.0 * decay, rtol=1e-7)
np.testing.assert_allclose(dragged.get_values("ball.y'"), -decay, rtol=1e-7)

ball, inertia = PointElement('ball'), InertiaInteraction('inertia', target='ball', mass=2.0)
force = PeriodicForceInteraction('drive', target='ball', F=3.0, omega=2.0)
pushed = System(elements=[ball], interactions=[inertia, force], solver=TIGHT).prepare().simulate(_horizon(3, 0.1))
expected = 3.0 * (1 - np.cos(2.0 * pushed.times)) / (2.0 * 4.0)
np.testing.assert_allclose(pushed.get_values('ball.x'), expected, atol=1e-8)

ball, inertia = PointElement('ball', x=2.0), InertiaInteraction('inertia', target='ball', mass=2.0)
trap = RestoringForceInteraction('trap', target='ball', k=8.0, center=1.0)
trapped = System(elements=[ball], interactions=[inertia, trap], solver=TIGHT).prepare().simulate(_horizon(3, 0.1))
np.testing.assert_allclose(trapped.get_values('ball.x'), 1.0 + np.cos(2.0 * trapped.times), atol=1e-6)
