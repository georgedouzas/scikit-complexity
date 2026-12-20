"""
# Magnetic levitation under alternating impulses

A small conductive ball moves in a vacuum under a field that pushes and pulls it with short impulses of alternating
sign. Between the impulses its velocity relaxes, `v' + b v = 0`, and the impulses at the times `4 k - 1` and `4 k + 1`
change it by `m` and `-m`. The velocity is a periodic, discontinuous wave that Trzaska writes in closed form with a
triangular and a rectangular wave.
"""

# %%
# The example builds `MagneticLevitationSystem` with `b = 1` and `m = 0.2`, and starts on its periodic solution. The
# default blueprint shows the velocity.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.signals import PulseInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

IMPULSE_PERIOD = 4.0


class LevitatedBallElement(Element):
    """Conductive ball levitated in a vacuum, with the velocity `v`.

    The damping and the impulses of `MagneticLevitationSystem` change the velocity.

    Args:
        label:
            The label of the ball.

        v:
            The initial velocity.
    """

    def __init__(self, label: str, *, v: float = 0.0) -> None:
        super().__init__(label)
        self.v = v


class DampingInteraction(Interaction):
    """Damping that relaxes the velocity of the target at the rate `b`, as `v' = -b v`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element whose velocity relaxes.

        b:
            The damping rate.
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        b: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of the velocity.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        v = context.target.v
        self.laws_: list[BaseLaw] = [RateLaw(v.diff(context.t), -context.b * v)]


class MagneticLevitationSystem(BaseSystem):
    """A conductive ball levitated in a vacuum by a field.

    The field pushes and pulls it with alternating impulses. The velocity follows
    `v' + b v = m Σ_k [δ(t + 1 - 4 k) - δ(t - 1 - 4 k)]`: it relaxes freely, rises by `m` at the times `4 k - 1`, and
    falls by `m` at the times `4 k + 1`. Its periodic solution, with the triangular wave
    `τ(t) = (2 / π) arcsin(sin(π t / 2))` and the rectangular wave `e(t) = sign(cos(π t / 2))`, is
    `v = m / (2 cosh b) exp(-b τ(t) e(t)) e(t)`, which the ball follows from the start when it starts at
    `m / (2 cosh b)`. The system has the velocity `ball.v`, raised by the impulses `push` and lowered by the impulses
    `pull`.

    Args:
        v:
            The initial velocity, or `None` for the value `m / (2 cosh b)` of the periodic solution at time 0.

        b:
            The damping rate.

        m:
            The strength of every impulse.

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
        - Pilipchuk 2010
        - Trzaska 2023
    """

    _topics = ('mechatronics', 'levitation', 'impulses', 'events', 'ode')

    def __init__(
        self,
        *,
        v: float | None = None,
        b: float = 1.0,
        m: float = 0.2,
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
        self.v = v
        self.b = b
        self.m = m

    def _build_system(self) -> System:
        """Return the ball, its damping, and the impulses that push and pull it."""
        start = self.m / (2 * math.cosh(self.b)) if self.v is None else self.v
        push = {'v': lambda s: s.target.v + self.m}
        pull = {'v': lambda s: s.target.v - self.m}
        return System(
            self.label,
            elements=[LevitatedBallElement('ball', v=start)],
            interactions=[
                DampingInteraction('damping', target='ball', b=self.b),
                PulseInteraction('push', target='ball', reset=push, period=IMPULSE_PERIOD, start=3.0),
                PulseInteraction('pull', target='ball', reset=pull, period=IMPULSE_PERIOD, start=1.0),
            ],
        )


SYSTEM = 'magnetic_levitation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = MagneticLevitationSystem().prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# The closed-form periodic solution
# ---------------------------------
# With `τ(t) = (2 / π) arcsin(sin(π t / 2))` and `e(t) = sign(cos(π t / 2))`, the periodic velocity is
# `v = m / (2 cosh b) exp(-b τ e) e`. The simulated velocity should lie on it for every damping.

fig, ax = plt.subplots(figsize=(7, 4))
for damping in [0.5, 1.0, 2.0]:
    trajectory = MagneticLevitationSystem(b=damping).prepare().simulate(horizon=8)
    times = trajectory.times
    tau = 2 / np.pi * np.arcsin(np.sin(np.pi * times / 2))
    wave = np.sign(np.cos(np.pi * times / 2))
    exact = 0.2 / (2 * np.cosh(damping)) * np.exp(-damping * tau * wave) * wave
    ax.plot(times, np.ravel(trajectory.get_values('ball.v')), label=f'b = {damping}')
    ax.plot(times, exact, linestyle=':', color='black')
ax.set_xlabel('time')
ax.set_ylabel('velocity v')
ax.set_title('Simulated velocity and the closed form (dotted)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the ball follows Trzaska's periodic solution from its
# start.

check_system(MagneticLevitationSystem())

b, m = 1.0, 0.2
checked = MagneticLevitationSystem(b=b, m=m).prepare().simulate(horizon=np.arange(2001) * 0.01)
times, v = checked.times, np.ravel(checked.get_values('ball.v'))
tau = 2 / np.pi * np.arcsin(np.sin(np.pi * times / 2))
wave = np.sign(np.cos(np.pi * times / 2))
exact = m / (2 * np.cosh(b)) * np.exp(-b * tau * wave) * wave
away = np.abs(np.cos(np.pi * times / 2)) > 0.05
np.testing.assert_allclose(v[away], exact[away], atol=1e-5)
