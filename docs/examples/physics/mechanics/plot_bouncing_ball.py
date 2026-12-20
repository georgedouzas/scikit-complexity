"""
# Bouncing ball

A ball dropped on the floor bounces lower and lower, each bounce shorter than the last by the coefficient of
restitution, so infinitely many bounces fit before a finite time, the Zeno time, when the ball comes to rest.
"""

# %%
# The ball is dropped from rest at height 1 with `e = 0.8`, so the Zeno time is `sqrt(2 h / g) (1 + e) / (1 - e)`,
# about 4.06. The run stops shortly before it. The default blueprint shows the height and the velocity, which jumps
# from negative to positive at every impact.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics_mechanics import UniformGravityInteraction
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import EventLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable, Role


class BouncingBallElement(Element):
    """Ball at the height `h` above a floor.

    The height `h` and its derivative `h'`, the vertical velocity, change under the laws of gravity and of the
    impacts.

    Args:
        label:
            The label of the ball.

        h:
            The initial height.

        values:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(self, label: str, *, h: float = 1.0, values: Mapping[str, object] | None = None) -> None:
        super().__init__(label, values=values)
        self.h = h


class FloorImpactInteraction(Interaction):
    """Impact of a ball on the floor `h = 0`, which reverses its vertical velocity and scales it by `e`.

    When the height `h` of the target falls to zero, the velocity `h'` becomes `-e h'`, with the coefficient of
    restitution `e`. It is a bouncing ball, a dropped phone, or a hopping robot.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ball, whose height is `h`.

        e:
            The coefficient of restitution, the ratio of the speeds after and before the impact.
    """

    _law_classes = (EventLaw,)

    def __init__(self, label: str, *, target: Role, e: Annotated[float, RealSet.closed(0, 1)] = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.e = e

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the event of the impact, which reverses the vertical velocity.

        Args:
            context:
                The namespace of the ball, the time `t`, and the restitution.
        """
        super()._prepare(context)
        height = context.target.h
        velocity = height.diff(context.t)
        reset = {velocity: velocity - (1 + context.e) * velocity}
        self.laws_ = [EventLaw(height, reset, direction=-1, label=self.label)]


class BouncingBallSystem(systems.BaseSystem):
    """A ball that falls under gravity and bounces off the floor.

    The ball loses speed by a coefficient of restitution.

    Every impact is an event that reverses the velocity and scales it by `e`. The impacts accumulate at the Zeno time
    `sqrt(2 h / g) (1 + e) / (1 - e)` for a ball dropped from rest, so runs should end before it. The system has the
    height `ball.h` and its velocity `ball.h'`.

    Args:
        h:
            The initial height.

        v:
            The initial vertical velocity.

        g:
            The gravitational acceleration.

        e:
            The coefficient of restitution.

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
        - Strogatz 2015
        - Hairer, Nørsett, and Wanner 1993
    """

    _topics = ('mechanics', 'events', 'impacts')

    def __init__(
        self,
        *,
        h: float = 1.0,
        v: float = 0.0,
        g: float = 9.81,
        e: float = 0.8,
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
        self.h = h
        self.v = v
        self.g = g
        self.e = e

    def _build_system(self) -> systems.System:
        """Return the system of a ball that falls under gravity and bounces off the floor."""
        return systems.System(
            self.label,
            elements=[BouncingBallElement('ball', h=self.h, values={"h'": self.v})],
            interactions=[
                UniformGravityInteraction('gravity', target='ball', g=self.g, coordinate='h'),
                FloorImpactInteraction('impact', target='ball', e=self.e),
            ],
        )


SYSTEM = 'bouncing_ball'

system = BouncingBallSystem(h=1.0, v=0.0, e=0.8)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=3.8)

# %%
# Impact times
# ------------
# The first impact happens at `t0 = sqrt(2 h / g)`, and each flight after an impact lasts `e` times the previous one,
# so the `n`-th impact happens at `t0 (1 + 2 e (1 - e^n) / (1 - e))`. The impacts located by the event detection
# should lie on this geometric series, which converges to the Zeno time.

impacts = np.array([event.time for event in trajectory.events])
first = np.sqrt(2 / 9.81)
counts = np.arange(len(impacts))
predicted = first * (1 + 2 * 0.8 * (1 - 0.8**counts) / (1 - 0.8))
zeno = first * 1.8 / 0.2
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(counts, impacts, 'o', label='simulated impacts')
ax.plot(counts, predicted, color='black', label='geometric series')
ax.axhline(zeno, linestyle='--', color='grey', label=f'Zeno time {zeno:.2f}')
ax.set_xlabel('impact number n')
ax.set_ylabel('time of the impact')
ax.set_title('Impacts accumulate at the Zeno time')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(BouncingBallSystem(h=1.0, v=0.0, e=0.8))
