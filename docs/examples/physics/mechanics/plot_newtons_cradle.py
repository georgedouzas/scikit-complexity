"""
# Newton's cradle

The first ball of the cradle swings into the row, and the last one flies out with the same speed while the others stay
almost still: elastic collisions between equal masses pass the whole momentum and energy down the row.
"""

# %%
# Five balls of diameter 0.1 hang with gaps of 0.001, and the first starts towards the others at speed 0.5. The default
# blueprint shows the positions and velocities of the first three balls, where the velocity jumps from one ball to the
# next at every collision.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex import systems
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element, Interaction
from skcomplex.types import Observable, Role


class HangingBallElement(Element):
    """Ball hanging on a string.

    The ball swings with small amplitude about its rest position.

    The horizontal position is `x` and its derivative `x'` is the velocity. For small amplitudes the ball moves in the
    potential `g (x - rest)² / (2 length)` of `HangingSwingInteraction`.

    Args:
        label:
            The label of the ball.

        x:
            The initial horizontal position.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.x = x


class ElasticCollisionInteraction(Interaction):
    """Elastic collision of two equal masses in a row.

    The masses exchange their velocities when they touch.

    The collision is the event at which the gap `x_right - x_left - diameter` between the balls falls to zero, and
    equal masses swap their velocities in an elastic collision.

    Args:
        label:
            The label of the interaction.

        left:
            The path of the left ball, with a position `x` of order 2.

        right:
            The path of the right ball, with a position `x` of order 2.

        diameter:
            The diameter of the balls.
    """

    def __init__(
        self,
        label: str,
        *,
        left: Role,
        right: Role,
        diameter: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.left = left
        self.right = right
        self.diameter = diameter

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the event of the contact, which swaps the velocities of the balls.

        Args:
            context:
                The namespace of the two balls, the time `t`, and the diameter.
        """
        super()._prepare(context)
        t, left, right = (
            context.get_value('time'),
            context.get_value(f'{self.left}.x'),
            context.get_value(f'{self.right}.x'),
        )
        swap = {left.diff(t): right.diff(t), right.diff(t): left.diff(t)}
        self.laws_ = [
            DynamicLaw(
                events={
                    self.label: {'when': right - left - context.get_value('diameter'), 'reset': swap, 'direction': -1},
                },
            ),
        ]


class HangingSwingInteraction(Interaction):
    """Small swing of a hanging ball about its rest position.

    The position `x` of the target follows `x'' = -g (x - rest) / length`, with the gravity `g`, the rest position
    `rest`, and the length `length` of the string.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ball.

        g:
            The gravitational acceleration.

        rest:
            The rest position.

        length:
            The length of the string.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        rest: float = 0.0,
        length: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.rest = rest
        self.length = length

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the ball.

        Args:
            context:
                The namespace of the ball, the time `t`, and the constants.
        """
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time'), 2),
                rate=-context.get_value('g') * (x - context.get_value('rest')) / context.get_value('length'),
            ),
        ]


class NewtonsCradleSystem(systems.BaseSystem):
    """Newton's cradle.

    Pendulum balls in a row pass momentum along by elastic collisions.

    The balls swing with small amplitude about rest positions that leave a small gap between neighbours, so collisions
    are separate events. The first ball starts with a speed towards the others, and equal masses exchange velocities at
    every collision. The system has the horizontal positions `ball_<i>.x` and velocities `ball_<i>.x'`.

    Args:
        n_balls:
            The number of balls.

        speed:
            The initial speed of the first ball.

        diameter:
            The diameter of the balls.

        gap:
            The gap between neighbouring balls at rest.

        length:
            The length of the pendulums.

        g:
            The gravitational acceleration.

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
        - Hinch and Saint-Jean 1999
    """

    _topics = ('mechanics', 'events', 'impacts', 'momentum')

    def __init__(
        self,
        *,
        n_balls: int = 5,
        speed: float = 0.5,
        diameter: float = 0.1,
        gap: float = 0.001,
        length: float = 1.0,
        g: float = 9.81,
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
        self.n_balls = n_balls
        self.speed = speed
        self.diameter = diameter
        self.gap = gap
        self.length = length
        self.g = g

    def _build_system(self) -> systems.System:
        """Return the system of pendulum balls in a row that pass momentum along by elastic collisions."""
        spacing = self.diameter + self.gap
        elements = [
            HangingBallElement(f'ball_{index}', x=index * spacing, states={"x'": self.speed if index == 0 else 0.0})
            for index in range(self.n_balls)
        ]
        swings: list[BaseInteraction] = [
            HangingSwingInteraction(
                f'swing_{index}',
                target=f'ball_{index}',
                g=self.g,
                rest=index * spacing,
                length=self.length,
            )
            for index in range(self.n_balls)
        ]
        collisions: list[BaseInteraction] = [
            ElasticCollisionInteraction(
                f'collision_{index}',
                left=f'ball_{index}',
                right=f'ball_{index + 1}',
                diameter=self.diameter,
            )
            for index in range(self.n_balls - 1)
        ]
        return systems.System(self.label, components=[*elements, *swings, *collisions])


SYSTEM = 'newtons_cradle'

system = NewtonsCradleSystem(n_balls=5, speed=0.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.01, observers=[observer])

# %%
# Momentum passed down the row
# ----------------------------
# Equal masses exchange velocities at every collision, so the velocity of the first ball should pass to the last
# within an instant, keeping the speed 0.5, and come back to the first ball half a swing later, while the middle balls
# stay almost at rest.

times = np.asarray(trajectory.times)
velocities = np.stack([np.ravel(trajectory.get_values(f"ball_{index}.x'")) for index in range(5)], axis=1)
fig, ax = plt.subplots(figsize=(8, 4))
for index in range(5):
    ax.plot(times, velocities[:, index], label=f'ball {index}')
ax.set_xlabel('time')
ax.set_ylabel('velocity')
ax.set_title('The velocity jumps from the first ball to the last')
ax.legend(ncol=5, loc='lower center')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a cradle of three balls passes the momentum of the
# first ball to the last through two collisions.

check_system(NewtonsCradleSystem(n_balls=5, speed=0.5))
cradle = NewtonsCradleSystem(n_balls=3).prepare().simulate(horizon=0.2)
velocities = cradle.states[:, 1::2]
assert [event.label for event in cradle.events][:2] == ['collision_0', 'collision_1']
assert velocities[-1, -1] > 0.4
np.testing.assert_allclose(velocities[-1, :-1], [0.0, 0.0], atol=0.02)
