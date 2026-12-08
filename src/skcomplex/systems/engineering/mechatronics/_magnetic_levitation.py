"""Magnetic levitation: a conductive ball in a vacuum.

Alternating impulses of a field push and pull the ball.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.signals import PulseInteraction

IMPULSE_PERIOD = 4.0


class LevitatedBallElement(Element):
    """Conductive ball levitated in a vacuum, with the velocity `v`.

    The damping and the impulses of `MagneticLevitationSystem` change the velocity.

    Args:
        label:
            The label of the ball.

        v:
            The initial velocity.

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import LevitatedBallElement
        >>> LevitatedBallElement('ball', v=0.1).v
        0.1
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

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import DampingInteraction
        >>> DampingInteraction('damping', target='ball').b
        1.0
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

    `simulate()` runs to time 20 in frames 0.01 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import MagneticLevitationSystem
        >>> round(MagneticLevitationSystem(b=1.0, m=0.2).prepare().system_.elements[0].v, 4)
        0.0648
    """

    _horizon = np.arange(2001) * 0.01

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
