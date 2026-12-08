"""Minimum-time control: a linear plant steered to the origin.

A sampled bang-bang control steers it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, abs_symbolic, sqrt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import sign, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.signals import PulseInteraction

PLANTS = {'free_particle': 0.0, 'harmonic_oscillator': -1.0, 'saddle': 1.0}
CIRCLES_END = 2


class BangBangPlantElement(Element):
    """Second-order linear plant at the position `x` with the held control `u`.

    Its velocity is the derivative `x'`, and `BangBangPlantInteraction` moves it.

    Args:
        label:
            The label of the plant.

        x:
            The initial position.

        u:
            The initial control, -1 or 1.

        values:
            Further values by name, such as the initial velocity `"x'"`.

    Examples:
        >>> from skcomplex.systems.engineering.control import BangBangPlantElement
        >>> BangBangPlantElement('plant', u=-1.0).u
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        u: Annotated[float, FiniteEnumeratedSet([-1, 1])] = 1.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x
        self.u = u


class BangBangPlantInteraction(Interaction):
    """Motion of a second-order linear plant under a bang-bang control.

    The control is held between samples, and it steers the plant to the origin. The plant follows `x'' = a x + u` with
    the control `u` of size 1, `a = 0` for a free particle, `a = -1` for a harmonic oscillator, and `a = 1` for a
    saddle. The control stays constant between samples, and at every sample takes `-1` above the switching curve
    `x' = g(x)` of the plant and `1` below it. The curve is made of the two trajectories of the plant under `u = 1` and
    `u = -1` that reach the origin: `g(x) = -sign(x) sqrt(2 |x|)` for the free particle, the half circles
    `g(x) = sqrt(1 - (x + 1)^2)` on `[-2, 0]` and `-sqrt(1 - (x - 1)^2)` on `[0, 2]`, and 0 outside, for the harmonic
    oscillator, and `g(x) = sqrt(x^2 - 2 x)` for `x <= 0` and `-sqrt(x^2 + 2 x)` for `x >= 0` for the saddle.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the plant.

        a:
            The coefficient of the position in the acceleration, 0, -1, or 1.

    Examples:
        >>> from skcomplex.systems.engineering.control import BangBangPlantInteraction
        >>> BangBangPlantInteraction('motion', target='plant', a=-1.0).a
        -1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, FiniteEnumeratedSet([-1, 0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion of the plant under the held control.

        Args:
            context:
                The namespace of the plant, the time `t`, and the parameters.
        """
        super()._prepare(context)
        plant, t = context.target, context.t
        self.laws_: list[BaseLaw] = [RateLaw(plant.x.diff(t, 2), context.a * plant.x + plant.u)]

    @staticmethod
    def _get_switching_curve(plant: str, x: Expression) -> Expression:
        """Return the velocity `g(x)` of the switching curve of a plant at a position.

        Args:
            plant:
                The plant, `'free_particle'`, `'harmonic_oscillator'`, or `'saddle'`.

            x:
                The position, a number or a symbol.

        Returns:
            velocity:
                The velocity of the switching curve.

        Raises:
            ParameterError:
                The plant is unknown.
        """
        if plant == 'free_particle':
            curve: Expression = -sign(x) * sqrt(2 * abs_symbolic(x))
        elif plant == 'harmonic_oscillator':
            left = sqrt(abs_symbolic(1 - (x + 1) ** 2))
            right = -sqrt(abs_symbolic(1 - (x - 1) ** 2))
            curve = where(abs_symbolic(x) > CIRCLES_END, 0, where(x < 0, left, right))
        elif plant == 'saddle':
            curve = where(x <= 0, sqrt(abs_symbolic(x**2 - 2 * x)), -sqrt(abs_symbolic(x**2 + 2 * x)))
        else:
            error_msg = f'Unknown plant {plant!r}. Use one of {", ".join(PLANTS)}.'
            raise ParameterError(error_msg)
        return curve

    @staticmethod
    def _get_control(plant: str, x: Expression, y: Expression) -> Expression:
        """Return the bang-bang control of a plant.

        It is -1 above its switching curve and 1 below it.

        Args:
            plant:
                The plant, `'free_particle'`, `'harmonic_oscillator'`, or `'saddle'`.

            x:
                The position.

            y:
                The velocity.

        Returns:
            control:
                The control.
        """
        control: Expression = where(y > BangBangPlantInteraction._get_switching_curve(plant, x), -1, 1)
        return control


class MinimumTimeControlSystem(BaseSystem):
    """A linear plant steered to the origin of its phase space in minimum time.

    A sampled bang-bang control steers it. The plant follows `x'' = a x + u` with `|u| <= 1`: a free particle,
    `x'' = u`, a harmonic oscillator, `x'' + x = u`, or an unstable saddle, `x'' - x = u`. Pontryagin's maximum
    principle makes the minimum-time control bang-bang, `u = ±1`, with the switch on the curve of the two trajectories
    under `u = 1` and `u = -1` that reach the origin: the control is -1 above the curve and 1 below it. As in Dilão's
    examples, the controller samples the position and the velocity every `interval` and holds the control until the next
    sample, so the plant reaches a neighbourhood of the origin, whose size shrinks with the interval, and stays there. A
    free particle from `(x, v)` above the curve reaches the origin at the time `v + 2 sqrt(x + v^2 / 2)`, about 6.47 for
    the defaults. Only the states between the lines `y = -(x + 1)` and `y = -(x - 1)` of the saddle are controllable,
    and from the others the plant escapes to infinity.

    The system has the position `plant.x`, the velocity `plant.x'`, and the control `plant.u`, which the samples
    `sample` set.

    `simulate()` runs to time 10 in frames 0.01 apart by default.

    Args:
        x:
            The initial position.

        v:
            The initial velocity.

        plant:
            The plant, `'free_particle'`, `'harmonic_oscillator'`, or `'saddle'`.

        interval:
            The time between two samples of the controller.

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

    Raises:
        ParameterError:
            The plant is unknown, or the interval is not positive.

    References:
        - Pontryagin et al. 1962
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.engineering.control import MinimumTimeControlSystem
        >>> MinimumTimeControlSystem(plant='saddle', x=0.5, v=0.0).prepare().system_.elements[0].u
        -1.0
    """

    _horizon = np.arange(1001) * 0.01

    _topics = ('control', 'bang-bang', 'optimal control', 'pontryagin', 'events', 'ode')

    def __init__(
        self,
        *,
        x: float = 3.0,
        v: float = 2.0,
        plant: str = 'free_particle',
        interval: float = 0.1,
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
        self.plant = plant
        self.interval = interval

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        if self.plant not in PLANTS:
            error_msg = f'Unknown plant {self.plant!r}. Use one of {", ".join(PLANTS)}.'
            raise ParameterError(error_msg)
        if not self.interval > 0:
            error_msg = f'The interval of the samples is {self.interval!r}. Give a positive number.'
            raise ParameterError(error_msg)
        start = float(BangBangPlantInteraction._get_control(self.plant, self.x, self.v))
        sample = {'u': lambda s: BangBangPlantInteraction._get_control(self.plant, s.target.x, s.target.x.diff(s.t))}
        return System(
            self.label,
            elements=[BangBangPlantElement('plant', x=self.x, u=start, values={"x'": self.v})],
            interactions=[
                BangBangPlantInteraction('motion', target='plant', a=PLANTS[self.plant]),
                PulseInteraction('sample', target='plant', reset=sample, period=self.interval, start=self.interval),
            ],
        )
