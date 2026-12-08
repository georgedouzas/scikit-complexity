"""Cooling systems.

A cup of coffee relaxes to the temperature of the room.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class CoffeeCupElement(Element):
    """Cup of coffee at the temperature `T`.

    Args:
        label:
            The label of the cup.

        T:
            The initial temperature of the coffee.

    Examples:
        >>> from skcomplex.systems.physics.heat import CoffeeCupElement
        >>> CoffeeCupElement('coffee', T=60.0).T
        60.0
    """

    def __init__(self, label: str, *, T: float = 90.0) -> None:
        super().__init__(label)
        self.T = T


class NewtonCoolingInteraction(Interaction):
    """Newton cooling of a body towards the temperature of the room.

    The temperature `T` of the target follows `T' = -k (T - room)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the body that cools.

        room:
            The temperature of the room.

        k:
            The rate of heat exchange.

    Examples:
        >>> from skcomplex.systems.physics.heat import NewtonCoolingInteraction
        >>> NewtonCoolingInteraction('cooling', target='coffee', k=0.2).k
        0.2
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        room: float = 20.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.room = room
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the temperature of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        T = context.target.T
        self.laws_ = [RateLaw(T.diff(context.t), -context.k * (T - context.room))]


class CoolingCoffeeSystem(BaseSystem):
    """A cup of coffee whose temperature relaxes to that of the room.

    The temperature follows `T' = -k (T - T_room)`.

    The heat flow is proportional to the discrepancy between the coffee and the room, a balancing feedback loop, so hot
    coffee cools and iced coffee warms, both exponentially with the time constant `1 / k`. The system has the
    temperature `coffee.T`.

    `simulate()` runs to time 60 in frames 0.5 apart by default.

    Args:
        T:
            The initial temperature of the coffee.

        room:
            The temperature of the room.

        k:
            The rate of heat exchange.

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
        - Newton 1701
        - Meadows 2008

    Examples:
        >>> from skcomplex.systems.physics.heat import CoolingCoffeeSystem
        >>> trajectory = CoolingCoffeeSystem(T=5.0).prepare().simulate(horizon=10.0)
        >>> round(float(trajectory.get_values('coffee.T')[0]), 1)
        5.0
    """

    _horizon = np.arange(121) * 0.5

    _topics = ('heat', 'ode', 'balancing feedback', 'stocks and flows')

    def __init__(
        self,
        *,
        T: float = 90.0,
        room: float = 20.0,
        k: float = 0.1,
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
        self.T = T
        self.room = room
        self.k = k

    def _build_system(self) -> System:
        """Return the system of a cup of coffee whose temperature relaxes to that of the room."""
        return System(
            self.label,
            elements=[CoffeeCupElement('coffee', T=self.T)],
            interactions=[NewtonCoolingInteraction('cooling', target='coffee', room=self.room, k=self.k)],
        )
