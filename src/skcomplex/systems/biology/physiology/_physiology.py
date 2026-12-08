"""Physiology systems: delayed feedback and excitable tissue."""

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
from ....core.components.laws.utils import hill
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class MackeyGlassElement(Element):
    """Blood cells of Mackey and Glass, with the number `x` of cells.

    Args:
        label:
            The label of the cells.

        x:
            The initial number of cells.

    Examples:
        >>> from skcomplex.systems.biology.physiology import MackeyGlassElement
        >>> MackeyGlassElement('cells').x
        0.5
    """

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 0.5) -> None:
        super().__init__(label)
        self.x = x


class MackeyGlassInteraction(Interaction):
    """Delayed production and loss of blood cells, `x' = beta x_tau / (1 + x_tau^n) - gamma x`.

    The production reads the number of cells `x_tau` a delay `tau` earlier.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells.

        beta:
            The rate of production.

        gamma:
            The rate of loss.

        n:
            The exponent of the feedback.

        tau:
            The delay of the production.

    Examples:
        >>> from skcomplex.systems.biology.physiology import MackeyGlassInteraction
        >>> MackeyGlassInteraction('production', target='cells').tau
        17.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: float = 0.2,
        gamma: float = 0.1,
        n: float = 10.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 17.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.gamma = gamma
        self.n = n
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the delayed production and the loss of the cells.

        Args:
            context:
                The namespace of the cells, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x = s.target.x
        history = x(t=s.t - s.tau)
        self.laws_ = [RateLaw(x, s.beta * history * (1 - hill(history, 1, s.n)) - s.gamma * x)]


class MackeyGlassSystem(BaseSystem):
    """The Mackey-Glass equation of blood cell production.

    It is `x' = beta x(t - tau) / (1 + x(t - tau)^n) - gamma x`.

    It is periodic for `tau = 6` and chaotic for `tau = 17`. The history before the start is the initial value. The
    system has the concentration `cells.x`.

    `simulate()` runs to time 500 in frames 0.5 apart by default.

    Args:
        x:
            The initial concentration, also its history.

        beta:
            The production rate.

        gamma:
            The decay rate.

        n:
            The steepness of the production feedback.

        tau:
            The delay of production.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Mackey and Glass 1977
        - Erneux 2009

    Examples:
        >>> from skcomplex.systems.biology.physiology import MackeyGlassSystem
        >>> MackeyGlassSystem(tau=6.0).prepare().system_.interactions[0].tau
        6.0
    """

    _horizon = np.arange(1001) * 0.5

    _topics = ('chaos', 'delay', 'physiology')

    def __init__(
        self,
        *,
        x: float = 0.5,
        beta: float = 0.2,
        gamma: float = 0.1,
        n: float = 10.0,
        tau: float = 17.0,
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
        self.beta = beta
        self.gamma = gamma
        self.n = n
        self.tau = tau

    def _build_system(self) -> System:
        """Return the Mackey-Glass equation of blood cell production."""
        return System(
            self.label,
            elements=[MackeyGlassElement('cells', x=self.x)],
            interactions=[
                MackeyGlassInteraction(
                    'production',
                    target='cells',
                    beta=self.beta,
                    gamma=self.gamma,
                    n=self.n,
                    tau=self.tau,
                ),
            ],
        )
