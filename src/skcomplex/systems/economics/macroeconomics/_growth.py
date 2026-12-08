"""Macroeconomics systems: growth and business cycles."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


class EconomyElement(Element):
    """Economy described by its capital per worker.

    Args:
        label:
            The label of the economy.

        k:
            The initial capital per worker.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import EconomyElement
        >>> EconomyElement('country', k=1.0).k
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.k = k


class SolowGrowthInteraction(Interaction):
    """Solow growth of the capital per worker `k` of a target.

    It follows `dk/dt = s * k**alpha - delta * k`, the saving of a Cobb-Douglas output minus depreciation.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the economy.

        s:
            The saving rate.

        alpha:
            The output elasticity of capital.

        delta:
            The depreciation rate.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import SolowGrowthInteraction
        >>> SolowGrowthInteraction('solow', target='country', s=0.3).s
        0.3
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.3,
        delta: Annotated[float, RealSet.open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s = s
        self.alpha = alpha
        self.delta = delta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `s * k**alpha - delta * k` of the capital per worker as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        k = context.target.k
        self.laws_: list[BaseLaw] = [RateLaw(k, context.s * k**context.alpha - context.delta * k)]


class SolowSystem(BaseSystem):
    """An economy whose capital per worker approaches its steady state.

    It approaches through saving and depreciation. The system has the economy `economy`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        k:
            The initial capital per worker.

        s:
            The saving rate.

        alpha:
            The capital share of output.

        delta:
            The depreciation rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Solow 1956

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import SolowSystem
        >>> SolowSystem(s=0.3).prepare().system_.interactions[0].s
        0.3
    """

    _horizon = np.arange(201.0)

    _topics = ('growth', 'ode')

    def __init__(
        self,
        *,
        k: float = 1.0,
        s: float = 0.2,
        alpha: float = 0.3,
        delta: float = 0.05,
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
        self.k = k
        self.s = s
        self.alpha = alpha
        self.delta = delta

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        return System(
            self.label,
            elements=[EconomyElement('economy', k=self.k)],
            interactions=[
                SolowGrowthInteraction('growth', target='economy', s=self.s, alpha=self.alpha, delta=self.delta),
            ],
        )


class MultiplierAcceleratorSystem(DynamicalSystem):
    """Samuelson's multiplier-accelerator, `Y_{t+1} = c (1 + v) Y_t - c v Y_{t-1} + G`.

    Income oscillates around `G / (1 - c)`, with growing amplitude when `c v > 1` and complex characteristic roots. The
    system has the income `economy.Y` and its previous value `economy.Y_lag1`.

    `simulate()` runs to time 40 in frames 1 apart by default.

    Args:
        income:
            The income of the current period.

        previous:
            The income of the previous period.

        c:
            The marginal propensity to consume.

        v:
            The accelerator, the investment response to the change in consumption.

        G:
            The government spending.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Samuelson 1939

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import MultiplierAcceleratorSystem
        >>> MultiplierAcceleratorSystem(v=0.5).prepare().system_.get_params()['equations__v']
        0.5
    """

    _horizon = np.arange(41.0)

    _topics = ('business cycle', 'discrete map', 'second order')

    def __init__(
        self,
        *,
        income: float = 110.0,
        previous: float = 100.0,
        c: float = 0.8,
        v: float = 1.5,
        G: float = 20.0,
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
            element='economy',
            time='discrete',
            label=label,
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
        self.income = income
        self.previous = previous
        self.c = c
        self.v = v
        self.G = G

    @staticmethod
    def _get_next_income(s: SimpleNamespace) -> Expression:
        """Return the income of the next period, `c (1 + v) Y_t - c v Y_{t-1} + G`."""
        economy = s.target
        income: Expression = s.c * (1 + s.v) * economy.Y - s.c * s.v * economy.Y(t=s.t - 1) + s.G
        return income

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Y': self.income,
            'Y[-1]': self.previous,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'c': self.c,
            'v': self.v,
            'G': self.G,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model parameters."""
        return {
            'Y': self._get_next_income,
        }
