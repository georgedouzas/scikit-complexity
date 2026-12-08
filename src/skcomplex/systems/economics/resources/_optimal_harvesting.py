"""Optimal harvesting: the effort that maximises the profit of a resource.

The resource is renewable. The profit is discounted.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import ObjectiveLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, OptimalControlSolver
from ....core.errors import ValidationError
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations

MAX_EFFORT = 1.0
SOLVER = OptimalControlSolver(method_params={'nodes': 101, 'scheme': 'trapezoidal'})


def _catch(s: SimpleNamespace) -> Expression:
    """Return the catch per unit time, `q E x`, with the catchability of the equations."""
    catch: Expression = s.equations.q * s.resource.effort * s.resource.x
    return catch


OBSERVABLES = (Observable('catch', _catch),)


class OptimalHarvestingSystem(DynamicalSystem):
    """A logistic resource harvested with the effort that maximises its profit.

    The profit is discounted, and the objective law `ObjectiveLaw(-profit, controls=[s.effort])` maximises it
    over the effort, which lies between 0 and 1. Run with an optimal control solver, the effort starts at a bound,
    drives the stock to the level `x*` where `r (1 - 2 x* / K) + c r (1 - x* / K) / (p q x* - c) = delta`, holds it
    there with the effort `r (1 - x* / K) / q`, and rises to its largest value at the end of the horizon, when the stock
    left has no value. The system has the stock `resource.x`, the effort `resource.effort`, and the observable `catch`.

    `simulate()` runs to time 20 in frames 0.2 apart by default.

    Args:
        x:
            The initial stock.

        r:
            The intrinsic growth rate.

        K:
            The carrying capacity.

        q:
            The catchability.

        p:
            The price per unit of catch.

        c:
            The cost per unit of effort.

        delta:
            The discount rate.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Clark 1990

    Examples:
        >>> from skcomplex.systems.economics.resources import OptimalHarvestingSystem
        >>> OptimalHarvestingSystem(delta=0.05).prepare().system_.get_params()['profit__delta']
        0.05
    """

    _horizon = np.arange(101) * 0.2

    _topics = ('optimal control', 'harvesting', 'bang-bang', 'singular arc', 'ode')

    def __init__(
        self,
        *,
        x: float = 1.0,
        r: float = 1.0,
        K: float = 1.0,
        q: float = 1.0,
        p: float = 1.0,
        c: float = 0.2,
        delta: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='resource',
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
        self.x = x
        self.r = r
        self.K = K
        self.q = q
        self.p = p
        self.c = c
        self.delta = delta

    @staticmethod
    def _get_profit(s: SimpleNamespace) -> Expression:
        """Return the discounted profit per unit time, `exp(-delta t) (p q x - c) E`."""
        margin = s.p * s.q * s.target.x - s.c
        profit: Expression = exp(-s.delta * s.t) * margin * s.target.effort
        return profit

    def _check(self) -> None:
        """Raise an error for a parameter outside its allowed values.

        Raises:
            ValidationError:
                The growth rate, the capacity, or the catchability is not positive, or the price, the cost, or the
                discount rate is negative, named in the message.
        """
        super()._check()
        for name, value in (('r', self.r), ('K', self.K), ('q', self.q)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('p', self.p), ('c', self.c), ('delta', self.delta)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the regrowth less the catch, and the profit that the effort maximises."""
        profit = Interaction(
            'profit',
            roles={'target': self._get_element_label()},
            laws=lambda s: [ObjectiveLaw(-self._get_profit(s), controls=[s.target.effort])],
            params=self._get_parameters(),
        )
        return [*super()._get_interactions(), profit]

    def _get_states(self) -> dict[str, object]:
        """Return the stock and the effort, which the profit steers, by name."""
        return {
            'x': self.x,
            'effort': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {'r': self.r, 'K': self.K, 'q': self.q, 'p': self.p, 'c': self.c, 'delta': self.delta}

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stock and the effort."""
        return {
            'x': RealSet.closed_open(0, oo),
            'effort': RealSet.closed(0, MAX_EFFORT),
        }

    def _get_equations(self) -> Equations:
        """Return the regrowth less the catch."""
        return {
            'x': lambda s: s.r * s.target.x * (1 - s.target.x / s.K) - s.q * s.target.effort * s.target.x,
        }
