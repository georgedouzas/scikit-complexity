"""Markets systems: prices that adjust continuously to excess demand."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


class RiccatiPricesSystem(DynamicalSystem):
    """A price that moves with excess demand.

    Demand is linear and supply is quadratic and saturating. The price follows the Riccati equation `dP/dt = k (D - S)`
    with demand `D = beta - lam P` and supply `S = delta + alpha P + gamma P^2`. When
    `(lam + alpha)^2 > 4 gamma (delta - beta)` there are two equilibrium prices, and prices below the larger one
    converge to the smaller one. Otherwise the price blows up in finite time. The system has the price `market.P`.

    `simulate()` runs to time 10 in frames 0.1 apart by default.

    Args:
        price:
            The initial price.

        k:
            The speed of the price adjustment.

        beta:
            The demand at price zero.

        lam:
            The slope of the demand.

        delta:
            The supply at price zero.

        alpha:
            The linear intensity of the supply.

        gamma:
            The quadratic intensity of the supply, negative for saturation.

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
        - Forrest 2018

    Examples:
        >>> from skcomplex.systems.economics.markets import RiccatiPricesSystem
        >>> RiccatiPricesSystem(gamma=-0.2).prepare().system_.get_params()['equations__gamma']
        -0.2
    """

    _horizon = np.arange(101) * 0.1

    _topics = ('market', 'riccati', 'ode')

    def __init__(
        self,
        *,
        price: float = 1.0,
        k: float = 1.0,
        beta: float = 10.0,
        lam: float = 1.0,
        delta: float = 1.0,
        alpha: float = 2.0,
        gamma: float = -0.1,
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
            element='market',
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
        self.price = price
        self.k = k
        self.beta = beta
        self.lam = lam
        self.delta = delta
        self.alpha = alpha
        self.gamma = gamma

    @staticmethod
    def _get_excess_demand(s: SimpleNamespace) -> Expression:
        """Return the rate of the price.

        It is `k` times the demand `beta - lam P` less supply `delta + alpha P + g P^2`.
        """
        price = s.target.P
        demand = s.beta - s.lam * price
        supply = s.delta + s.alpha * price + s.gamma * price**2
        return s.k * (demand - supply)

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'P': self.price,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'k': self.k,
            'beta': self.beta,
            'lam': self.lam,
            'delta': self.delta,
            'alpha': self.alpha,
            'gamma': self.gamma,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model parameters."""
        return {
            'P': self._get_excess_demand,
        }
