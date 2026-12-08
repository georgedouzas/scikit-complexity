"""Optimal growth: the consumption that maximises discounted utility.

The economy accumulates capital.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, log, oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import ObjectiveLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, OptimalControlSolver
from ....core.errors import ValidationError
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations

MIN_CONSUMPTION = 0.05
MAX_CONSUMPTION = 5.0
SOLVER = OptimalControlSolver(method_params={'nodes': 81})


def _get_saving_rate(s: SimpleNamespace) -> Expression:
    """Return the share of output saved, `1 - c / (A k^alpha)`, with the technology of the equations."""
    economy, saving = s.economy, s.equations
    rate: Expression = 1 - economy.c / (saving.A * economy.k**saving.alpha)
    return rate


OBSERVABLES = (Observable('saving_rate', _get_saving_rate),)


class OptimalConsumptionSystem(DynamicalSystem):
    """The Ramsey economy that chooses its consumption path.

    The path maximises its discounted utility and the value of the capital left at the horizon, the objective law
    `ObjectiveLaw(-utility, controls=[s.c], terminal=-value)`. Run with an optimal control solver from little
    capital, consumption rises with capital along the saddle path towards the modified golden rule, and the economy
    saves a falling share of its output. The system has the capital `economy.k`, the consumption `economy.c`, and the
    observable `saving_rate`.

    `simulate()` runs to time 40 in frames 0.5 apart by default.

    Args:
        k:
            The initial capital per worker.

        A:
            The total factor productivity.

        alpha:
            The capital share of output.

        delta:
            The depreciation rate.

        rho:
            The discount rate.

        v:
            The value per unit of capital left at the horizon.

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
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import OptimalConsumptionSystem
        >>> OptimalConsumptionSystem(rho=0.05).prepare().system_.get_params()['welfare__rho']
        0.05
    """

    _horizon = np.arange(81) * 0.5

    _topics = ('optimal control', 'growth', 'capital', 'collocation', 'ode')

    def __init__(
        self,
        *,
        k: float = 1.0,
        A: float = 1.0,
        alpha: float = 0.3,
        delta: float = 0.05,
        rho: float = 0.03,
        v: float = 0.7,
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
            element='economy',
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
        self.k = k
        self.A = A
        self.alpha = alpha
        self.delta = delta
        self.rho = rho
        self.v = v

    @staticmethod
    def _get_utility(s: SimpleNamespace) -> Expression:
        """Return the discounted utility of consumption per unit time.

        It is `exp(-rho t) log(c)`.
        """
        utility: Expression = exp(-s.rho * s.t) * log(s.target.c)
        return utility

    @staticmethod
    def _get_capital_value(s: SimpleNamespace) -> Expression:
        """Return the discounted value of the capital left at the horizon.

        It is `exp(-rho T) v k(T)`.
        """
        value: Expression = exp(-s.rho * s.t) * s.v * s.target.k
        return value

    def _check(self) -> None:
        """Raise an error for a parameter outside its allowed values.

        Raises:
            ValidationError:
                The technology, the share of capital, or the discount rate is not positive, or the depreciation or the
                value of capital is negative, named in the message.
        """
        super()._check()
        for name, value in (('A', self.A), ('alpha', self.alpha), ('rho', self.rho)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('delta', self.delta), ('v', self.v)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the net saving, and the utility and capital value that the consumption maximises."""
        welfare = Interaction(
            'welfare',
            roles={'target': self._get_element_label()},
            laws=lambda s: [
                ObjectiveLaw(-self._get_utility(s), controls=[s.target.c], terminal=-self._get_capital_value(s)),
            ],
            params=self._get_parameters(),
        )
        return [*super()._get_interactions(), welfare]

    @staticmethod
    def _get_net_saving(s: SimpleNamespace) -> Expression:
        """Return the output not consumed minus depreciation, `A k^alpha - delta k - c`."""
        economy = s.target
        rate: Expression = s.A * economy.k**s.alpha - s.delta * economy.k - economy.c
        return rate

    def _get_states(self) -> dict[str, object]:
        """Return the capital and the consumption, which the welfare steers, by name."""
        return {
            'k': self.k,
            'c': 0.5,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {'A': self.A, 'alpha': self.alpha, 'delta': self.delta, 'rho': self.rho, 'v': self.v}

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the capital and the consumption."""
        return {
            'k': RealSet.open(0, oo),
            'c': RealSet.closed(MIN_CONSUMPTION, MAX_CONSUMPTION),
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model parameters."""
        return {
            'k': self._get_net_saving,
        }
