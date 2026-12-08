"""Optimal vaccination of an epidemic.

The vaccination rate balances the burden of an epidemic against the cost of vaccines.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import ObjectiveLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, OptimalControlSolver
from ....core.errors import ValidationError
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations

MAX_RATE = 0.9
SIR_VACCINATION_SOLVER = OptimalControlSolver(method='pontryagin')


def _get_cost(s: SimpleNamespace) -> Expression:
    """Return the running cost of the epidemic.

    The cost is the infected fraction and the effort of vaccination.
    """
    population, burden = s.population, s.burden
    cost: Expression = burden.a * population.I + burden.b * population.u**2 / 2
    return cost


def _get_vaccinated(s: SimpleNamespace) -> Expression:
    """Return the susceptible people vaccinated per unit time, `u S`."""
    population = s.population
    vaccinated: Expression = population.u * population.S
    return vaccinated


class SIRVaccinationSystem(DynamicalSystem):
    """An SIR epidemic with the optimal vaccination rate.

    The rate minimises the burden of infections and vaccines, the objective law
    `ObjectiveLaw(a I + b u^2 / 2, controls=[s.target.u])`, with `u` between 0 and 0.9.

    Run with an optimal control solver, vaccination is strongest early, while many are susceptible, and the epidemic
    peaks lower than without vaccination. With no weight `a` on the infections the optimal rate is 0, the epidemic
    without control. The system has the fractions `population.S`, `population.I`, and `population.R`, the vaccination
    rate `population.u`, and the observables `vaccinated` and `cost`, the running cost.

    `simulate()` runs to time 30 in frames 0.2 apart by default.

    Args:
        S:
            The initial susceptible fraction.

        I:
            The initial infected fraction.

        beta:
            The transmission rate.

        gamma:
            The recovery rate.

        a:
            The weight of the infected fraction in the cost.

        b:
            The weight of the squared vaccination rate in the cost.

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
        - Lenhart and Workman 2007

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import SIRVaccinationSystem
        >>> SIRVaccinationSystem(beta=0.3).prepare().system_.get_params()['equations__beta']
        0.3
    """

    _horizon = np.arange(151) * 0.2

    _topics = ('optimal control', 'vaccination', 'sir', 'pontryagin', 'ode')

    def __init__(
        self,
        *,
        S: float = 0.99,
        I: float = 0.01,
        beta: float = 0.5,
        gamma: float = 0.1,
        a: float = 1.0,
        b: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('vaccinated', _get_vaccinated), Observable('cost', _get_cost)),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SIR_VACCINATION_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='population',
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
        self.S = S
        self.I = I
        self.beta = beta
        self.gamma = gamma
        self.a = a
        self.b = b

    def _check(self) -> None:
        """Raise an error for a rate or a weight of the cost that is out of its bounds.

        Raises:
            ValidationError:
                A rate or the weight `a` is negative, or the weight `b` is not positive.
        """
        super()._check()
        for name, value in {'beta': self.beta, 'gamma': self.gamma, 'a': self.a}.items():
            if value < 0:
                error_msg = f'SIRVaccinationSystem {self.label!r}: {name} is negative. Give a value of at least 0.'
                raise ValidationError(error_msg)
        if self.b <= 0:
            error_msg = f'SIRVaccinationSystem {self.label!r}: b is not positive. Give a value above 0.'
            raise ValidationError(error_msg)

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the flows between the fractions, and the burden that the vaccination rate minimises."""
        burden = Interaction(
            'burden',
            roles={'target': self._get_element_label()},
            laws=lambda s: [
                ObjectiveLaw(_get_cost(SimpleNamespace(population=s.target, burden=s)), controls=[s.target.u]),
            ],
            params={'a': self.a, 'b': self.b},
        )
        return [*super()._get_interactions(), burden]

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'S': self.S,
            'I': self.I,
            'R': max(1 - self.S - self.I, 0.0),
            'u': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the transmission and recovery rates."""
        return {'beta': self.beta, 'gamma': self.gamma}

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the fractions and of the vaccination rate, which the burden steers."""
        nonnegative = RealSet.closed_open(0, oo)
        return {
            'S': nonnegative,
            'I': nonnegative,
            'R': nonnegative,
            'u': RealSet.closed(0, MAX_RATE),
        }

    def _get_equations(self) -> Equations:
        """Return the flows between the fractions."""
        return {
            'S': lambda s: -self._get_infection(s) - s.target.u * s.target.S,
            'I': lambda s: self._get_infection(s) - s.gamma * s.target.I,
            'R': lambda s: s.gamma * s.target.I + s.target.u * s.target.S,
        }

    @staticmethod
    def _get_infection(s: SimpleNamespace) -> Expression:
        """Return the new infections per unit time, `beta S I`."""
        return s.beta * s.target.S * s.target.I
