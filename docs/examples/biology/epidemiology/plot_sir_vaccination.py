"""
# SIR with optimal vaccination

A health authority vaccinates susceptible people at a bounded rate to minimise the burden of an epidemic plus the
cost of the vaccines. The view shows the optimal rate highest at the start, while most people are susceptible, and
tapering off as vaccination moves them to the recovered, so the infected fraction stays near 2% instead of peaking
near half of the population without vaccination.
"""

# %%
# The example builds `SIRVaccinationSystem` with the transmission rate 0.5, the recovery rate 0.1, and 1% of the
# population infected at the start, so the basic reproduction number is 5. Its tuned Pontryagin solver derives the
# costates and the vaccination rate `u = (lambda_S - lambda_R) S / b` symbolically. The default blueprint shows the
# three fractions and the vaccination rate in one time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from sklearn.base import clone

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import integral
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, OptimalControlSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Observable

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
    `StaticLaw(objective=integral(a I + b u^2 / 2), over=[s.get_value('population.u')])`, with `u` between 0 and 0.9.

    Run with an optimal control solver, vaccination is strongest early, while many are susceptible, and the epidemic
    peaks lower than without vaccination. With no weight `a` on the infections the optimal rate is 0, the epidemic
    without control. The system has the fractions `population.S`, `population.I`, and `population.R`, the vaccination
    rate `population.u`, and the observables `vaccinated` and `cost`, the running cost.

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
    """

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
        label = self._get_element_label()
        burden = Interaction(
            'burden',
            laws=lambda s: [
                StaticLaw(
                    objective=integral(
                        _get_cost(
                            SimpleNamespace(
                                population=s.get_value(label),
                                burden=SimpleNamespace(a=s.get_value('a'), b=s.get_value('b')),
                            ),
                        ),
                    ),
                    over=[s.get_value(f'{label}.u')],
                ),
            ],
            constants={'a': self.a, 'b': self.b},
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

    def _get_constants(self) -> dict[str, object]:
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
            'S': lambda s: -self._get_infection(s) - s.get_value('population.u') * s.get_value('population.S'),
            'I': lambda s: self._get_infection(s) - s.get_value('gamma') * s.get_value('population.I'),
            'R': lambda s: s.get_value('gamma') * s.get_value('population.I')
            + s.get_value('population.u') * s.get_value('population.S'),
        }

    @staticmethod
    def _get_infection(s: SimpleNamespace) -> Expression:
        """Return the new infections per unit time, `beta S I`."""
        return s.get_value('beta') * s.get_value('population.S') * s.get_value('population.I')


SYSTEM = 'sir_vaccination'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SIRVaccinationSystem().prepare().simulate(horizon=np.arange(151) * 0.2, observers=[observer])

# %%
# Vaccination flattens the epidemic
# ---------------------------------
# With no weight on the infections, `a = 0`, the optimal rate is 0 and the epidemic runs its course. With vaccination,
# the infected fraction should peak much lower, because vaccination removes susceptible people before the epidemic
# reaches them.

uncontrolled = SIRVaccinationSystem(a=0.0).prepare().simulate(horizon=np.arange(151) * 0.2)
fig, (infected, rate) = plt.subplots(1, 2, figsize=(10, 4))
infected.plot(uncontrolled.times, uncontrolled.get_values('population.I'), label='without vaccination')
infected.plot(trajectory.times, trajectory.get_values('population.I'), label='optimal vaccination')
infected.set_xlabel('time')
infected.set_ylabel('infected fraction I')
infected.set_title('The peak drops with vaccination')
infected.legend()
rate.plot(trajectory.times, trajectory.get_values('population.u'))
rate.set_xlabel('time')
rate.set_ylabel('vaccination rate u')
rate.set_title('Vaccinate early')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the optimal vaccination lowers the peak, and the observable
# `cost` records the running cost of the objective.

check_system(SIRVaccinationSystem())
controlled = SIRVaccinationSystem().prepare().simulate(horizon=np.arange(151) * 0.2)
free = SIRVaccinationSystem(a=0.0).prepare().simulate(horizon=np.arange(151) * 0.2)
assert np.all(free.get_values('population.u') == 0.0)
assert controlled.get_values('population.I').max() < 0.5 * free.get_values('population.I').max()
assert controlled.get_values('population.u')[0] > controlled.get_values('population.u')[-1]
solver = clone(SIRVaccinationSystem().prepare().solver_).set_params(method_params={'nodes': 51})
run = SIRVaccinationSystem(solver=solver).prepare().simulate(horizon=5.0)
assert np.all(run.get_values('cost') > 0)
