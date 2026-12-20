"""
# Insider sabotage

Employees wander through an office under the eyes of three supervisors. Stress and disgruntlement accumulate over
the days of the year, so the risk that an employee sabotages the organization creeps up for everyone, and a few
employees drift into a high-risk tail.
"""

# %%
# The example builds `InsiderSabotageSystem` with 130 employees and 3 supervisors on a 20 by 20 office and a yearly
# turnover of 15%, and runs for one year, one step per day. The default blueprint shows the employees colored by risk,
# from 0 (dark) to 5 (bright), with the supervisors.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.core.analysis import distribution
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

DAYS_PER_YEAR = 365


PREDISPOSED = 0.1


AFFECTS = (0.0, 0.5, 1.0)


AFFECT_SHARES = (0.1, 0.8, 0.1)


HIRE_RESETS = ('disgruntlement', 'stress', 'skill', 'days', 'mean_feeling', 'first', 'expectation')


class EmployeeView(AgentViewProtocol, Protocol):
    """View of an employee of the insider sabotage system.

    Its states are attributes.
    """

    predisposed: float
    disgruntlement: float
    stress: float
    skill: float
    risk: float
    days: float
    first: float
    mean_feeling: float
    expectation: float
    feeling: float


class EmployeeElement(Element):
    """Employee of the insider sabotage system, whose risk is the sum of five factors.

    The risk is `R = P + D + S + K + A`: the predisposition `P`, the disgruntlement `D` of predisposed employees whose
    daily feeling about the organization falls short of their expectation, the stress `S` raised by seeing a supervisor,
    the skill `K` that grows every day, and the fixed affect `A`, which the `RiskInteraction` holds. The expectation
    weighs the first, the mean, and the latest feeling. Every day an employee wanders to an adjacent cell and leaves
    with the daily probability of the yearly turnover, replaced by a new hire. In `InsiderSabotageSystem`, a movement, a
    map of every state, and a life cycle that renews the employees who leave run these steps in turn in the activation
    of every employee, and they hold the parameters of the feelings, the stress, the skill, and the turnover.

    Args:
        label:
            The label of the agent or group.

        predisposed:
            Whether the employee is predisposed to sabotage, 1, or not, 0.

        disgruntlement:
            The initial disgruntlement `D`.

        stress:
            The initial stress `S`.

        skill:
            The initial skill `K`.

        risk:
            The initial risk `R`.

        days:
            The number of days the employee has felt about the organization.

        first:
            The first feeling.

        mean_feeling:
            The mean feeling.

        expectation:
            The expected feeling.

        feeling:
            The latest feeling.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'risk', 'color_range': (0.0, 5.0)})

    def __init__(
        self,
        label: str,
        *,
        predisposed: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        disgruntlement: object = 0.0,
        stress: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        skill: object = 0.0,
        risk: object = 0.5,
        days: Annotated[object, NN] = 0.0,
        first: object = 0.0,
        mean_feeling: object = 0.0,
        expectation: object = 0.0,
        feeling: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.predisposed = predisposed
        self.disgruntlement = disgruntlement
        self.stress = stress
        self.skill = skill
        self.risk = risk
        self.days = days
        self.first = first
        self.mean_feeling = mean_feeling
        self.expectation = expectation
        self.feeling = feeling


class RiskInteraction(Interaction):
    """Risk of insider sabotage of every employee, the sum of its five factors.

    The risk is `R = P + D + S + K + A`, the predisposition, the disgruntlement, the stress, and the skill of the
    employee, and its affect `A`, which the risk holds for every employee. A new hire keeps the affect of the employee
    it replaces.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of employees.

        affect:
            The affect `A` of every employee.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        affect: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.affect = affect

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the risk of every employee as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._set_risk)]

    @staticmethod
    def _set_risk(agent: EmployeeView, system: SystemViewProtocol) -> None:
        """Set the risk of an employee to the sum of its factors."""
        factors = agent.predisposed + agent.disgruntlement + agent.stress + agent.skill
        agent.risk = float(factors + system.get_parameter('affect', agent))


class InsiderSabotageSystem(BaseSystem):
    """The insider sabotage system of employees whose risk of sabotage builds up.

    The risk builds up over the days of a year. The system has the groups `employees` and `supervisors`.

    Args:
        shape:
            The numbers of rows and columns of the torus.

        n_employees:
            The number of employees.

        n_supervisors:
            The number of supervisors.

        turnover:
            The yearly share of employees who leave.

        culture:
            The mean daily feeling about the organization.

        change:
            The variance of the daily feeling.

        primacy:
            The weight of the first feeling in the expectation.

        consistency:
            The weight of the mean feeling in the expectation.

        recency:
            The weight of the latest feeling in the expectation.

        affect_weight:
            The factor of the shortfall of a feeling in the disgruntlement.

        alpha_seen:
            The learning rate of stress when a supervisor is in sight.

        lambda_seen:
            The level stress approaches when a supervisor is in sight.

        alpha_unseen:
            The learning rate of stress otherwise.

        lambda_unseen:
            The level stress approaches otherwise.

        skill_growth:
            The mean daily growth of skill.

        skill_variance:
            The variance of the daily growth of skill.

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
        - Ardiles Cruz et al. 2019
        - Carmichael et al. 2019
    """

    _topics = ('organizations', 'agents', 'grid', 'insider threat')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        n_employees: int = 130,
        n_supervisors: int = 3,
        turnover: float = 0.15,
        culture: float = 0.8,
        change: float = 0.05,
        primacy: float = 1.0,
        consistency: float = 1.0,
        recency: float = 1.0,
        affect_weight: float = 1.0,
        alpha_seen: float = 0.5,
        lambda_seen: float = 1.0,
        alpha_unseen: float = 0.25,
        lambda_unseen: float = 0.0,
        skill_growth: float = 0.001,
        skill_variance: float = 0.0005,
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
        self.shape = shape
        self.n_employees = n_employees
        self.n_supervisors = n_supervisors
        self.turnover = turnover
        self.culture = culture
        self.change = change
        self.primacy = primacy
        self.consistency = consistency
        self.recency = recency
        self.affect_weight = affect_weight
        self.alpha_seen = alpha_seen
        self.lambda_seen = lambda_seen
        self.alpha_unseen = alpha_unseen
        self.lambda_unseen = lambda_unseen
        self.skill_growth = skill_growth
        self.skill_variance = skill_variance

    def _check(self) -> None:
        """Raise an error for a negative rate, weight, level, or variance.

        Raises:
            ValidationError:
                The turnover, the variance of the feeling, a weight of the expectation, a rate or a level of the
                stress, or the variance of the skill is negative, named in the message.
        """
        super()._check()
        rates = (
            ('turnover', self.turnover),
            ('change', self.change),
            ('primacy', self.primacy),
            ('consistency', self.consistency),
            ('recency', self.recency),
            ('alpha_seen', self.alpha_seen),
            ('lambda_seen', self.lambda_seen),
            ('alpha_unseen', self.alpha_unseen),
            ('lambda_unseen', self.lambda_unseen),
            ('skill_variance', self.skill_variance),
        )
        for name, value in rates:
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _feel(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the feeling of a predisposed employee about the organization today.

        It is drawn, or else the last one.
        """
        if not agent.predisposed:
            return float(agent.feeling)
        culture, change = system.get_parameter('culture'), system.get_parameter('change')
        return float(system.random_state.normal(culture, np.sqrt(change)))

    @staticmethod
    def _remember_first(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the first feeling of an employee.

        It is today's feeling on the first day of a predisposed employee.
        """
        return float(agent.feeling if agent.predisposed and agent.days == 0 else agent.first)

    @staticmethod
    def _get_disgruntlement(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the disgruntlement.

        It is the shortfall of today's feeling from the expectation of a predisposed one.
        """
        if not agent.predisposed or agent.days == 0:
            return float(agent.disgruntlement)
        return float((agent.expectation - agent.feeling) * system.get_parameter('affect_weight'))

    @staticmethod
    def _count_day(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return one day felt for a predisposed employee, and none otherwise."""
        return float(agent.predisposed)

    @staticmethod
    def _average(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the change of the mean feeling of a predisposed employee.

        The change is by today's feeling.
        """
        return float((agent.feeling - agent.mean_feeling) / agent.days) if agent.predisposed else 0.0

    @staticmethod
    def _expect(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the expectation of a predisposed employee.

        It weighs the first, the mean, and today's feeling.
        """
        if not agent.predisposed:
            return float(agent.expectation)
        primacy, consistency = system.get_parameter('primacy'), system.get_parameter('consistency')
        recency = system.get_parameter('recency')
        weights = primacy + consistency + recency
        weighted = primacy * agent.first + consistency * agent.mean_feeling + recency * agent.feeling
        return float(weighted / weights)

    @staticmethod
    def _get_stress(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the change of stress towards its level.

        The level is that in sight of a supervisor, an agent of another group, or out.
        """
        supervised = any(other.group != agent.group for other in [*agent.get_neighbors(), *agent.get_agents_here()])
        if supervised:
            return float(system.get_parameter('alpha_seen') * (system.get_parameter('lambda_seen') - agent.stress))
        return float(system.get_parameter('alpha_unseen') * (system.get_parameter('lambda_unseen') - agent.stress))

    @staticmethod
    def _get_skill_growth(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the growth of the skill of an employee in a day."""
        growth, variance = system.get_parameter('skill_growth'), system.get_parameter('skill_variance')
        return float(system.random_state.normal(growth, np.sqrt(variance)))

    @staticmethod
    def _hire(agent: EmployeeView | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return the values of a new hire who replaces a leaving employee.

        The new hire keeps its affect.
        """
        return {'predisposed': float(system.random_state.random() < PREDISPOSED), **dict.fromkeys(HIRE_RESETS, 0.0)}

    def _work(self, agent: EmployeeView, system: SystemViewProtocol) -> None:
        """Run the day of an employee.

        It sets, in order, its feeling, its first feeling, its disgruntlement, its days, its mean feeling, its
        expectation, its stress, and its skill.
        """
        agent.feeling = float(self._feel(agent, system))
        agent.first = float(self._remember_first(agent, system))
        agent.disgruntlement = float(self._get_disgruntlement(agent, system))
        agent.days = agent.days + float(self._count_day(agent, system))
        agent.mean_feeling = agent.mean_feeling + float(self._average(agent, system))
        agent.expectation = float(self._expect(agent, system))
        agent.stress = agent.stress + float(self._get_stress(agent, system))
        agent.skill = agent.skill + float(self._get_skill_growth(agent, system))

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        predisposed = (rng.random(self.n_employees) < PREDISPOSED).astype(float)
        affect = rng.choice(AFFECTS, self.n_employees, p=AFFECT_SHARES)
        employees = EmployeeElement(
            'employees',
            predisposed=predisposed,
            risk=predisposed + affect,
            n_members=self.n_employees,
        )
        supervisors = Element('supervisors', n_members=self.n_supervisors)
        wandering = MovementInteraction('wandering', target='supervisors', schedule='member')
        work = [
            MovementInteraction('working', target='employees', schedule='member'),
            Interaction(
                'workday',
                roles={'target': 'employees'},
                params={
                    'culture': self.culture,
                    'change': self.change,
                    'primacy': self.primacy,
                    'consistency': self.consistency,
                    'recency': self.recency,
                    'affect_weight': self.affect_weight,
                    'alpha_seen': self.alpha_seen,
                    'lambda_seen': self.lambda_seen,
                    'alpha_unseen': self.alpha_unseen,
                    'lambda_unseen': self.lambda_unseen,
                    'skill_growth': self.skill_growth,
                    'skill_variance': self.skill_variance,
                },
                laws=lambda s: [UpdateLaw(s.target, self._work)],
            ),
            BirthDeathInteraction(
                'turnover',
                target='employees',
                death=self.turnover / DAYS_PER_YEAR,
                renew=True,
                values=self._hire,
                schedule='member',
            ),
            RiskInteraction('risk', target='employees', affect=affect),
        ]
        return System(
            self.label,
            elements=[employees, supervisors],
            interactions=[wandering, *work],
            space=LatticeSpace(tuple(self.shape), boundary='periodic', metric='manhattan'),
        )


SYSTEM = 'insider_sabotage'

system = InsiderSabotageSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=365, observers=[observer])

# %%
# Risk builds up over the year
# ----------------------------
# The mean risk of the employees should rise steadily over the year, and the upper tail should rise faster than the
# mean, so the distribution of risk at the end of the year should be wider and shifted to the right of the first day.

risks = [np.asarray(trajectory.get_agents('employees', frame).values['risk']) for frame in range(len(trajectory.times))]
fig, (trend, spread) = plt.subplots(1, 2, figsize=(10, 4))
trend.plot(trajectory.times, [risk.mean() for risk in risks], label='mean')
trend.plot(trajectory.times, [np.percentile(risk, 90) for risk in risks], label='90th percentile')
trend.set_xlabel('day')
trend.set_ylabel('risk of sabotage')
trend.set_title('Risk creeps up over the year')
trend.legend()
for frame, label in [(0, 'first day'), (len(risks) - 1, 'last day')]:
    histogram = distribution(risks[frame], kind='histogram', kind_params={'bins': 20})
    edges, density = histogram.edges, histogram.density
    spread.stairs(density, edges, fill=True, alpha=0.5, label=label)
spread.set_xlabel('risk of sabotage')
spread.set_ylabel('probability density')
spread.set_title('The distribution widens and shifts')
spread.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, a higher turnover keeps the risk lower, and the risk holds
# the affect of every employee.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(InsiderSabotageSystem(random_state=0))

risks = [
    _values(_run(InsiderSabotageSystem(turnover=turnover, random_state=0), 365), 'employees', 'risk').mean()
    for turnover in (0.1, 3.0)
]
assert risks[1] < risks[0]

composite = InsiderSabotageSystem(n_employees=8, random_state=0).prepare().system_
assert np.shape(composite.get_params()['risk__affect']) == (8,)
calm = _values(
    composite.set_params(risk__affect=np.zeros(8), random_state=0).prepare().simulate(horizon=1),
    'employees',
    'risk',
)
upset = _values(
    composite.set_params(risk__affect=np.ones(8), random_state=0).prepare().simulate(horizon=1),
    'employees',
    'risk',
)
np.testing.assert_allclose(upset - calm, 1.0)
