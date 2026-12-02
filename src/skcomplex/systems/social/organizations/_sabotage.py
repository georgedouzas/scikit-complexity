"""Insider threat systems: the risk that employees sabotage their organization."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ...general.agents import BirthDeathInteraction, MovementInteraction

DAYS_PER_YEAR = 365
PREDISPOSED = 0.1
AFFECTS = (0.0, 0.5, 1.0)
AFFECT_SHARES = (0.1, 0.8, 0.1)
HIRE_RESETS = ('disgruntlement', 'stress', 'skill', 'days', 'mean_feeling', 'first', 'expectation')


class EmployeeView(AgentViewProtocol, Protocol):
    """View of an employee of the insider sabotage system.

    Its states and parameters are attributes.
    """

    predisposed: float
    disgruntlement: float
    stress: float
    skill: float
    affect: float
    risk: float
    days: float
    first: float
    mean_feeling: float
    expectation: float
    feeling: float
    turnover: float
    culture: float
    change: float
    primacy: float
    consistency: float
    recency: float
    affect_weight: float
    alpha_seen: float
    lambda_seen: float
    alpha_unseen: float
    lambda_unseen: float
    skill_growth: float
    skill_variance: float


class EmployeeElement(Element):
    """Employee of the insider sabotage system, whose risk is the sum of five factors.

    The risk is `R = P + D + S + K + A`: the predisposition `P`, the disgruntlement `D` of predisposed employees whose
    daily feeling about the organization falls short of their expectation, the stress `S` raised by seeing a supervisor,
    the skill `K` that grows every day, and the fixed affect `A`. The expectation weighs the first, the mean, and the
    latest feeling. Every day an employee wanders to an adjacent cell and leaves with probability `turnover / 365`,
    replaced by a new hire. In `InsiderSabotageSystem`, a movement, a map of every state, and a life cycle that renews
    the employees who leave run these steps in turn in the activation of every employee.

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

        affect:
            The affect `A`.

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

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.organizations import EmployeeElement
        >>> group = EmployeeElement('employees', affect=0.5, n_members=10)
        >>> group.label, group.n_members
        ('employees', 10)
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
        affect: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        risk: object = 0.5,
        days: Annotated[object, NN] = 0.0,
        first: object = 0.0,
        mean_feeling: object = 0.0,
        expectation: object = 0.0,
        feeling: object = 0.0,
        turnover: Annotated[object, RealSet.closed_open(0, oo)] = 0.15,
        culture: object = 0.8,
        change: Annotated[object, RealSet.closed_open(0, oo)] = 0.05,
        primacy: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        consistency: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        recency: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        affect_weight: object = 1.0,
        alpha_seen: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        lambda_seen: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        alpha_unseen: Annotated[object, RealSet.closed_open(0, oo)] = 0.25,
        lambda_unseen: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        skill_growth: object = 0.001,
        skill_variance: Annotated[object, RealSet.closed_open(0, oo)] = 0.0005,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.predisposed = predisposed
        self.disgruntlement = disgruntlement
        self.stress = stress
        self.skill = skill
        self.affect = affect
        self.risk = risk
        self.days = days
        self.first = first
        self.mean_feeling = mean_feeling
        self.expectation = expectation
        self.feeling = feeling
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

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Ardiles Cruz et al. 2019
        - Carmichael et al. 2019

    Examples:
        >>> from skcomplex.systems.social.organizations import InsiderSabotageSystem
        >>> system = InsiderSabotageSystem(n_employees=20, n_supervisors=2, random_state=0).prepare().system_
        >>> [group.n_members for group in system.elements]
        [20, 2]
    """

    _topics = ('organizations', 'agents', 'grid', 'insider threat')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        n_employees: int = 130,
        n_supervisors: int = 3,
        turnover: float = 0.15,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 365,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.shape = shape
        self.n_employees = n_employees
        self.n_supervisors = n_supervisors
        self.turnover = turnover

    @staticmethod
    def _feel(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the feeling of a predisposed employee about the organization today.

        It is drawn, or else the last one.
        """
        if not agent.predisposed:
            return float(agent.feeling)
        return float(system.random_state.normal(agent.culture, np.sqrt(agent.change)))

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
        return float((agent.expectation - agent.feeling) * agent.affect_weight)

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
        weights = agent.primacy + agent.consistency + agent.recency
        weighted = agent.primacy * agent.first + agent.consistency * agent.mean_feeling + agent.recency * agent.feeling
        return float(weighted / weights)

    @staticmethod
    def _get_stress(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the change of stress towards its level.

        The level is that in sight of a supervisor, an agent of another group, or out.
        """
        supervised = any(other.group != agent.group for other in [*agent.get_neighbors(), *agent.get_agents_here()])
        if supervised:
            return float(agent.alpha_seen * (agent.lambda_seen - agent.stress))
        return float(agent.alpha_unseen * (agent.lambda_unseen - agent.stress))

    @staticmethod
    def _learn(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the growth of the skill of an employee in a day."""
        return float(system.random_state.normal(agent.skill_growth, np.sqrt(agent.skill_variance)))

    @staticmethod
    def _leave(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the daily probability that an employee leaves."""
        return float(agent.turnover / DAYS_PER_YEAR)

    @staticmethod
    def _hire(agent: EmployeeView | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return the values of a new hire who replaces a leaving employee.

        The new hire keeps its affect.
        """
        return {'predisposed': float(system.random_state.random() < PREDISPOSED), **dict.fromkeys(HIRE_RESETS, 0.0)}

    @staticmethod
    def _sum_risk(agent: EmployeeView, system: SystemViewProtocol) -> float:
        """Return the risk.

        It is the sum of the predisposition, the disgruntlement, the stress, the skill, and the affect.
        """
        return float(agent.predisposed + agent.disgruntlement + agent.stress + agent.skill + agent.affect)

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
        agent.skill = agent.skill + float(self._learn(agent, system))

    def _set_risk(self, agent: EmployeeView, system: SystemViewProtocol) -> None:
        """Set the risk of an employee to the sum of its factors."""
        agent.risk = float(self._sum_risk(agent, system))

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components built from the model parameters."""
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        predisposed = (rng.random(self.n_employees) < PREDISPOSED).astype(float)
        affect = rng.choice(AFFECTS, self.n_employees, p=AFFECT_SHARES)
        employees = EmployeeElement(
            'employees',
            predisposed=predisposed,
            affect=affect,
            risk=predisposed + affect,
            turnover=self.turnover,
            n_members=self.n_employees,
        )
        supervisors = Element('supervisors', n_members=self.n_supervisors)
        wandering = MovementInteraction('wandering', target='supervisors', schedule='member')
        work = [
            MovementInteraction('working', target='employees', schedule='member'),
            Interaction('workday', roles={'target': 'employees'}, laws=lambda s: [UpdateLaw(s.target, self._work)]),
            BirthDeathInteraction(
                'turnover',
                target='employees',
                death=self._leave,
                renew=True,
                values=self._hire,
                schedule='member',
            ),
            Interaction('risk', roles={'target': 'employees'}, laws=lambda s: [UpdateLaw(s.target, self._set_risk)]),
        ]
        self.system_ = System(
            self.label,
            elements=[employees, supervisors],
            interactions=[wandering, *work],
            space=LatticeSpace(tuple(self.shape), boundary='periodic', metric='manhattan'),
        )
