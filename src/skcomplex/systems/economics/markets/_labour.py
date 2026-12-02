"""Markets systems: a labour market of firms and unemployed workers.

Firms post wage offers and unemployed workers accept the best one.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Member, Observable, Role, check_random_state
from ...general.matching import MatchingInteraction


@runtime_checkable
class EmployerView(AgentViewProtocol, Protocol):
    """Employer as the rules see it.

    It holds its offer `bid`, vacancy `demand`, step `posted`, and its wage parameters. The parameters are the
    `vacancy_rate` and the range `low_wage` to `high_wage` of the wage offers.
    """

    bid: float
    demand: float
    posted: float
    vacancy_rate: float
    low_wage: float
    high_wage: float


class EmployerElement(Element):
    """Firm that posts a vacancy with a random wage offer in some steps.

    At most one worker fills the vacancy.

    Args:
        label:
            The label of the agent or group.

        bid:
            The wage offered for the vacancy.

        demand:
            The number of open vacancies, one or zero.

        posted:
            The step in which the vacancy was posted.

        vacancy_rate:
            The probability of posting a vacancy in a step.

        low_wage:
            The lowest wage offer.

        high_wage:
            The highest wage offer.

        n_members:
            The number of firms, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import EmployerElement
        >>> EmployerElement('firms', n_members=5).n_members
        5
    """

    def __init__(
        self,
        label: str,
        *,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        demand: Annotated[object, NN] = 0.0,
        posted: object = -1.0,
        vacancy_rate: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        low_wage: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        high_wage: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.bid = bid
        self.demand = demand
        self.posted = posted
        self.vacancy_rate = vacancy_rate
        self.low_wage = low_wage
        self.high_wage = high_wage


@runtime_checkable
class JobseekerView(AgentViewProtocol, Protocol):
    """Worker as the rules see it.

    The states are the reservation wage `ask`, the search flag `supply`, the `employer`, the `wage`, the `duration` of
    search, and the steps `hired` and `offer` of the last hire. The parameters are the `separation` rate, the initial
    `reservation` wage, and its `decline` per step of search.
    """

    ask: float
    supply: float
    employer: float
    wage: float
    duration: float
    hired: float
    offer: float
    separation: float
    reservation: float
    decline: float


class JobseekerElement(Element):
    """Worker who loses its job at the separation rate.

    While unemployed, it lowers its reservation wage. A worker who loses its job searches from the next step. An
    unemployed worker asks the reservation wage `w_0 (1 - decline)^d`, where `d` is the number of steps of search, and
    is hired by the matching market.

    Args:
        label:
            The label of the agent or group.

        ask:
            The reservation wage.

        supply:
            One while the worker searches in the current step, zero otherwise.

        employer:
            The index of the employer among the firms, or -1 for an unemployed worker.

        wage:
            The wage of the current job.

        duration:
            The number of steps of the current spell of search.

        hired:
            The step of the last hire.

        offer:
            The step in which the offer of the last hire was posted.

        separation:
            The probability that a job is destroyed in a step.

        reservation:
            The reservation wage at the start of a search.

        decline:
            The relative fall of the reservation wage per step of search.

        n_members:
            The number of workers, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import JobseekerElement
        >>> JobseekerElement('workers', n_members=5).n_members
        5
    """

    def __init__(
        self,
        label: str,
        *,
        ask: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        supply: Annotated[object, NN] = 1.0,
        employer: Annotated[object, Member('firms')] = -1,
        wage: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        duration: Annotated[object, NN] = 0.0,
        hired: object = -1.0,
        offer: object = -1.0,
        separation: Annotated[object, RealSet.closed_open(0, oo)] = 0.05,
        reservation: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        decline: Annotated[object, RealSet.closed_open(0, oo)] = 0.1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.ask = ask
        self.supply = supply
        self.employer = employer
        self.wage = wage
        self.duration = duration
        self.hired = hired
        self.offer = offer
        self.separation = separation
        self.reservation = reservation
        self.decline = decline


class JobOffersInteraction(Interaction):
    """Phase of offers of the labour market, before the firms meet the workers.

    Every firm withdraws its last vacancy and posts a new one at the vacancy rate, with a wage offer drawn uniformly
    from `low_wage` to `high_wage` and the step of posting. Every worker unemployed at the start of the step searches,
    with a reservation wage `reservation (1 - decline)^d` that falls with the duration `d` of its search. Every employed
    worker then loses its job at the separation rate, a worker without a job earns no wage, and the duration of a
    search grows while the worker searches.

    Args:
        label:
            The label of the interaction.

        firms:
            The path of the group of firms.

        workers:
            The path of the group of workers.

        phase:
            The phase the offers run in.

    Examples:
        >>> from skcomplex.systems.economics.markets import JobOffersInteraction
        >>> JobOffersInteraction('offers', firms='firms', workers='workers').phase
        'offers'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, firms: Role, workers: Role, phase: str | None = 'offers') -> None:
        super().__init__(label)
        self.firms = firms
        self.workers = workers
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the offers of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._offer, phase=self.phase)]

    def _offer(self, system: SystemView) -> None:
        """Post the vacancies of the firms, then set the search, the separations, and the spells of the workers.

        Every step of the phase runs for every firm or worker before the next one.

        Args:
            system:
                The system view of the offers.
        """
        firms = cast(list[EmployerView], system.get_agents('firms'))
        for firm in firms:
            firm.demand = float(system.random_state.random() < firm.vacancy_rate)
        for firm in firms:
            firm.bid = float(system.random_state.uniform(firm.low_wage, firm.high_wage)) if firm.demand else firm.bid
        for firm in firms:
            firm.posted = float(system.time if firm.demand else firm.posted)
        workers = cast(list[JobseekerView], system.get_agents('workers'))
        for worker in workers:
            worker.supply = float(worker.employer < 0)
        for worker in workers:
            worker.ask = worker.reservation * (1 - worker.decline) ** worker.duration if worker.supply else worker.ask
        for worker in workers:
            if worker.employer >= 0 and system.random_state.random() < worker.separation:
                worker.employer = -1.0
        for worker in workers:
            worker.wage = 0.0 if worker.employer < 0 else worker.wage
        for worker in workers:
            searching = worker.duration + 1 if worker.supply else 0.0 if worker.employer < 0 else worker.duration
            worker.duration = float(searching)


def hire(requester: object, provider: object, quantity: float, value: float, system: SystemView) -> None:
    """Record the employer, the wage, and the steps of the hire on the hired worker.

    The steps are those of the hire and of its offer. The hired worker keeps its search flag `supply` until the next
    step, which the market lowered when it cleared, so the observable `searching` counts every worker who searched in
    the step.

    Args:
        requester:
            The firm, the requester of labour.

        provider:
            The hired worker, the provider of labour.

        quantity:
            The matched quantity of labour.

        value:
            The wage of the hire.

        system:
            The system view of the market.
    """
    worker, firm = provider, requester
    if not isinstance(worker, JobseekerView) or not isinstance(firm, EmployerView):
        return
    worker.employer, worker.wage, worker.duration = float(firm.id), value, 0.0
    worker.supply += quantity
    worker.hired, worker.offer = system.time, firm.posted


def _get_unemployment(employers: object) -> float:
    """Return the share of unemployed workers, whose employer is negative."""
    return float(np.mean(np.asarray(employers, dtype=float) < 0))


OBSERVABLES = (
    Observable('unemployment', group='workers', variable='employer', kind=_get_unemployment),
    Observable('searching', group='workers', variable='supply', kind='sum'),
)


class LabourMarketSystem(BaseSystem):
    """Hamill and Gilbert's labour market.

    Firms post wage offers and unemployed workers search. In the phase of offers, jobs are destroyed at the separation
    rate `s`, every firm posts a vacancy with a uniform wage offer at the vacancy rate, and unemployed workers set
    reservation wages that fall with the duration of their search. In the phase of matching, a deferred-acceptance
    market pairs vacancies with workers whose reservation wage they cover, every worker getting the best offer of a
    stable matching. The unemployment rate settles at the flow-balance value `s / (s + f)`, with `f` the share of
    searching workers hired in a step.

    The system has the groups `firms` and `workers`, the market `labour` with the reporters `labour.value` (the mean
    wage of the hires) and `labour.volume` (the hires), and the catalog observables of the unemployment rate
    `unemployment` and of the searching workers `searching`.

    Args:
        n_workers:
            The number of workers.

        n_firms:
            The number of firms, each with at most one vacancy per step.

        separation:
            The probability `s` that a job is destroyed in a step.

        vacancy_rate:
            The probability that a firm posts a vacancy in a step.

        reservation:
            The reservation wage at the start of a search.

        decline:
            The relative fall of the reservation wage per step of search.

        low_wage:
            The lowest wage offer.

        high_wage:
            The highest wage offer.

        unemployment:
            The initial share of unemployed workers.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Hamill and Gilbert 2016 ch. 7

    Examples:
        >>> from skcomplex.systems.economics.markets import LabourMarketSystem
        >>> [group.n_members for group in LabourMarketSystem(n_workers=20, n_firms=5).prepare().system_.elements]
        [5, 20]
    """

    _topics = ('labour', 'market', 'matching', 'agents')

    def __init__(
        self,
        *,
        n_workers: int = 200,
        n_firms: int = 40,
        separation: float = 0.05,
        vacancy_rate: float = 0.3,
        reservation: float = 1.0,
        decline: float = 0.1,
        low_wage: float = 0.5,
        high_wage: float = 1.0,
        unemployment: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 200.0,
        dt: float | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_workers = n_workers
        self.n_firms = n_firms
        self.separation = separation
        self.vacancy_rate = vacancy_rate
        self.reservation = reservation
        self.decline = decline
        self.low_wage = low_wage
        self.high_wage = high_wage
        self.unemployment = unemployment

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        employed = rng.random(self.n_workers) >= self.unemployment
        employers = np.where(employed, rng.integers(self.n_firms, size=self.n_workers), -1)
        firms = EmployerElement(
            'firms',
            vacancy_rate=self.vacancy_rate,
            low_wage=self.low_wage,
            high_wage=self.high_wage,
            bid=self.low_wage,
            n_members=self.n_firms,
        )
        workers = JobseekerElement(
            'workers',
            employer=employers,
            wage=np.where(employed, (self.low_wage + self.high_wage) / 2, 0.0),
            supply=0.0,
            ask=self.reservation,
            separation=self.separation,
            reservation=self.reservation,
            decline=self.decline,
            n_members=self.n_workers,
        )
        market = MatchingInteraction[SystemView](
            'labour',
            requesters='firms',
            providers='workers',
            rule='stable',
            rule_params={'value': 'requester'},
            reserve=('bid', 'ask'),
            quantity=('demand', 'supply'),
            phase='matching',
            on_match=hire,
        )
        self.system_ = System(
            self.label,
            elements=[firms, workers],
            interactions=[
                JobOffersInteraction('offers', firms='firms', workers='workers'),
                market,
            ],
            solver=MesaSolver(phases={'offers': {}, 'matching': {}}),
        )
