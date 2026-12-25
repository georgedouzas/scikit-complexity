"""
# Labour market

Firms post vacancies with wage offers, and unemployed workers, whose reservation wages fall the longer they search,
take the best offer they accept. Jobs are destroyed at a fixed rate, and unemployment falls from half the workforce to
the level where the flows into and out of unemployment balance.
"""

# %%
# Two hundred workers and forty firms trade in two phases per step. In the phase of offers each job is destroyed with
# probability `s = 0.05`, every firm posts a vacancy with probability 0.3 at a wage drawn between 0.5 and 1, and the
# reservation wage of a searching worker falls by 10 percent per step of search from 1. In the phase of matching a
# deferred-acceptance market pairs vacancies and workers. The blueprint shows the unemployment rate and the hires.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.matching import MatchingInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Member, Observable, Role, check_random_state


@runtime_checkable
class EmployerView(AgentViewProtocol, Protocol):
    """Employer as the rules see it.

    It holds its offer `bid`, vacancy `demand`, and step `posted`.
    """

    bid: float
    demand: float
    posted: float


class EmployerElement(Element):
    """Firm that posts a vacancy with a random wage offer in some steps.

    At most one worker fills the vacancy. The offers hold the vacancy rate and the range of the wage offers.

    Args:
        label:
            The label of the agent or group.

        bid:
            The wage offered for the vacancy.

        demand:
            The number of open vacancies, one or zero.

        posted:
            The step in which the vacancy was posted.

        n_members:
            The number of firms, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        demand: Annotated[object, NN] = 0.0,
        posted: object = -1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.bid = bid
        self.demand = demand
        self.posted = posted


@runtime_checkable
class JobseekerView(AgentViewProtocol, Protocol):
    """Worker as the rules see it.

    The states are the reservation wage `ask`, the search flag `supply`, the `employer`, the `wage`, the `duration` of
    search, and the steps `hired` and `offer` of the last hire.
    """

    ask: float
    supply: float
    employer: float
    wage: float
    duration: float
    hired: float
    offer: float


class JobseekerElement(Element):
    """Worker who loses its job at the separation rate.

    While unemployed, it lowers its reservation wage. A worker who loses its job searches from the next step. An
    unemployed worker asks the reservation wage `w_0 (1 - decline)^d`, where `d` is the number of steps of search, and
    is hired by the matching market. The offers hold the separation rate, the reservation wage `w_0`, and its decline.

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

        n_members:
            The number of workers, or `None` for one.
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

        vacancy_rate:
            The probability that a firm posts a vacancy in a step.

        low_wage:
            The lowest wage offer.

        high_wage:
            The highest wage offer.

        separation:
            The probability that a job is destroyed in a step.

        reservation:
            The reservation wage at the start of a search.

        decline:
            The relative fall of the reservation wage per step of search.

        phase:
            The phase the offers run in.

    Raises:
        ValidationError:
            The lowest wage offer exceeds the highest.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        firms: Role,
        workers: Role,
        vacancy_rate: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        low_wage: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        high_wage: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        separation: Annotated[float, RealSet.closed(0, 1)] = 0.05,
        reservation: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        decline: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        phase: str = 'offers',
    ) -> None:
        super().__init__(label)
        self.firms = firms
        self.workers = workers
        self.vacancy_rate = vacancy_rate
        self.low_wage = low_wage
        self.high_wage = high_wage
        self.separation = separation
        self.reservation = reservation
        self.decline = decline
        self.phase = phase

    def _check(self) -> None:
        """Raise an error for a lowest wage offer above the highest.

        Raises:
            ValidationError:
                The lowest wage offer exceeds the highest.
        """
        super()._check()
        if self.low_wage > self.high_wage:
            error_msg = (
                f'The wage offers of {self.label!r} run from {self.low_wage!r} to {self.high_wage!r}. '
                'Give low_wage <= high_wage.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the offers of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._offer, label=self.phase)]

    def _offer(self, system: SystemView) -> None:
        """Post the vacancies of the firms, then set the search, the separations, and the spells of the workers.

        Every step of the phase runs for every firm or worker before the next one.

        Args:
            system:
                The system view of the offers.
        """
        firms = cast(list[EmployerView], system.get_agents('firms'))
        vacancy_rate = system.get_parameter('vacancy_rate')
        low_wage, high_wage = system.get_parameter('low_wage'), system.get_parameter('high_wage')
        for firm in firms:
            firm.demand = float(system.random_state.random() < vacancy_rate)
        for firm in firms:
            firm.bid = float(system.random_state.uniform(low_wage, high_wage)) if firm.demand else firm.bid
        for firm in firms:
            firm.posted = float(system.time if firm.demand else firm.posted)
        workers = cast(list[JobseekerView], system.get_agents('workers'))
        for worker in workers:
            worker.supply = float(worker.employer < 0)
        reservation, decline = system.get_parameter('reservation'), system.get_parameter('decline')
        separation = system.get_parameter('separation')
        for worker in workers:
            worker.ask = reservation * (1 - decline) ** worker.duration if worker.supply else worker.ask
        for worker in workers:
            if worker.employer >= 0 and system.random_state.random() < separation:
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
        - Hamill and Gilbert 2016 ch. 7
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
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_workers = n_workers
        self.n_firms = n_firms
        self.separation = separation
        self.vacancy_rate = vacancy_rate
        self.reservation = reservation
        self.decline = decline
        self.low_wage = low_wage
        self.high_wage = high_wage
        self.unemployment = unemployment

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        employed = rng.random(self.n_workers) >= self.unemployment
        employers = np.where(employed, rng.integers(self.n_firms, size=self.n_workers), -1)
        firms = EmployerElement('firms', bid=self.low_wage, n_members=self.n_firms)
        workers = JobseekerElement(
            'workers',
            employer=employers,
            wage=np.where(employed, (self.low_wage + self.high_wage) / 2, 0.0),
            supply=0.0,
            ask=self.reservation,
            n_members=self.n_workers,
        )
        offers = JobOffersInteraction(
            'offers',
            firms='firms',
            workers='workers',
            vacancy_rate=self.vacancy_rate,
            low_wage=self.low_wage,
            high_wage=self.high_wage,
            separation=self.separation,
            reservation=self.reservation,
            decline=self.decline,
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
        return System(
            self.label,
            elements=[firms, workers],
            interactions=[offers, market],
            solver=MesaSolver(phases={'offers': {'laws': ['offers']}, 'matching': {'laws': ['matching']}}),
        )


SYSTEM = 'labour_market'
SEPARATION = 0.05

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/unemployment', name='unemployment rate', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(
            origin='/reporters',
            contents=['/reporters/labour.volume'],
            name='hires',
            axis_x=rrb.TimeAxis(view_range=whole_run),
        ),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = LabourMarketSystem(n_workers=200, n_firms=40, separation=SEPARATION, random_state=0)
trajectory = system.prepare().simulate(horizon=200, observers=[observer])

# %%
# Transfer balance
# ------------
# In a steady state the jobs destroyed, `s (1 - u)` per worker, equal the hires, `f u`, where `f` is the share of
# searching workers hired in a step. So the unemployment rate should settle at `s / (s + f)`. The job-finding rate is
# measured from the hires and the searching workers after the transient, and the wages accepted fall below the
# initial reservation wage of 1 as long searches wear it down.

times, unemployment = trajectory.times, trajectory.get_values('unemployment')
hires, searching = trajectory.get_values('labour.volume'), trajectory.get_values('searching')
window = slice(50, None)
finding = np.nansum(hires[window]) / np.nansum(searching[window])
balance = SEPARATION / (SEPARATION + finding)
workers = trajectory.get_agents('workers', len(times) - 1)
wages = workers.values['wage'][workers.values['employer'] >= 0]
fig, (series, histogram) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(times, unemployment, label='simulation')
series.axhline(balance, color='black', linestyle='--', label=f's / (s + f) = {balance:.3f}')
series.set_xlabel('step')
series.set_ylabel('unemployment rate')
series.set_title(f'Unemployment settles at the flow balance (f = {finding:.2f})')
series.legend()
histogram.hist(wages, bins=20)
histogram.set_xlabel('wage')
histogram.set_ylabel('employed workers')
histogram.set_title('Wages of the employed at the end')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, unemployment settles at `s / (s + f)` with every hire taking an offer of
# its step, the offers hold the wages and the separation rate, and a reversed wage range is rejected.

check_system(LabourMarketSystem(n_workers=200, n_firms=40, separation=SEPARATION, random_state=0))

separation = 0.05
balanced = (
    LabourMarketSystem(n_workers=150, n_firms=30, separation=separation, random_state=0)
    .prepare()
    .simulate(
        horizon=150,
    )
)
window = slice(50, None)
finding = np.nansum(balanced.get_values('labour.volume')[window]) / np.nansum(
    balanced.get_values('searching')[window],
)
unemployment = balanced.get_values('unemployment')[window].mean()
assert 0.05 < finding < 0.95
assert abs(unemployment - separation / (separation + finding)) < 0.03
workers = balanced.get_agents('workers', 150)
hired = workers.values['hired'] >= 0
assert hired.sum() > 50
np.testing.assert_array_equal(workers.values['hired'][hired], workers.values['offer'][hired])

built = LabourMarketSystem(n_workers=40, n_firms=10, random_state=0).prepare().system_
params = built.get_params()
assert (params['offers__low_wage'], params['offers__separation']) == (0.5, 0.05)
kept = built.set_params(offers__separation=0.0).prepare().simulate(horizon=20)
assert (np.diff(kept.get_values('unemployment')) <= 1e-12).all()

with expect_error(ValidationError, 'low_wage <= high_wage'):
    LabourMarketSystem(low_wage=2.0, high_wage=1.0).prepare()
