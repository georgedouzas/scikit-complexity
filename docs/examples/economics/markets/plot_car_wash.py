"""
# Car wash

Chesney's hand car wash: passing cars turn in at random, queue for a wash, and some stay for a valet, while the
workers serve the front car of each area. The till keeps a shadow account of the revenue the workers' labour earns.
Demand, not labour, sets the revenue, so extra workers only shorten the queue.
"""

# %%
# Every step is one second, and the wash is open for an eight-hour day with four workers. A car passes every three
# seconds on average and one in two hundred turns in, a wash takes 525 person-seconds and a valet 1750. The blueprint
# shows the number of cars on the forecourt, sampled every 100 seconds.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

WASH = 0
VALET = 1
CREW_SIZE = 2
PARAMETERS = ('p_pass', 'p_enter', 'p_valet', 'wash_work', 'valet_work', 'wash_price', 'valet_price', 'balk')


class CarView(AgentViewProtocol, Protocol):
    """Car as the rules see it.

    It holds its `stage`, the `work` left on it, and the size of its `crew`.
    """

    stage: float
    work: float
    crew: float


class CarElement(Element):
    """Car at the wash, waiting for or receiving a wash or a valet.

    Args:
        label:
            The label of the agent or group.

        stage:
            0 for the wash and 1 for the valet.

        work:
            The person-seconds of work left at the current stage.

        crew:
            The number of workers on the car in the current second.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        stage: Annotated[object, NN] = WASH,
        work: object = 525.0,
        crew: Annotated[object, NN] = 0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.stage = stage
        self.work = work
        self.crew = crew


class WasherElement(Element):
    """Worker of the car wash, whose work `WashingInteraction` sets.

    Args:
        label:
            The label of the agent or group.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(self, label: str, *, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)


class WashingInteraction(Interaction):
    """Work of the workers of the car wash on the front car of the wash or of the valet.

    A worker joins the front car while it has fewer than two workers. A worker who finds both areas staffed helps at a
    random one of them. One second of work removes one person-second from the car.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of workers.

        cars:
            The path of the group of cars.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role, cars: Role) -> None:
        super().__init__(label)
        self.target = target
        self.cars = cars

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the work of every worker as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._work)]

    def _work(self, agent: AgentViewProtocol, system: SystemView) -> None:
        """Work one second on the front car of an area.

        Args:
            agent:
                The worker.

            system:
                The system.
        """
        cars = cast(list[CarView], system.get_agents('cars'))
        fronts = [
            car
            for car in (WashingInteraction._get_front(cars, WASH), WashingInteraction._get_front(cars, VALET))
            if car is not None
        ]
        if not fronts:
            return
        short = [car for car in fronts if car.crew < CREW_SIZE]
        car = short[0] if short else fronts[int(system.random_state.integers(len(fronts)))]
        car.crew += 1
        car.work -= 1.0

    @staticmethod
    def _get_front(cars: list[CarView], stage: int) -> CarView | None:
        """Return the car that came first among the cars at a stage.

        It is `None` if there is none.
        """
        waiting = [car for car in cars if car.stage == stage]
        return min(waiting, key=lambda car: car.id) if waiting else None


class TillView(AgentViewProtocol, Protocol):
    """Till as the operation sees it.

    It holds its `revenue` and its counts of `washes`, `valets`, and cars `turned_away`.
    """

    revenue: float
    washes: float
    valets: float
    turned_away: float


class TillElement(Element):
    """Till of the car wash.

    It counts the revenue and the cars served and turned away.

    Args:
        label:
            The label of the agent or group.

        revenue:
            The money taken.

        washes:
            The number of cars that left after a wash only.

        valets:
            The number of cars that left after a valet.

        turned_away:
            The number of drivers who did not turn in because of the queue.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        revenue: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        washes: Annotated[object, NN] = 0,
        valets: Annotated[object, NN] = 0,
        turned_away: Annotated[object, NN] = 0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.revenue = revenue
        self.washes = washes
        self.valets = valets
        self.turned_away = turned_away


class CarWashOperationInteraction(Interaction):
    """Arrival of passing cars, completion of washes and valets, and payment.

    They happen once every second. A passing car turns in with a probability, unless the wash queue holds `balk` cars or
    more. A washed car stays for a valet with a probability, and pays the wash price or the valet price when it leaves.

    Args:
        label:
            The label of the interaction.

        cars:
            The path of the group of cars.

        till:
            The path of the group that holds the till.

        p_pass:
            The probability that a car passes in a second.

        p_enter:
            The probability that a passing car turns in.

        p_valet:
            The probability that a washed car stays for a valet.

        wash_work:
            The person-seconds of a wash.

        valet_work:
            The person-seconds of a valet.

        wash_price:
            The price of a wash.

        valet_price:
            The price of a wash with a valet.

        balk:
            The length of the wash queue at which drivers no longer turn in.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        cars: Role,
        till: Role,
        p_pass: Annotated[float, RealSet.closed_open(0, oo)] = 0.33,
        p_enter: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        p_valet: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        wash_work: Annotated[float, RealSet.open(0, oo)] = 525.0,
        valet_work: Annotated[float, RealSet.open(0, oo)] = 1750.0,
        wash_price: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        valet_price: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        balk: Annotated[float, RealSet.open(0, oo)] = 3.0,
    ) -> None:
        super().__init__(label)
        self.cars = cars
        self.till = till
        self.p_pass = p_pass
        self.p_enter = p_enter
        self.p_valet = p_valet
        self.wash_work = wash_work
        self.valet_work = valet_work
        self.wash_price = wash_price
        self.valet_price = valet_price
        self.balk = balk

    def _finish(self, car: CarView, till: TillView, system: SystemView, values: dict[str, float]) -> None:
        """Move a car whose work is done to the valet.

        Otherwise, take its payment and let it leave.
        """
        if car.stage == WASH and system.random_state.random() < values['p_valet']:
            car.stage, car.work = VALET, values['valet_work']
            return
        if car.stage == WASH:
            till.revenue += values['wash_price']
            till.washes += 1
        else:
            till.revenue += values['valet_price']
            till.valets += 1
        car.remove()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of one second as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._operate)]

    def _operate(self, system: SystemView) -> None:
        """Finish the cars whose work is done and reset the crews.

        Then a passing car turns in or drives on.

        Args:
            system:
                The system.
        """
        values = {name: float(system.get_parameter(name)) for name in PARAMETERS}
        till = cast(list[TillView], system.get_agents('till'))[0]
        for car in cast(list[CarView], system.get_agents('cars')):
            car.crew = 0
            if car.work <= 0:
                self._finish(car, till, system, values)
        if system.random_state.random() >= values['p_pass'] * values['p_enter']:
            return
        if sum(car.stage == WASH for car in cast(list[CarView], system.get_agents('cars'))) >= values['balk']:
            till.turned_away += 1
            return
        system.create('cars', stage=WASH, work=values['wash_work'])


class CarWashSystem(BaseSystem):
    """Chesney's Clean and Wax hand car wash.

    It is a shadow account of the revenue of its workers' labour. Every step is one second. Passing cars turn in with a
    probability and queue for the wash, washed cars may queue for a valet, and the workers serve the front car of each
    area, two at a time if they can. The wash opens with cars already queuing. The system has the groups `workers`,
    `cars`, and `till`.

    Args:
        n_workers:
            The number of workers.

        n_cars:
            The number of cars queuing for the wash at the start, at least one.

        p_pass:
            The probability that a car passes in a second.

        p_enter:
            The probability that a passing car turns in.

        p_valet:
            The probability that a washed car stays for a valet.

        wash_work:
            The person-seconds of a wash.

        valet_work:
            The person-seconds of a valet.

        wash_price:
            The price of a wash.

        valet_price:
            The price of a wash with a valet.

        balk:
            The length of the wash queue at which drivers no longer turn in.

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
        - Chesney 2021
    """

    _topics = ('queue', 'agents', 'labour')

    def __init__(
        self,
        *,
        n_workers: int = 4,
        n_cars: int = 1,
        p_pass: float = 0.33,
        p_enter: float = 0.005,
        p_valet: float = 0.5,
        wash_work: float = 525.0,
        valet_work: float = 1750.0,
        wash_price: float = 4.0,
        valet_price: float = 10.0,
        balk: int = 3,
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
        self.n_workers = n_workers
        self.n_cars = n_cars
        self.p_pass = p_pass
        self.p_enter = p_enter
        self.p_valet = p_valet
        self.wash_work = wash_work
        self.valet_work = valet_work
        self.wash_price = wash_price
        self.valet_price = valet_price
        self.balk = balk

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        operation = CarWashOperationInteraction(
            'wash',
            cars='cars',
            till='till',
            p_pass=self.p_pass,
            p_enter=self.p_enter,
            p_valet=self.p_valet,
            wash_work=self.wash_work,
            valet_work=self.valet_work,
            wash_price=self.wash_price,
            valet_price=self.valet_price,
            balk=float(self.balk),
        )
        return System(
            self.label,
            elements=[
                WasherElement('workers', n_members=self.n_workers),
                CarElement('cars', work=self.wash_work, n_members=self.n_cars),
                TillElement('till', n_members=1),
            ],
            interactions=[WashingInteraction('washing', target='workers', cars='cars'), operation],
        )


SYSTEM = 'car_wash'
DAY, P_PASS, P_ENTER, P_VALET, WASH, VALET = 8 * 3600, 0.33, 0.005, 0.5, 4.0, 10.0

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters',
        contents=['/reporters/cars.count'],
        name='cars on the forecourt',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=100)
trajectory = CarWashSystem(n_workers=4, random_state=0).prepare().simulate(observers=[observer], horizon=DAY)

# %%
# Revenue against demand
# ----------------------
# Cars turn in at the rate `p_pass p_enter`, about six an hour, and each brings `(1 - p_valet) 4 + p_valet 10 = 7`
# on average, so the till should grow along the line of 41.6 an hour. One or two workers cannot keep up, the queue
# grows and drivers drive past, but from three workers on the daily revenue should saturate at the demand, while the
# forecourt keeps emptying and the revenue per worker keeps falling.

frames = np.arange(0, len(trajectory.times), 100)
revenue = [trajectory.get_agents('till', frame).values['revenue'][0] for frame in frames]
expected = P_PASS * P_ENTER * ((1 - P_VALET) * WASH + P_VALET * VALET)
workers = np.array([1, 2, 3, 4, 6])
days = [CarWashSystem(n_workers=n, random_state=0).prepare().simulate(horizon=DAY) for n in workers]
earned = np.array([day.get_agents('till', len(day.times) - 1).values['revenue'][0] for day in days])
fig, (till, labour) = plt.subplots(1, 2, figsize=(10, 4))
till.plot(trajectory.times[frames] / 3600, revenue, label='till')
till.plot(trajectory.times[frames] / 3600, expected * trajectory.times[frames], 'k--', lw=0.8, label='expected')
till.set_xlabel('hour')
till.set_ylabel('cumulative revenue')
till.set_title('Revenue follows the arrivals')
till.legend()
labour.plot(workers, earned / workers, 'o-', label='revenue per worker')
labour.axhline(expected * DAY, color='grey', linestyle=':', label='expected daily revenue')
labour.plot(workers, earned, 's-', label='daily revenue')
cars = labour.twinx()
cars.plot(workers, [day.get_values('cars.count').mean() for day in days], '^--', color='C3')
cars.set_ylabel('mean cars on the forecourt', color='C3')
labour.set_xlabel('number of workers')
labour.set_ylabel('revenue')
labour.set_title('Revenue saturates at the demand')
labour.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the till prices every wash and valet, the queue never passes the balking
# length, and two seeded runs take the same revenue.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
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


def _run(system, until, dt=None, observables=()):
    """Return the run of a system with a fixed seed and the observables given."""
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values


check_system(CarWashSystem(n_workers=4, random_state=0))

busy = _run(CarWashSystem(p_enter=0.05), 3600)
till = _agents(busy, 'till', 3600)
assert till['revenue'][0] == 4.0 * till['washes'][0] + 10.0 * till['valets'][0]
assert till['washes'][0] + till['valets'][0] > 0
assert till['turned_away'][0] > 0
for frame in range(0, 3601, 100):
    assert np.sum(_agents(busy, 'cars', frame)['stage'] == 0) <= 3

first = _agents(_run(CarWashSystem(p_enter=0.05), 600), 'till', 600)['revenue']
second = _agents(_run(CarWashSystem(p_enter=0.05), 600), 'till', 600)['revenue']
assert np.array_equal(first, second)
