"""
# Car-dealer inventory with delays

Meadows' car dealership keeps ten days of sales on its lot. When customer demand rises by 10%, the dealer sees the new
sales only after a perception delay, closes the gap to the new desired inventory over a response delay, and receives
the cars after a delivery delay. The delays make the inventory fall, overshoot, and oscillate before it settles.
"""

# %%
# The lot starts with 200 cars and a demand of 20 cars a day, which steps to 22 on day 25. The run lasts 100 days. The
# blueprint shows the cars on the lot.

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import distributed_delay, maximum, minimum, step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


class CarDealershipElement(Element):
    """Car dealership whose inventory deliveries fill and sales drain.

    Its orders close the gap to a desired coverage. Sales are the demand, stepping up at `step_time`, limited by the
    inventory. The dealer perceives sales through a first-order smoothing, desires `coverage` days of perceived sales,
    and orders the perceived sales plus the gap to the desired inventory over the response delay, never negative. Orders
    arrive through a third-order delay. The dealership holds the inventory, and the flows of deliveries and sales of the
    system move the cars and hold the constants of the dealer, which the observables read.

    Args:
        label:
            The label of the dealership.

        inventory:
            The initial number of cars on the lot.
    """

    def __init__(
        self,
        label: str,
        *,
        inventory: Annotated[float, RealSet.closed_open(0, oo), Quantity('cars')] = 200.0,
    ) -> None:
        super().__init__(label)
        self.inventory = inventory


FLOW_CONSTANTS = ('demand', 'demand_step', 'step_time', 'coverage', 'perception_delay', 'response_delay')


def _get_perceived(s: SimpleNamespace) -> Expression:
    """Return the perceived sales of the car dealership.

    They are its sales smoothed over the perception delay.
    """
    return distributed_delay(_get_sales(s), conserved=False, time=s.perception_delay)


def _get_desired_inventory(s: SimpleNamespace) -> Expression:
    """Return the inventory the car dealership desires.

    It is a coverage of its perceived sales.
    """
    return s.coverage * _get_perceived(s)


def _get_orders(s: SimpleNamespace) -> Expression:
    """Return the orders of the car dealership.

    They are its perceived sales and the gap to its desired inventory.
    """
    gap_orders = _get_perceived(s) + (_get_desired_inventory(s) - s.inventory) / s.response_delay
    return maximum(gap_orders, 0)


def _observe(function: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> Expression:
    """Return a function of the inventory of the dealer and of the constants of the flows of its cars."""
    return function(SimpleNamespace(**vars(s.cars), **vars(s.dealer), t=s.t))


OBSERVABLES = (
    Observable('dealer.perceived', partial(_observe, _get_perceived)),
    Observable('dealer.desired_inventory', partial(_observe, _get_desired_inventory)),
    Observable('dealer.orders', partial(_observe, _get_orders)),
)


def _get_sales(s: SimpleNamespace) -> Expression:
    """Return the sales of the car dealership, the demand up to the inventory."""
    demand = s.demand + step(s.t, s.step_time, s.demand_step)
    return minimum(demand, s.inventory)


class CarDealerSystem(BaseSystem):
    """Meadows' car dealership.

    Its inventory oscillates after a step in demand because of its delays. The inventory is a stock of cars that
    deliveries from the factory fill and sales to customers drain. Sales are the customer demand, limited by the cars on
    the lot. The dealer smooths sales over the perception delay, wants an inventory of `coverage` days of perceived
    sales, and orders the perceived sales plus the gap to that inventory divided by the response delay. Orders arrive
    through a third-order material delay, a continuous stand-in for Meadows' fixed delivery delay. Lengthening the
    response delay damps the oscillation, while shortening the perception delay makes the dealer react faster to the new
    demand and slightly enlarges it.

    The system has the cars on the lot `dealer.inventory`, and the flows `dealer.deliveries` and `dealer.sales`. The
    observables of the system are `dealer.perceived` for the perceived sales, `dealer.desired_inventory`, and
    `dealer.orders`.

    Args:
        inventory:
            The initial number of cars on the lot.

        demand:
            The customer demand in cars per day.

        demand_step:
            The permanent change of the demand.

        step_time:
            The day of the change of the demand.

        coverage:
            The days of perceived sales the dealer wants on the lot.

        perception_delay:
            The time over which the dealer averages sales.

        response_delay:
            The time over which the dealer closes the inventory gap.

        delivery_delay:
            The average time between an order and its delivery.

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
        - Meadows 2008
    """

    _topics = ('inventory', 'delay', 'oscillations', 'stocks and flows', 'system dynamics', 'ode')

    @staticmethod
    def _get_dealer(s: SimpleNamespace) -> SimpleNamespace:
        """Return the inventory of the dealership the flows move cars of, with the constants of the flows."""
        constants = {name: s.get_value(name) for name in FLOW_CONSTANTS}
        return SimpleNamespace(**constants, inventory=s.get_value('dealer.inventory'), t=s.get_value('time'))

    def __init__(
        self,
        *,
        inventory: float = 200.0,
        demand: float = 20.0,
        demand_step: float = 2.0,
        step_time: float = 25.0,
        coverage: float = 10.0,
        perception_delay: float = 5.0,
        response_delay: float = 3.0,
        delivery_delay: float = 5.0,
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
        self.inventory = inventory
        self.demand = demand
        self.demand_step = demand_step
        self.step_time = step_time
        self.coverage = coverage
        self.perception_delay = perception_delay
        self.response_delay = response_delay
        self.delivery_delay = delivery_delay

    def _check(self) -> None:
        """Raise an error for a negative demand or step time, or a coverage or delay that is not positive.

        Raises:
            ValidationError:
                The demand or the step time is negative, or the coverage, the perception delay, or the response delay
                is not positive, named in the message.
        """
        super()._check()
        for name, value in (('demand', self.demand), ('step_time', self.step_time)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)
        positive = (
            ('coverage', self.coverage),
            ('perception_delay', self.perception_delay),
            ('response_delay', self.response_delay),
        )
        for name, value in positive:
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_flows(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the deliveries into the lot, the orders through a third-order delay, and the sales out of it."""
        dealer = CarDealerSystem._get_dealer(s)
        deliveries = distributed_delay(_get_orders(dealer), order=3, time=s.get_value('delivery_delay'))
        inventory = s.get_value('dealer.inventory')
        return [
            DynamicLaw(target={inventory: +1}, rate=deliveries, label='deliveries'),
            DynamicLaw(target={inventory: -1}, rate=_get_sales(dealer), label='sales'),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        dealer = CarDealershipElement('dealer', inventory=self.inventory)
        cars = Interaction(
            'cars',
            constants={
                'demand': self.demand,
                'demand_step': self.demand_step,
                'step_time': self.step_time,
                'coverage': self.coverage,
                'perception_delay': self.perception_delay,
                'response_delay': self.response_delay,
                'delivery_delay': self.delivery_delay,
            },
            laws=self._get_flows,
        )
        return System(self.label, components=[dealer, cars])


SYSTEM = 'car_dealer'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/dealer/inventory', name='cars on the lot', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CarDealerSystem().prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# The flows and the delays
# ------------------------
# Sales drain the lot and deliveries fill it. Deliveries lag the orders by the delivery delay and overshoot the new
# sales, so the inventory oscillates. A longer response delay damps the oscillation, while a shorter perception delay
# hardly changes it, the lesson of Meadows' experiments.

times = np.asarray(trajectory.times)
fig, (flows, delays) = plt.subplots(1, 2, figsize=(10, 4))
flows.plot(times, trajectory.get_values('dealer.sales'), label='sales')
flows.plot(times, trajectory.get_values('dealer.orders'), ':', label='orders')
flows.plot(times, trajectory.get_values('dealer.deliveries'), '--', label='deliveries')
flows.set_xlabel('days')
flows.set_ylabel('cars per day')
flows.set_title('The flows of the lot')
flows.legend()
for label, settings in {
    'perception 5, response 3': {},
    'perception 2, response 3': {'perception_delay': 2.0},
    'perception 5, response 6': {'response_delay': 6.0},
}.items():
    scenario = CarDealerSystem(**settings).prepare().simulate(horizon=np.arange(101))
    delays.plot(times, scenario.get_values('dealer.inventory'), label=label)
delays.set_xlabel('days')
delays.set_ylabel('cars')
delays.set_title('The inventory under other delays')
delays.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the inventory oscillates after the demand step and settles at its new level,
# the delays shape the oscillation, and the delivery delay and coverage are constants of the flows of cars.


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


def _run_seeded(system, until, dt, observed=None):
    """Return the run of a system with a fixed seed, recording the observables of the system `observed` if given."""
    observables = [] if observed is None else list(observed.observables)
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


def _run(system, until, dt=None, observables=()):
    """Return the run of a system with a fixed seed and the observables given."""
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


check_system(CarDealerSystem())

fast = _run(CarDealerSystem(), 100.0, dt=1.0).get_values('dealer.inventory')
slow = _run(CarDealerSystem(response_delay=6.0), 100.0, dt=1.0).get_values('dealer.inventory')
assert np.allclose(fast[:26], 200.0)
assert fast[25:].min() < 195.0
assert np.ptp(slow[60:]) < np.ptp(fast[60:]) / 5

seeded = _run_seeded(CarDealerSystem().prepare().system_, 150.0, 1.0)
inventory, sales = seeded.get_values('dealer.inventory'), seeded.get_values('dealer.sales')
assert np.allclose(inventory[:26], 200.0)
assert math.isclose(sales[30], 22.0, rel_tol=1e-6)
settled = 10.0 * 22.0
signs = np.sign(inventory[26:] - settled)
assert np.count_nonzero(np.diff(signs[signs != 0])) >= 3
assert abs(inventory[-1] - settled) <= 1.0

amplitudes = {}
for name, settings in {'base': {}, 'slow': {'response_delay': 6.0}, 'alert': {'perception_delay': 2.0}}.items():
    inventory = _run_seeded(CarDealerSystem(**settings).prepare().system_, 100.0, 1.0).get_values('dealer.inventory')
    amplitudes[name] = np.ptp(inventory[25:])
assert amplitudes['slow'] < amplitudes['base']
assert math.isclose(amplitudes['alert'], amplitudes['base'], rel_tol=0.15)

built = CarDealerSystem(delivery_delay=4.0).prepare().system_
params = built.get_params()
assert params['cars__delivery_delay'] == 4.0
assert 'dealer__delivery_delay' not in params
slower = built.set_params(cars__delivery_delay=10.0).prepare().simulate(horizon=np.arange(101.0))
faster = CarDealerSystem(delivery_delay=4.0).prepare().simulate(horizon=np.arange(101.0))
assert np.ptp(slower.get_values('dealer.inventory')) > np.ptp(faster.get_values('dealer.inventory'))

built = CarDealerSystem().prepare().system_
assert built.get_params()['cars__coverage'] == 10.0
desired = _run_seeded(built.set_params(cars__coverage=20.0), 1.0, 1.0, CarDealerSystem())
assert math.isclose(desired.get_values('dealer.desired_inventory')[0], 20.0 * 20.0, rel_tol=1e-6)
