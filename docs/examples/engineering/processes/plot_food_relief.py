"""
# Food relief system

A disaster leaves 100000 people in need of food. Relief food is shipped to a warehouse through a pipeline with a
two-week third-order delay, so almost nothing reaches the people at first, and the warehouse stock overshoots its
target before the distribution settles at the need.
"""

# %%
# The disaster strikes on day 10, each person needs half a kilogram a day, and the agency targets a warehouse cover of
# seven days of need. The run lasts 120 days. The blueprint shows the food in transit and in the warehouse.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.processes import observe
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, distributed_delay, minimum, step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role

STOCKS = frozenset({'in_transit', 'warehouse'})


class ReliefPipelineElement(Element):
    """Relief supply line that ships food to a warehouse and distributes it.

    The food is shipped through a delayed pipeline.
    """

    def __init__(
        self,
        label: str,
        *,
        in_transit: Annotated[object, RealSet.closed_open(0, oo), Quantity('food')] = 0.0,
        warehouse: Annotated[object, RealSet.closed_open(0, oo), Quantity('food')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.in_transit = in_transit
        self.warehouse = warehouse


class ReliefPipelineInteraction(Interaction):
    """Shipments, arrivals, and distribution of the food of a relief supply line.

    The flows read the stocks of the element the role `target` binds and the constants of the interaction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the stocks.

        affected:
            The number of people in need after the disaster.

        ration:
            The daily ration in tonnes per person.

        onset:
            The day of the disaster.

        shipping_delay:
            The average time from shipping to arrival, in days.

        cover:
            The desired warehouse stock in days of need.

        stock_time:
            The time to correct the warehouse stock, in days.

        pipeline_time:
            The time to correct the food in transit, in days.

        distribution_time:
            The time to distribute the food of the warehouse, in days.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        affected: Annotated[object, RealSet.closed_open(0, oo)] = 100000.0,
        ration: Annotated[object, RealSet.closed_open(0, oo)] = 0.0005,
        onset: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        shipping_delay: Annotated[object, RealSet.open(0, oo)] = 14.0,
        cover: Annotated[object, RealSet.closed_open(0, oo)] = 7.0,
        stock_time: Annotated[object, RealSet.open(0, oo)] = 7.0,
        pipeline_time: Annotated[object, RealSet.open(0, oo)] = 14.0,
        distribution_time: Annotated[object, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.affected = affected
        self.ration = ration
        self.onset = onset
        self.shipping_delay = shipping_delay
        self.cover = cover
        self.stock_time = stock_time
        self.pipeline_time = pipeline_time
        self.distribution_time = distribution_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows of the stocks of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)

        def get_value(name: str) -> Expression:
            return context.get_value(f'{self.target}.{name}' if name in STOCKS else name)

        self.laws_: list[DynamicLaw] = ReliefPipelineInteraction._get_relief_laws(SimpleNamespace(get_value=get_value))

    @staticmethod
    def _need(s: SimpleNamespace) -> Expression:
        """Return the need of relief food.

        It starts at the onset of the disaster.
        """
        return s.get_value('ration') * s.get_value('affected') * step(s.get_value('time'), s.get_value('onset'))

    @staticmethod
    def _get_shipments(s: SimpleNamespace) -> Expression:
        """Return the shipments that meet the need and close the gaps.

        The gaps are those of the stock and of the pipeline.
        """
        need = ReliefPipelineInteraction._need(s)
        stock_gap = (s.get_value('cover') * need - s.get_value('warehouse')) / s.get_value('stock_time')
        pipeline_gap = (s.get_value('shipping_delay') * need - s.get_value('in_transit')) / s.get_value('pipeline_time')
        return clip(need + stock_gap + pipeline_gap, 0)

    @staticmethod
    def _get_relief_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the shipments, arrivals, and distribution of relief food.

        They follow a disaster.
        """
        shipments = ReliefPipelineInteraction._get_shipments(s)
        in_transit, warehouse = s.get_value('in_transit'), s.get_value('warehouse')
        return [
            DynamicLaw(target={in_transit: +1}, rate=shipments, label='shipping'),
            DynamicLaw(
                target={in_transit: -1, warehouse: +1},
                rate=distributed_delay(shipments, s.get_value('shipping_delay'), 3),
                label='arrivals',
            ),
            DynamicLaw(
                target={warehouse: -1},
                rate=minimum(ReliefPipelineInteraction._need(s), warehouse / s.get_value('distribution_time')),
                label='distribution',
            ),
        ]


class FoodReliefSystem(BaseSystem):
    """A food relief system.

    A pipeline ships food to a warehouse and distributes it to people in need. A disaster at `onset` leaves `affected`
    people who need a daily ration. The relief agency ships food at the need plus corrections that close the gaps
    between the warehouse stock and its desired cover of the need, and between the food in transit and the need over the
    shipping delay. Shipped food enters the pipeline and arrives at the warehouse through a third-order material delay.
    The warehouse distributes the need while its stock lasts. Food is conserved, so almost nothing reaches the people in
    the first days after the disaster, and the gap closes as the pipeline fills. The structure follows the relief food
    example of Bala, Arshad and Noh (2017, Section 4.11), with illustrative constants in tonnes and days.

    The system has the food stocks `relief.in_transit` and `relief.warehouse` in tonnes, and the flows
    `relief.shipping`, `relief.arrivals`, and `relief.distribution` in tonnes per day, over days. The observables of the
    system are `relief.need` and `relief.shipments`.

    Args:
        affected:
            The number of people in need after the disaster.

        ration:
            The daily ration in tonnes per person.

        onset:
            The day of the disaster.

        shipping_delay:
            The average time from shipping to arrival, in days.

        cover:
            The desired warehouse stock in days of need.

        stock_time:
            The time to correct the warehouse stock, in days.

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
        - Bala et al. 2017
    """

    _topics = ('humanitarian logistics', 'supply chain', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        affected: float = 1e5,
        ration: float = 5e-4,
        onset: float = 10.0,
        shipping_delay: float = 14.0,
        cover: float = 7.0,
        stock_time: float = 7.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('relief.need', partial(observe, ReliefPipelineInteraction._need, 'relief')),
            Observable('relief.shipments', partial(observe, ReliefPipelineInteraction._get_shipments, 'relief')),
        ),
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
        self.affected = affected
        self.ration = ration
        self.onset = onset
        self.shipping_delay = shipping_delay
        self.cover = cover
        self.stock_time = stock_time

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        flows = ReliefPipelineInteraction(
            'flows',
            target='relief',
            affected=self.affected,
            ration=self.ration,
            onset=self.onset,
            shipping_delay=self.shipping_delay,
            cover=self.cover,
            stock_time=self.stock_time,
        )
        return System(self.label, components=[ReliefPipelineElement('relief'), flows])


SYSTEM = 'food_relief'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/relief/in_transit', name='food in transit', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/relief/warehouse', name='warehouse', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = FoodReliefSystem().prepare().simulate(horizon=np.arange(241) * 0.5, observers=[observer])

# %%
# The gap during the shipping delay
# ---------------------------------
# The shipments jump at the onset to fill the pipeline and the warehouse, but the arrivals follow the Erlang response
# of the third-order delay. The distribution meets the need only once enough food has arrived, and the unmet need in
# between is the cost of the delay.

times = np.asarray(trajectory.times)
need, distribution = trajectory.get_values('relief.need'), trajectory.get_values('relief.distribution')
fig, (flows, gap) = plt.subplots(1, 2, figsize=(10, 4))
flows.plot(times, trajectory.get_values('relief.shipping'), label='shipping')
flows.plot(times, trajectory.get_values('relief.arrivals'), label='arrivals')
flows.plot(times, distribution, label='distribution')
flows.set_xlabel('days')
flows.set_ylabel('tonnes per day')
flows.set_title('Relief flows')
flows.legend()
gap.fill_between(times, distribution, need, color='tab:red', alpha=0.3, label='unmet need')
gap.plot(times, need, color='black', label='need')
gap.set_xlabel('days')
gap.set_ylabel('tonnes per day')
gap.set_title('Need and distribution')
gap.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the relief reaches the people only after the shipping
# delay and then meets the need.

check_system(FoodReliefSystem())

run = (
    FoodReliefSystem(onset=10.0, shipping_delay=14.0)
    .prepare()
    .simulate(np.arange(241) * 0.5, observers=[ConservationObserver()])
)
times = np.asarray(run.times)
need = 1e5 * 5e-4
assert run.get_values('relief.distribution')[times <= 13].max() < 0.1 * need
assert np.isclose(run.get_values('relief.distribution')[-1], need, rtol=1e-2)
assert run.get_values('relief.warehouse').max() > 7 * need
