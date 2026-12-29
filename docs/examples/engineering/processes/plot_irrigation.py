"""
# Irrigation system

A reservoir fed by a seasonal river irrigates a crop through leaky canals, and an aquifer below backs it up. In the
dry season the reservoir runs low, the farmers pump groundwater, and the aquifer is drawn down from year to year.
"""

# %%
# The river brings 0.5 million cubic metres a day on average, with a yearly cycle of relative amplitude 0.9, and the
# crops need 0.4 a day. The run lasts two years. The blueprint shows the reservoir, the root zone, and the aquifer.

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
from shared.engineering.processes import RiceMillInteraction, observe
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, minimum, series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role

STOCKS = frozenset({'reservoir', 'soil', 'groundwater'})

DAYS_PER_YEAR = 365.0


WATER_STRESS = ((0.0, 0.3, 0.6, 1.0), (0.0, 0.5, 1.0, 1.0))


class IrrigationSchemeElement(Element):
    """Irrigation scheme that moves water between its reservoirs.

    The water moves between a reservoir, the root zone of crops, and an aquifer.
    """

    def __init__(
        self,
        label: str,
        *,
        reservoir: Annotated[object, RealSet.closed_open(0, oo), Quantity('water')] = 50.0,
        soil: Annotated[object, RealSet.closed_open(0, oo), Quantity('water')] = 12.0,
        groundwater: Annotated[object, RealSet.closed_open(0, oo), Quantity('water')] = 100.0,
    ) -> None:
        super().__init__(label)
        self.reservoir = reservoir
        self.soil = soil
        self.groundwater = groundwater


class IrrigationSchemeInteraction(Interaction):
    """Flows of water between the reservoir, the soil, and the groundwater of an irrigation scheme.

    The flows read the stocks of the element the role `target` binds and the constants of the interaction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the stocks.

        river_inflow:
            The mean river inflow to the reservoir, per day.

        seasonality:
            The relative amplitude of the yearly inflow cycle.

        reservoir_capacity:
            The capacity of the reservoir, above which it spills.

        evaporation:
            The fraction of the reservoir that evaporates per day.

        spill_time:
            The time over which the water above the capacity spills, in days.

        release_time:
            The time over which the reservoir can be emptied, which limits the release, in days.

        canal_loss:
            The fraction of the release lost from the canals to the aquifer.

        potential_et:
            The crop water requirement, the potential evapotranspiration of the irrigated area per day.

        field_capacity:
            The water the root zone holds at field capacity.

        moisture_target:
            The share of the field capacity the irrigation aims to keep in the root zone.

        refill_time:
            The time over which the irrigation refills the root zone to its target, in days.

        percolation:
            The fraction of the soil water that percolates to the aquifer per day.

        pump_capacity:
            The largest groundwater pumping per day.

        pump_time:
            The time over which the pumps can empty the aquifer, which limits the pumping, in days.

        baseflow_time:
            The average time the groundwater takes to leave the aquifer as baseflow, in days.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        river_inflow: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        seasonality: Annotated[object, RealSet.closed_open(0, oo)] = 0.9,
        reservoir_capacity: Annotated[object, RealSet.open(0, oo)] = 80.0,
        evaporation: Annotated[object, RealSet.closed_open(0, oo)] = 0.001,
        spill_time: Annotated[object, RealSet.open(0, oo)] = 1.0,
        release_time: Annotated[object, RealSet.open(0, oo)] = 10.0,
        canal_loss: Annotated[object, RealSet.closed_open(0, oo)] = 0.2,
        potential_et: Annotated[object, RealSet.closed_open(0, oo)] = 0.4,
        field_capacity: Annotated[object, RealSet.open(0, oo)] = 20.0,
        moisture_target: Annotated[object, RealSet.closed_open(0, oo)] = 0.7,
        refill_time: Annotated[object, RealSet.open(0, oo)] = 5.0,
        percolation: Annotated[object, RealSet.closed_open(0, oo)] = 0.005,
        pump_capacity: Annotated[object, RealSet.closed_open(0, oo)] = 0.2,
        pump_time: Annotated[object, RealSet.open(0, oo)] = 10.0,
        baseflow_time: Annotated[object, RealSet.open(0, oo)] = 500.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.river_inflow = river_inflow
        self.seasonality = seasonality
        self.reservoir_capacity = reservoir_capacity
        self.evaporation = evaporation
        self.spill_time = spill_time
        self.release_time = release_time
        self.canal_loss = canal_loss
        self.potential_et = potential_et
        self.field_capacity = field_capacity
        self.moisture_target = moisture_target
        self.refill_time = refill_time
        self.percolation = percolation
        self.pump_capacity = pump_capacity
        self.pump_time = pump_time
        self.baseflow_time = baseflow_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows of the stocks of the target.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)

        def get_value(name: str) -> Expression:
            return context.get_value(f'{self.target}.{name}' if name in STOCKS else name)

        self.laws_: list[DynamicLaw] = IrrigationSchemeInteraction._get_irrigation_laws(
            SimpleNamespace(get_value=get_value),
        )

    @staticmethod
    def _get_demand(s: SimpleNamespace) -> Expression:
        """Return the water demand of the crops.

        It is their evapotranspiration and the refill of the root zone.
        """
        return clip(
            s.get_value('potential_et')
            + (s.get_value('moisture_target') * s.get_value('field_capacity') - s.get_value('soil'))
            / s.get_value('refill_time'),
            0,
        )

    @staticmethod
    def _get_reservoir_release(s: SimpleNamespace) -> Expression:
        """Return the release of the reservoir.

        It is the demand before the canal losses, limited by the reservoir.
        """
        return minimum(
            IrrigationSchemeInteraction._get_demand(s) / (1 - s.get_value('canal_loss')),
            s.get_value('reservoir') / s.get_value('release_time'),
        )

    @staticmethod
    def _get_pumping(s: SimpleNamespace) -> Expression:
        """Return the pumping of groundwater.

        It is the demand the release leaves, limited by the pumps and the aquifer.
        """
        unmet = IrrigationSchemeInteraction._get_demand(s) - (
            1 - s.get_value('canal_loss')
        ) * IrrigationSchemeInteraction._get_reservoir_release(s)
        return minimum(
            clip(unmet, 0),
            minimum(s.get_value('pump_capacity'), s.get_value('groundwater') / s.get_value('pump_time')),
        )

    @staticmethod
    def _get_irrigation_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the water balance of a reservoir, the root zone, and the aquifer.

        The root zone is that of the irrigated crops, and the aquifer is below them.
        """
        reservoir, soil, groundwater, canal_loss = (
            s.get_value(name) for name in ('reservoir', 'soil', 'groundwater', 'canal_loss')
        )
        release = IrrigationSchemeInteraction._get_reservoir_release(s)
        crop_water = s.get_value('potential_et') * series(
            soil / s.get_value('field_capacity'),
            *WATER_STRESS,
        )
        spill = clip(reservoir - s.get_value('reservoir_capacity'), 0) / s.get_value('spill_time')
        return [
            DynamicLaw(
                target={reservoir: +1},
                rate=RiceMillInteraction._get_season(
                    s.get_value('river_inflow'),
                    s.get_value('seasonality'),
                    s.get_value('time'),
                    DAYS_PER_YEAR,
                ),
                label='inflow',
            ),
            DynamicLaw(
                target={reservoir: -1},
                rate=s.get_value('evaporation') * reservoir,
                label='reservoir_evaporation',
            ),
            DynamicLaw(target={reservoir: -1}, rate=spill, label='spill'),
            DynamicLaw(
                target={reservoir: -1, soil: +1},
                rate=(1 - canal_loss) * release,
                label='irrigation',
            ),
            DynamicLaw(
                target={reservoir: -1, groundwater: +1},
                rate=canal_loss * release,
                label='seepage',
            ),
            DynamicLaw(
                target={groundwater: -1, soil: +1},
                rate=IrrigationSchemeInteraction._get_pumping(s),
                label='groundwater_pumping',
            ),
            DynamicLaw(target={soil: -1}, rate=crop_water, label='crop_water'),
            DynamicLaw(
                target={soil: -1, groundwater: +1},
                rate=s.get_value('percolation') * soil,
                label='deep_percolation',
            ),
            DynamicLaw(
                target={groundwater: -1},
                rate=groundwater / s.get_value('baseflow_time'),
                label='baseflow',
            ),
        ]


class IrrigationSystem(BaseSystem):
    """An irrigation system.

    A reservoir and an aquifer keep the root zone of the crops supplied. A river fills the reservoir with a yearly
    cycle, and the reservoir loses water to evaporation and spills above its capacity. The irrigation demand is the
    potential crop evapotranspiration plus the refill of the root zone towards a target fraction of its field capacity.
    The reservoir releases the demand grossed up for the canal losses, as far as its stock allows, and the losses seep
    into the aquifer. When the release falls short, the farmers pump the unmet demand from the aquifer up to the pump
    capacity. The crops draw water from the root zone at the potential rate scaled by a water-stress table, and the root
    zone percolates to the aquifer, which drains as baseflow. Water is conserved, so in the dry season the reservoir
    falls, the pumping rises, and the aquifer is drawn down. The structure follows the irrigation example of Bala,
    Arshad and Noh (2017, Section 4.11), with illustrative constants in millions of cubic metres and days.

    The system has the water stocks `scheme.reservoir`, `scheme.soil`, and `scheme.groundwater`, and the flows
    `scheme.inflow`, `scheme.reservoir_evaporation`, `scheme.spill`, `scheme.irrigation`, `scheme.seepage`,
    `scheme.groundwater_pumping`, `scheme.crop_water`, `scheme.deep_percolation`, and `scheme.baseflow` per day,
    over days. The observables of the system are `scheme.demand`, `scheme.release`, and `scheme.pumping`.

    Args:
        river_inflow:
            The mean river inflow to the reservoir, per day.

        seasonality:
            The relative amplitude of the yearly inflow cycle.

        reservoir_capacity:
            The capacity of the reservoir.

        potential_et:
            The crop water requirement, the potential evapotranspiration of the irrigated area per day.

        canal_loss:
            The fraction of the release lost from the canals to the aquifer.

        pump_capacity:
            The largest groundwater pumping per day.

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

    _topics = ('water resources', 'agriculture', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        river_inflow: float = 0.5,
        seasonality: float = 0.9,
        reservoir_capacity: float = 80.0,
        potential_et: float = 0.4,
        canal_loss: float = 0.2,
        pump_capacity: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('scheme.demand', partial(observe, IrrigationSchemeInteraction._get_demand, 'scheme')),
            Observable(
                'scheme.release',
                partial(observe, IrrigationSchemeInteraction._get_reservoir_release, 'scheme'),
            ),
            Observable('scheme.pumping', partial(observe, IrrigationSchemeInteraction._get_pumping, 'scheme')),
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
        self.river_inflow = river_inflow
        self.seasonality = seasonality
        self.reservoir_capacity = reservoir_capacity
        self.potential_et = potential_et
        self.canal_loss = canal_loss
        self.pump_capacity = pump_capacity

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        flows = IrrigationSchemeInteraction(
            'flows',
            target='scheme',
            river_inflow=self.river_inflow,
            seasonality=self.seasonality,
            reservoir_capacity=self.reservoir_capacity,
            potential_et=self.potential_et,
            canal_loss=self.canal_loss,
            pump_capacity=self.pump_capacity,
        )
        return System(self.label, components=[IrrigationSchemeElement('scheme'), flows])


SYSTEM = 'irrigation'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/scheme/reservoir', name='reservoir', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/scheme/soil', name='root zone', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/scheme/groundwater', name='aquifer', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=5)
trajectory = IrrigationSystem().prepare().simulate(horizon=np.arange(731), observers=[observer])

# %%
# Groundwater as a buffer
# -----------------------
# The release from the reservoir covers the demand while the reservoir holds water. When it runs low the release
# falls, the pumping takes over up to the pump capacity, and the crops come under water stress only when both fall
# short.

times = np.asarray(trajectory.times)
fig, (stocks, flows) = plt.subplots(1, 2, figsize=(10, 4))
stocks.plot(times, trajectory.get_values('scheme.reservoir'), label='reservoir')
stocks.plot(times, trajectory.get_values('scheme.groundwater'), label='aquifer')
stocks.set_xlabel('days')
stocks.set_ylabel('million cubic metres')
stocks.set_title('Water stocks')
stocks.legend()
flows.plot(times, trajectory.get_values('scheme.irrigation'), label='irrigation')
flows.plot(times, trajectory.get_values('scheme.groundwater_pumping'), label='pumping')
flows.plot(times, trajectory.get_values('scheme.crop_water'), '--', label='crop water use')
flows.set_xlabel('days')
flows.set_ylabel('million cubic metres per day')
flows.set_title('Water flows')
flows.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the farmers pump the aquifer only when the reservoir runs
# low, drawing the aquifer down.

check_system(IrrigationSystem())

run = IrrigationSystem().prepare().simulate(np.arange(731) * 1.0, observers=[ConservationObserver()])
pumping, reservoir = run.get_values('scheme.pumping'), run.get_values('scheme.reservoir')
assert pumping.max() > 0
assert reservoir[pumping > 0].max() < 10.0
assert run.get_values('scheme.groundwater')[-1] < run.get_values('scheme.groundwater')[0]
assert IrrigationSystem(pump_capacity=0.0).prepare().system_.get_params()['flows__pump_capacity'] == 0.0
