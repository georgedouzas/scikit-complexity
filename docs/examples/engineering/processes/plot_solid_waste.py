"""
# Solid waste system

A growing city generates waste that is collected, recycled, composted, or landfilled. The landfill fills faster as the
population grows, and once it nears its capacity the residual waste is dumped in the open.
"""

# %%
# The city starts with a million people growing at 2% a year, each generating 0.2 tonnes of waste a year, and the
# landfill holds two million tonnes. The run lasts 40 years. The blueprint shows the landfill and the dumped waste.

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
from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import minimum, series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role

STOCKS = frozenset({'population', 'uncollected', 'recycled', 'composted', 'landfill', 'dumped', 'collection_capacity'})

LANDFILL_ACCEPTANCE = ((0.0, 0.9, 1.0), (1.0, 1.0, 0.0))


INITIAL_COLLECTION_SHARE = 0.75


class WasteSystemElement(Element):
    """Solid waste system of a growing city.

    It collects, recycles, composts, and landfills its waste.
    """

    def __init__(
        self,
        label: str,
        *,
        population: Annotated[object, RealSet.closed_open(0, oo), Quantity('people')] = 1000000.0,
        uncollected: Annotated[object, RealSet.closed_open(0, oo), Quantity('waste')] = 0.0,
        recycled: Annotated[object, RealSet.closed_open(0, oo), Quantity('waste')] = 0.0,
        composted: Annotated[object, RealSet.closed_open(0, oo), Quantity('waste')] = 0.0,
        landfill: Annotated[object, RealSet.closed_open(0, oo), Quantity('waste')] = 0.0,
        dumped: Annotated[object, RealSet.closed_open(0, oo), Quantity('waste')] = 0.0,
        collection_capacity: Annotated[object, RealSet.closed_open(0, oo)] = 150000.0,
    ) -> None:
        super().__init__(label)
        self.population = population
        self.uncollected = uncollected
        self.recycled = recycled
        self.composted = composted
        self.landfill = landfill
        self.dumped = dumped
        self.collection_capacity = collection_capacity


class WasteSystemInteraction(Interaction):
    """Generation, collection, treatment, and sales of the solid waste of a city.

    The flows read the stocks of the element the role `target` binds and the constants of the interaction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the stocks.

        growth_rate:
            The yearly growth rate of the population.

        per_capita:
            The waste generated per person, in tonnes per year.

        collection_time:
            The time to collect the uncollected waste, in years, which the collection capacity limits.

        recycling_share:
            The share of the collected waste that is recycled.

        composting_share:
            The share of the collected waste that is composted.

        landfill_capacity:
            The capacity of the landfill in tonnes.

        recycling_time:
            The time the recycled waste stays before it is sold, in years.

        composting_time:
            The time the compost stays before it is sold, in years.

        capacity_time:
            The time for the collection capacity to adjust to the generation, in years.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        growth_rate: object = 0.02,
        per_capita: Annotated[object, RealSet.closed_open(0, oo)] = 0.2,
        collection_time: Annotated[object, RealSet.open(0, oo)] = 0.05,
        recycling_share: Annotated[object, RealSet.closed_open(0, oo)] = 0.2,
        composting_share: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        landfill_capacity: Annotated[object, RealSet.open(0, oo)] = 2000000.0,
        recycling_time: Annotated[object, RealSet.open(0, oo)] = 0.25,
        composting_time: Annotated[object, RealSet.open(0, oo)] = 0.5,
        capacity_time: Annotated[object, RealSet.open(0, oo)] = 3.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.growth_rate = growth_rate
        self.per_capita = per_capita
        self.collection_time = collection_time
        self.recycling_share = recycling_share
        self.composting_share = composting_share
        self.landfill_capacity = landfill_capacity
        self.recycling_time = recycling_time
        self.composting_time = composting_time
        self.capacity_time = capacity_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows of the stocks of the target.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)

        def get_value(name: str) -> Expression:
            return context.get_value(f'{self.target}.{name}' if name in STOCKS else name)

        self.laws_: list[DynamicLaw] = WasteSystemInteraction._get_waste_laws(SimpleNamespace(get_value=get_value))

    @staticmethod
    def _get_generation(s: SimpleNamespace) -> Expression:
        """Return the generation of waste by the population."""
        return s.get_value('per_capita') * s.get_value('population')

    @staticmethod
    def _get_collection(s: SimpleNamespace) -> Expression:
        """Return the collection of waste, limited by the collection capacity."""
        return minimum(s.get_value('uncollected') / s.get_value('collection_time'), s.get_value('collection_capacity'))

    @staticmethod
    def _get_acceptance(s: SimpleNamespace) -> Expression:
        """Return the share of the residual waste that the landfill accepts as it fills."""
        return series(s.get_value('landfill') / s.get_value('landfill_capacity'), *LANDFILL_ACCEPTANCE)

    @staticmethod
    def _get_waste_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the generation, collection, treatment, and disposal of solid waste.

        The waste is that of a growing city.
        """
        population, uncollected, recycled = (s.get_value(name) for name in ('population', 'uncollected', 'recycled'))
        composted, landfill, dumped = (s.get_value(name) for name in ('composted', 'landfill', 'dumped'))
        collection_capacity = s.get_value('collection_capacity')
        recycling_share, composting_share = s.get_value('recycling_share'), s.get_value('composting_share')
        generation, collection, acceptance = (
            WasteSystemInteraction._get_generation(s),
            WasteSystemInteraction._get_collection(s),
            WasteSystemInteraction._get_acceptance(s),
        )
        residual = (1 - recycling_share - composting_share) * collection
        return [
            DynamicLaw(
                target={population: +1},
                rate=s.get_value('growth_rate') * population,
                label='population_growth',
            ),
            DynamicLaw(target={uncollected: +1}, rate=generation, label='waste_generation'),
            DynamicLaw(
                target={uncollected: -1, recycled: +1},
                rate=recycling_share * collection,
                label='recycling',
            ),
            DynamicLaw(
                target={uncollected: -1, composted: +1},
                rate=composting_share * collection,
                label='composting',
            ),
            DynamicLaw(target={uncollected: -1, landfill: +1}, rate=acceptance * residual, label='landfilling'),
            DynamicLaw(target={uncollected: -1, dumped: +1}, rate=(1 - acceptance) * residual, label='dumping'),
            DynamicLaw(target={recycled: -1}, rate=recycled / s.get_value('recycling_time'), label='recycled_sales'),
            DynamicLaw(target={composted: -1}, rate=composted / s.get_value('composting_time'), label='compost_sales'),
            DynamicLaw(
                target=collection_capacity,
                rate=(generation - collection_capacity) / s.get_value('capacity_time'),
            ),
        ]


class SolidWasteSystem(BaseSystem):
    """A solid waste system.

    The waste of a growing city is collected, recycled, composted, and landfilled. The population grows exponentially
    and generates waste in proportion to its size. The waste waits uncollected until the collection, limited by a
    collection capacity that the city expands towards the generation with a delay, removes it. The collected waste is
    recycled, composted, or sent to the landfill in fixed shares. Recycled material and compost leave for industry and
    farms. The landfill accepts waste until it nears its capacity, and a table function then turns the residual waste to
    open dumping. Waste is conserved, so the landfill fills up to its capacity and dumping takes over. The structure
    follows the solid waste management case of Bala, Arshad and Noh (2017), with illustrative constants in tonnes and
    years for a city of a million people.

    The system has the population `city.population`, the waste stocks `city.uncollected`, `city.recycled`,
    `city.composted`, `city.landfill`, and `city.dumped` in tonnes, the capacity `city.collection_capacity`, and the
    flows `city.population_growth`, `city.waste_generation`, `city.recycling`, `city.composting`,
    `city.landfilling`, `city.dumping`, `city.recycled_sales`, and `city.compost_sales` per year, over years. The
    observables of the system are `city.generation`, `city.collection`, and `city.acceptance`.

    Args:
        population:
            The initial population.

        growth_rate:
            The yearly growth rate of the population.

        per_capita:
            The waste generated per person, in tonnes per year.

        recycling_share:
            The share of the collected waste that is recycled.

        composting_share:
            The share of the collected waste that is composted.

        landfill_capacity:
            The capacity of the landfill in tonnes.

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

    _topics = ('waste management', 'urban', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        population: float = 1e6,
        growth_rate: float = 0.02,
        per_capita: float = 0.2,
        recycling_share: float = 0.2,
        composting_share: float = 0.3,
        landfill_capacity: float = 2e6,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('city.generation', partial(observe, WasteSystemInteraction._get_generation, 'city')),
            Observable('city.collection', partial(observe, WasteSystemInteraction._get_collection, 'city')),
            Observable('city.acceptance', partial(observe, WasteSystemInteraction._get_acceptance, 'city')),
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
        self.population = population
        self.growth_rate = growth_rate
        self.per_capita = per_capita
        self.recycling_share = recycling_share
        self.composting_share = composting_share
        self.landfill_capacity = landfill_capacity

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        city = WasteSystemElement(
            'city',
            population=self.population,
            collection_capacity=INITIAL_COLLECTION_SHARE * self.per_capita * self.population,
        )
        flows = WasteSystemInteraction(
            'flows',
            target='city',
            growth_rate=self.growth_rate,
            per_capita=self.per_capita,
            recycling_share=self.recycling_share,
            composting_share=self.composting_share,
            landfill_capacity=self.landfill_capacity,
        )
        return System(self.label, components=[city, flows])


SYSTEM = 'solid_waste'

blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/city/landfill', name='landfill'),
        rrb.TimeSeriesView(origin='/city/dumped', name='dumped'),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=5)
trajectory = SolidWasteSystem().prepare().simulate(horizon=np.arange(401) * 0.1, observers=[observer])

# %%
# Filling the landfill
# --------------------
# The population growth is the one reinforcing loop of the system, and the collection, the sales of recycled material
# and compost, and the capacity adjustment are balancing loops. The growth makes the landfilling rise until the
# acceptance table closes the landfill, and the residual waste then turns to dumping.

polarities = loops(SolidWasteSystem()).polarities
reinforcing, balancing = polarities.count('reinforcing'), polarities.count('balancing')
times = np.asarray(trajectory.times)
fig, (stocks, flows) = plt.subplots(1, 2, figsize=(10, 4))
stocks.plot(times, trajectory.get_values('city.landfill'), label='landfill')
stocks.plot(times, trajectory.get_values('city.dumped'), label='dumped')
stocks.axhline(2e6, color='grey', linestyle=':', label='landfill capacity')
stocks.set_xlabel('years')
stocks.set_ylabel('tonnes')
stocks.set_title('Waste stocks')
stocks.legend()
for path, label in [
    ('city.recycling', 'recycling'),
    ('city.composting', 'composting'),
    ('city.landfilling', 'landfilling'),
    ('city.dumping', 'dumping'),
]:
    flows.plot(times, trajectory.get_values(path), label=label)
flows.set_xlabel('years')
flows.set_ylabel('tonnes per year')
flows.set_title(f'Waste flows, {reinforcing} reinforcing and {balancing} balancing loops')
flows.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the landfill fills up to its capacity before any waste is
# dumped, with one reinforcing loop.

check_system(SolidWasteSystem())

run = (
    SolidWasteSystem(landfill_capacity=2e6).prepare().simulate(np.arange(401) * 0.1, observers=[ConservationObserver()])
)
landfill, dumped = run.get_values('city.landfill'), run.get_values('city.dumped')
assert landfill.max() <= 2e6 * (1 + 1e-6)
assert np.isclose(landfill[-1], 2e6, rtol=1e-3)
assert abs(dumped[landfill < 0.8 * 2e6].max()) <= 1e-6
assert dumped[-1] > 0
assert loops(SolidWasteSystem().prepare().system_).polarities.count('reinforcing') == 1
