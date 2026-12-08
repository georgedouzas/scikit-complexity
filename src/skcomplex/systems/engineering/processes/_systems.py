"""Process systems: stocks of grain, waste, food, and water.

Engineered systems move the stocks between holders.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import clip, distributed_delay, minimum, series, step
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity, Role

MONTHS_PER_YEAR = 12.0
HUSK_SHARE = 0.2
BRAN_SHARE = 0.08
DAYS_PER_YEAR = 365.0
WATER_STRESS = ((0.0, 0.3, 0.6, 1.0), (0.0, 0.5, 1.0, 1.0))
LANDFILL_ACCEPTANCE = ((0.0, 0.9, 1.0), (1.0, 1.0, 0.0))
INITIAL_COLLECTION_SHARE = 0.75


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

    The flows read the stocks of the element the role `target` binds and the parameters of the interaction.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import ReliefPipelineInteraction
        >>> ReliefPipelineInteraction('flows', target='relief').target
        'relief'
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = SimpleNamespace(**vars(context), **vars(context.target))
        self.laws_: list[BaseLaw] = ReliefPipelineInteraction._get_relief_laws(s)

    @staticmethod
    def _need(s: SimpleNamespace) -> Expression:
        """Return the need of relief food.

        It starts at the onset of the disaster.
        """
        return s.ration * s.affected * step(s.t, s.onset)

    @staticmethod
    def _get_shipments(s: SimpleNamespace) -> Expression:
        """Return the shipments that meet the need and close the gaps.

        The gaps are those of the stock and of the pipeline.
        """
        need = ReliefPipelineInteraction._need(s)
        stock_gap = (s.cover * need - s.warehouse) / s.stock_time
        pipeline_gap = (s.shipping_delay * need - s.in_transit) / s.pipeline_time
        return clip(need + stock_gap + pipeline_gap, 0)

    @staticmethod
    def _get_relief_laws(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the shipments, arrivals, and distribution of relief food.

        They follow a disaster.
        """
        shipments = ReliefPipelineInteraction._get_shipments(s)
        return [
            RateLaw({s.in_transit: +1}, shipments, label='shipping'),
            RateLaw(
                {s.in_transit: -1, s.warehouse: +1},
                distributed_delay(shipments, s.shipping_delay, 3),
                label='arrivals',
            ),
            RateLaw(
                {s.warehouse: -1},
                minimum(ReliefPipelineInteraction._need(s), s.warehouse / s.distribution_time),
                label='distribution',
            ),
        ]


class RiceMillElement(Element):
    """Rice mill that buys seasonal paddy, mills it, and adjusts its capacity.

    The paddy is milled into rice, husk, and bran.
    """

    def __init__(
        self,
        label: str,
        *,
        paddy: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 2000.0,
        rice: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 1300.0,
        husk: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 400.0,
        bran: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 160.0,
        capacity: Annotated[object, RealSet.closed_open(0, oo)] = 2000.0,
    ) -> None:
        super().__init__(label)
        self.paddy = paddy
        self.rice = rice
        self.husk = husk
        self.bran = bran
        self.capacity = capacity


class RiceMillInteraction(Interaction):
    """Procurement, milling, and sales of a rice mill, and the adjustment of its capacity.

    The flows read the stocks of the element the role `target` binds and the parameters of the interaction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the stocks.

        harvest:
            The mean paddy procurement in tonnes per month.

        seasonality:
            The relative amplitude of the yearly harvest cycle.

        procurement_delay:
            The average time for purchased paddy to reach the mill, in months.

        milling_time:
            The time to mill the paddy stock, in months, which gives the indicated milling.

        outturn:
            The fraction of the milled paddy that becomes rice.

        husk_share:
            The fraction of the milled paddy that becomes husk.

        bran_share:
            The fraction of the milled paddy that becomes bran.

        dispatch_time:
            The time the rice stays in the inventory before it is sold, in months.

        by_product_time:
            The time the husk and the bran stay in their inventories before they are sold, in months.

        perception_time:
            The time over which the mill smooths the indicated milling, in months.

        expansion_time:
            The time for the capacity to adjust to the perceived milling rate, in months.

    Examples:
        >>> from skcomplex.systems.engineering.processes import RiceMillInteraction
        >>> RiceMillInteraction('flows', target='mill').target
        'mill'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        harvest: Annotated[object, RealSet.closed_open(0, oo)] = 2000.0,
        seasonality: Annotated[object, RealSet.closed_open(0, oo)] = 0.8,
        procurement_delay: Annotated[object, RealSet.open(0, oo)] = 1.0,
        milling_time: Annotated[object, RealSet.open(0, oo)] = 1.0,
        outturn: Annotated[object, RealSet.closed_open(0, oo)] = 0.65,
        husk_share: Annotated[object, RealSet.closed_open(0, oo)] = HUSK_SHARE,
        bran_share: Annotated[object, RealSet.closed_open(0, oo)] = BRAN_SHARE,
        dispatch_time: Annotated[object, RealSet.open(0, oo)] = 1.0,
        by_product_time: Annotated[object, RealSet.open(0, oo)] = 1.0,
        perception_time: Annotated[object, RealSet.open(0, oo)] = 6.0,
        expansion_time: Annotated[object, RealSet.open(0, oo)] = 12.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.harvest = harvest
        self.seasonality = seasonality
        self.procurement_delay = procurement_delay
        self.milling_time = milling_time
        self.outturn = outturn
        self.husk_share = husk_share
        self.bran_share = bran_share
        self.dispatch_time = dispatch_time
        self.by_product_time = by_product_time
        self.perception_time = perception_time
        self.expansion_time = expansion_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows of the stocks of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = SimpleNamespace(**vars(context), **vars(context.target))
        self.laws_: list[BaseLaw] = RiceMillInteraction._get_rice_mill_laws(s)

    @staticmethod
    def _get_season(mean: Expression, amplitude: Expression, t: Expression, period: float) -> Expression:
        """Return a seasonal value that oscillates about its mean.

        It has a relative amplitude and a period.
        """
        return mean * (1 + amplitude * sin(2 * math.pi * t / period))

    @staticmethod
    def _get_procurement(s: SimpleNamespace) -> Expression:
        """Return the procurement of paddy.

        It is the seasonal harvest after the procurement delay.
        """
        season = RiceMillInteraction._get_season(s.harvest, s.seasonality, s.t, MONTHS_PER_YEAR)
        return distributed_delay(season, s.procurement_delay, 3)

    @staticmethod
    def _get_indicated_milling(s: SimpleNamespace) -> Expression:
        """Return the indicated milling, the paddy milled over the milling time."""
        return s.paddy / s.milling_time

    @staticmethod
    def _get_milling(s: SimpleNamespace) -> Expression:
        """Return the milling, the indicated milling limited by the capacity."""
        return minimum(RiceMillInteraction._get_indicated_milling(s), s.capacity)

    @staticmethod
    def _get_rice_mill_laws(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the procurement, milling, and sales of a rice mill.

        It also returns the adjustment of its milling capacity.
        """
        milling = RiceMillInteraction._get_milling(s)
        losses = 1 - s.outturn - s.husk_share - s.bran_share
        perceived = distributed_delay(RiceMillInteraction._get_indicated_milling(s), s.perception_time, conserved=False)
        return [
            RateLaw({s.paddy: +1}, RiceMillInteraction._get_procurement(s), label='paddy_purchases'),
            RateLaw({s.paddy: -1, s.rice: +1}, s.outturn * milling, label='milled_rice'),
            RateLaw({s.paddy: -1, s.husk: +1}, s.husk_share * milling, label='husk_output'),
            RateLaw({s.paddy: -1, s.bran: +1}, s.bran_share * milling, label='bran_output'),
            RateLaw({s.paddy: -1}, losses * milling, label='milling_losses'),
            RateLaw({s.rice: -1}, s.rice / s.dispatch_time, label='rice_sales'),
            RateLaw({s.husk: -1}, s.husk / s.by_product_time, label='husk_sales'),
            RateLaw({s.bran: -1}, s.bran / s.by_product_time, label='bran_sales'),
            RateLaw(
                s.capacity,
                (perceived - s.capacity) / s.expansion_time,
            ),
        ]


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

    The flows read the stocks of the element the role `target` binds and the parameters of the interaction.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import IrrigationSchemeInteraction
        >>> IrrigationSchemeInteraction('flows', target='scheme').target
        'scheme'
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = SimpleNamespace(**vars(context), **vars(context.target))
        self.laws_: list[BaseLaw] = IrrigationSchemeInteraction._get_irrigation_laws(s)

    @staticmethod
    def _get_demand(s: SimpleNamespace) -> Expression:
        """Return the water demand of the crops.

        It is their evapotranspiration and the refill of the root zone.
        """
        return clip(s.potential_et + (s.moisture_target * s.field_capacity - s.soil) / s.refill_time, 0)

    @staticmethod
    def _get_reservoir_release(s: SimpleNamespace) -> Expression:
        """Return the release of the reservoir.

        It is the demand before the canal losses, limited by the reservoir.
        """
        return minimum(IrrigationSchemeInteraction._get_demand(s) / (1 - s.canal_loss), s.reservoir / s.release_time)

    @staticmethod
    def _get_pumping(s: SimpleNamespace) -> Expression:
        """Return the pumping of groundwater.

        It is the demand the release leaves, limited by the pumps and the aquifer.
        """
        unmet = IrrigationSchemeInteraction._get_demand(s) - (
            1 - s.canal_loss
        ) * IrrigationSchemeInteraction._get_reservoir_release(s)
        return minimum(clip(unmet, 0), minimum(s.pump_capacity, s.groundwater / s.pump_time))

    @staticmethod
    def _get_irrigation_laws(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the water balance of a reservoir, the root zone, and the aquifer.

        The root zone is that of the irrigated crops, and the aquifer is below them.
        """
        release = IrrigationSchemeInteraction._get_reservoir_release(s)
        crop_water = s.potential_et * series(s.soil / s.field_capacity, *WATER_STRESS)
        spill = clip(s.reservoir - s.reservoir_capacity, 0) / s.spill_time
        return [
            RateLaw(
                {s.reservoir: +1},
                RiceMillInteraction._get_season(s.river_inflow, s.seasonality, s.t, DAYS_PER_YEAR),
                label='inflow',
            ),
            RateLaw({s.reservoir: -1}, s.evaporation * s.reservoir, label='reservoir_evaporation'),
            RateLaw({s.reservoir: -1}, spill, label='spill'),
            RateLaw({s.reservoir: -1, s.soil: +1}, (1 - s.canal_loss) * release, label='irrigation'),
            RateLaw({s.reservoir: -1, s.groundwater: +1}, s.canal_loss * release, label='seepage'),
            RateLaw(
                {s.groundwater: -1, s.soil: +1},
                IrrigationSchemeInteraction._get_pumping(s),
                label='groundwater_pumping',
            ),
            RateLaw({s.soil: -1}, crop_water, label='crop_water'),
            RateLaw({s.soil: -1, s.groundwater: +1}, s.percolation * s.soil, label='deep_percolation'),
            RateLaw({s.groundwater: -1}, s.groundwater / s.baseflow_time, label='baseflow'),
        ]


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

    The flows read the stocks of the element the role `target` binds and the parameters of the interaction.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import WasteSystemInteraction

        >>> WasteSystemInteraction('flows', target='city').target
        'city'
    """

    _law_classes = (RateLaw,)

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
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = SimpleNamespace(**vars(context), **vars(context.target))
        self.laws_: list[BaseLaw] = WasteSystemInteraction._get_waste_laws(s)

    @staticmethod
    def _get_generation(s: SimpleNamespace) -> Expression:
        """Return the generation of waste by the population."""
        return s.per_capita * s.population

    @staticmethod
    def _get_collection(s: SimpleNamespace) -> Expression:
        """Return the collection of waste, limited by the collection capacity."""
        return minimum(s.uncollected / s.collection_time, s.collection_capacity)

    @staticmethod
    def _get_acceptance(s: SimpleNamespace) -> Expression:
        """Return the share of the residual waste that the landfill accepts as it fills."""
        return series(s.landfill / s.landfill_capacity, *LANDFILL_ACCEPTANCE)

    @staticmethod
    def _get_waste_laws(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the generation, collection, treatment, and disposal of solid waste.

        The waste is that of a growing city.
        """
        generation, collection, acceptance = (
            WasteSystemInteraction._get_generation(s),
            WasteSystemInteraction._get_collection(s),
            WasteSystemInteraction._get_acceptance(s),
        )
        residual = (1 - s.recycling_share - s.composting_share) * collection
        return [
            RateLaw({s.population: +1}, s.growth_rate * s.population, label='population_growth'),
            RateLaw({s.uncollected: +1}, generation, label='waste_generation'),
            RateLaw({s.uncollected: -1, s.recycled: +1}, s.recycling_share * collection, label='recycling'),
            RateLaw({s.uncollected: -1, s.composted: +1}, s.composting_share * collection, label='composting'),
            RateLaw({s.uncollected: -1, s.landfill: +1}, acceptance * residual, label='landfilling'),
            RateLaw({s.uncollected: -1, s.dumped: +1}, (1 - acceptance) * residual, label='dumping'),
            RateLaw({s.recycled: -1}, s.recycled / s.recycling_time, label='recycled_sales'),
            RateLaw({s.composted: -1}, s.composted / s.composting_time, label='compost_sales'),
            RateLaw(s.collection_capacity, (generation - s.collection_capacity) / s.capacity_time),
        ]


def _observe(function: Callable[[SimpleNamespace], Expression], holder: str, s: SimpleNamespace) -> Expression:
    """Return a function of the stocks of a holder and the parameters of its flows.

    The holder is read from the namespace of the system.
    """
    return function(SimpleNamespace(**vars(s.flows), **vars(vars(s)[holder]), t=s.t))


class RiceMillingSystem(BaseSystem):
    """A rice milling system.

    A mill buys paddy, mills it into rice and by-products, and sells them. Paddy arrives from the farms through a
    third-order procurement delay, at a rate that follows the harvest season around its mean. The mill processes its
    paddy stock in a month, as far as its milling capacity allows, and splits the milled paddy by mass into rice, the
    outturn, husk, bran, and milling losses. Rice, husk, and bran leave their inventories for the market at a fixed
    coverage. The capacity adjusts to the smoothed indicated milling rate, so in the harvest season the capacity lags
    and paddy accumulates, and in the lean season the capacity idles. Grain is conserved, every change of the paddy,
    rice, husk, and bran stocks is a flow, and over a year the milled paddy and the rice sales match the mean harvest
    and its outturn. The structure follows the rice milling case of Bala, Arshad and Noh (2017), with illustrative
    parameters in tonnes and months, since the case data are specific to their study.

    The system has the grain stocks `mill.paddy`, `mill.rice`, `mill.husk`, and `mill.bran` in tonnes, the capacity
    `mill.capacity`, and the flows `mill.paddy_purchases`, `mill.milled_rice`, `mill.husk_output`,
    `mill.bran_output`, `mill.milling_losses`, `mill.rice_sales`, `mill.husk_sales`, and `mill.bran_sales` in
    tonnes per month, over months.
    The observables of the system are `mill.procurement`, `mill.indicated_milling`, and `mill.milling`.

    `simulate()` runs to time 120 in frames 0.25 apart by default.

    Args:
        harvest:
            The mean paddy procurement in tonnes per month.

        seasonality:
            The relative amplitude of the yearly harvest cycle.

        procurement_delay:
            The average time for purchased paddy to reach the mill, in months.

        outturn:
            The fraction of the milled paddy that becomes rice.

        capacity:
            The initial milling capacity in tonnes of paddy per month.

        expansion_time:
            The time for the capacity to adjust to the perceived milling rate, in months.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import RiceMillingSystem
        >>> RiceMillingSystem(capacity=1500.0).prepare().system_.elements[0].capacity
        1500.0
    """

    _horizon = np.arange(481) * 0.25

    _topics = ('agriculture', 'milling', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        harvest: float = 2000.0,
        seasonality: float = 0.8,
        procurement_delay: float = 1.0,
        outturn: float = 0.65,
        capacity: float = 2000.0,
        expansion_time: float = 12.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mill.procurement', partial(_observe, RiceMillInteraction._get_procurement, 'mill')),
            Observable('mill.indicated_milling', partial(_observe, RiceMillInteraction._get_indicated_milling, 'mill')),
            Observable('mill.milling', partial(_observe, RiceMillInteraction._get_milling, 'mill')),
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
        self.harvest = harvest
        self.seasonality = seasonality
        self.procurement_delay = procurement_delay
        self.outturn = outturn
        self.capacity = capacity
        self.expansion_time = expansion_time

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        mill = RiceMillElement(
            'mill',
            paddy=self.harvest,
            rice=self.outturn * self.harvest,
            husk=HUSK_SHARE * self.harvest,
            bran=BRAN_SHARE * self.harvest,
            capacity=self.capacity,
        )
        flows = RiceMillInteraction(
            'flows',
            target='mill',
            harvest=self.harvest,
            seasonality=self.seasonality,
            procurement_delay=self.procurement_delay,
            outturn=self.outturn,
            expansion_time=self.expansion_time,
        )
        return System(self.label, elements=[mill], interactions=[flows])


class SolidWasteSystem(BaseSystem):
    """A solid waste system.

    The waste of a growing city is collected, recycled, composted, and landfilled. The population grows exponentially
    and generates waste in proportion to its size. The waste waits uncollected until the collection, limited by a
    collection capacity that the city expands towards the generation with a delay, removes it. The collected waste is
    recycled, composted, or sent to the landfill in fixed shares. Recycled material and compost leave for industry and
    farms. The landfill accepts waste until it nears its capacity, and a table function then turns the residual waste to
    open dumping. Waste is conserved, so the landfill fills up to its capacity and dumping takes over. The structure
    follows the solid waste management case of Bala, Arshad and Noh (2017), with illustrative parameters in tonnes and
    years for a city of a million people.

    The system has the population `city.population`, the waste stocks `city.uncollected`, `city.recycled`,
    `city.composted`, `city.landfill`, and `city.dumped` in tonnes, the capacity `city.collection_capacity`, and the
    flows `city.population_growth`, `city.waste_generation`, `city.recycling`, `city.composting`,
    `city.landfilling`, `city.dumping`, `city.recycled_sales`, and `city.compost_sales` per year, over years. The
    observables of the system are `city.generation`, `city.collection`, and `city.acceptance`.

    `simulate()` runs to time 40 in frames 0.1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import SolidWasteSystem
        >>> SolidWasteSystem(landfill_capacity=1e6).prepare().system_.get_params()['flows__landfill_capacity']
        1000000.0
    """

    _horizon = np.arange(401) * 0.1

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
            Observable('city.generation', partial(_observe, WasteSystemInteraction._get_generation, 'city')),
            Observable('city.collection', partial(_observe, WasteSystemInteraction._get_collection, 'city')),
            Observable('city.acceptance', partial(_observe, WasteSystemInteraction._get_acceptance, 'city')),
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
        """Return the components of the system built from its model parameters."""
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
        return System(self.label, elements=[city], interactions=[flows])


class FoodReliefSystem(BaseSystem):
    """A food relief system.

    A pipeline ships food to a warehouse and distributes it to people in need. A disaster at `onset` leaves `affected`
    people who need a daily ration. The relief agency ships food at the need plus corrections that close the gaps
    between the warehouse stock and its desired cover of the need, and between the food in transit and the need over the
    shipping delay. Shipped food enters the pipeline and arrives at the warehouse through a third-order material delay.
    The warehouse distributes the need while its stock lasts. Food is conserved, so almost nothing reaches the people in
    the first days after the disaster, and the gap closes as the pipeline fills. The structure follows the relief food
    example of Bala, Arshad and Noh (2017, Section 4.11), with illustrative parameters in tonnes and days.

    The system has the food stocks `relief.in_transit` and `relief.warehouse` in tonnes, and the flows
    `relief.shipping`, `relief.arrivals`, and `relief.distribution` in tonnes per day, over days. The observables of the
    system are `relief.need` and `relief.shipments`.

    `simulate()` runs to time 120 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import FoodReliefSystem
        >>> FoodReliefSystem(shipping_delay=7.0).prepare().system_.get_params()['flows__shipping_delay']
        7.0
    """

    _horizon = np.arange(241) * 0.5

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
            Observable('relief.need', partial(_observe, ReliefPipelineInteraction._need, 'relief')),
            Observable('relief.shipments', partial(_observe, ReliefPipelineInteraction._get_shipments, 'relief')),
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
        """Return the components of the system built from its model parameters."""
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
        return System(self.label, elements=[ReliefPipelineElement('relief')], interactions=[flows])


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
    Arshad and Noh (2017, Section 4.11), with illustrative parameters in millions of cubic metres and days.

    The system has the water stocks `scheme.reservoir`, `scheme.soil`, and `scheme.groundwater`, and the flows
    `scheme.inflow`, `scheme.reservoir_evaporation`, `scheme.spill`, `scheme.irrigation`, `scheme.seepage`,
    `scheme.groundwater_pumping`, `scheme.crop_water`, `scheme.deep_percolation`, and `scheme.baseflow` per day,
    over days. The observables of the system are `scheme.demand`, `scheme.release`, and `scheme.pumping`.

    `simulate()` runs to time 730 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.processes import IrrigationSystem
        >>> IrrigationSystem(pump_capacity=0.0).prepare().system_.get_params()['flows__pump_capacity']
        0.0
    """

    _horizon = np.arange(731.0)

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
            Observable('scheme.demand', partial(_observe, IrrigationSchemeInteraction._get_demand, 'scheme')),
            Observable(
                'scheme.release',
                partial(_observe, IrrigationSchemeInteraction._get_reservoir_release, 'scheme'),
            ),
            Observable('scheme.pumping', partial(_observe, IrrigationSchemeInteraction._get_pumping, 'scheme')),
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
        """Return the components of the system built from its model parameters."""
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
        return System(self.label, elements=[IrrigationSchemeElement('scheme')], interactions=[flows])
