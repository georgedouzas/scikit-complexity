"""Process realizations that several engineering gallery scripts share.

They are the flows of a rice mill, whose season also sets the river inflow of an irrigation scheme, and the
observation of a quantity of an interaction.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import distributed_delay, minimum
from skcomplex.systems import Interaction
from skcomplex.types import Role

MONTHS_PER_YEAR = 12.0
STOCKS = frozenset({'paddy', 'rice', 'husk', 'bran', 'capacity'})
HUSK_SHARE = 0.2
BRAN_SHARE = 0.08


class RiceMillInteraction(Interaction):
    """Procurement, milling, and sales of a rice mill, and the adjustment of its capacity.

    The flows read the stocks of the target element and the constants of the interaction.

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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)

        def get_value(name: str) -> Expression:
            return context.get_value(f'{self.target}.{name}' if name in STOCKS else name)

        self.laws_: list[DynamicLaw] = RiceMillInteraction._get_rice_mill_laws(SimpleNamespace(get_value=get_value))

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
        harvest, seasonality, t = s.get_value('harvest'), s.get_value('seasonality'), s.get_value('time')
        season = RiceMillInteraction._get_season(harvest, seasonality, t, MONTHS_PER_YEAR)
        return distributed_delay(season, s.get_value('procurement_delay'), 3)

    @staticmethod
    def _get_indicated_milling(s: SimpleNamespace) -> Expression:
        """Return the indicated milling, the paddy milled over the milling time."""
        return s.get_value('paddy') / s.get_value('milling_time')

    @staticmethod
    def _get_milling(s: SimpleNamespace) -> Expression:
        """Return the milling, the indicated milling limited by the capacity."""
        return minimum(RiceMillInteraction._get_indicated_milling(s), s.get_value('capacity'))

    @staticmethod
    def _get_rice_mill_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the procurement, milling, and sales of a rice mill.

        It also returns the adjustment of its milling capacity.
        """
        milling = RiceMillInteraction._get_milling(s)
        paddy, rice, husk, bran, capacity = (
            s.get_value(name) for name in ('paddy', 'rice', 'husk', 'bran', 'capacity')
        )
        outturn, husk_share, bran_share = s.get_value('outturn'), s.get_value('husk_share'), s.get_value('bran_share')
        dispatch_time, by_product_time = s.get_value('dispatch_time'), s.get_value('by_product_time')
        losses = 1 - outturn - husk_share - bran_share
        indicated = RiceMillInteraction._get_indicated_milling(s)
        perceived = distributed_delay(indicated, s.get_value('perception_time'), conserved=False)
        return [
            DynamicLaw(target={paddy: +1}, rate=RiceMillInteraction._get_procurement(s), label='paddy_purchases'),
            DynamicLaw(target={paddy: -1, rice: +1}, rate=outturn * milling, label='milled_rice'),
            DynamicLaw(target={paddy: -1, husk: +1}, rate=husk_share * milling, label='husk_output'),
            DynamicLaw(target={paddy: -1, bran: +1}, rate=bran_share * milling, label='bran_output'),
            DynamicLaw(target={paddy: -1}, rate=losses * milling, label='milling_losses'),
            DynamicLaw(target={rice: -1}, rate=rice / dispatch_time, label='rice_sales'),
            DynamicLaw(target={husk: -1}, rate=husk / by_product_time, label='husk_sales'),
            DynamicLaw(target={bran: -1}, rate=bran / by_product_time, label='bran_sales'),
            DynamicLaw(target=capacity, rate=(perceived - capacity) / s.get_value('expansion_time')),
        ]


def observe(function: Callable[[SimpleNamespace], Expression], holder: str, s: SimpleNamespace) -> Expression:
    """Return a function of the stocks of a holder and the constants of its flows.

    The holder is read from the namespace of the system. The function reads a value by its name, or by its path
    through the holder or the flows, such as `get_value('mill.paddy')`, and the time as `get_value('time')`.
    """
    values = {**vars(s.flows), **vars(vars(s)[holder])}

    def get_value(path: str, **options: object) -> object:
        del options
        if path == 'time':
            return s.t
        head, dot, name = path.partition('.')
        return values[name if dot and head in {holder, 'flows'} else path]

    return function(SimpleNamespace(**values, t=s.t, get_value=get_value))
