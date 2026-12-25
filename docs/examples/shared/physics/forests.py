"""Forest dieback.

A tropical forest warms its soil, alone or coupled with the mitigation of a population.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.types import Role


class ForestCoverElement(Element):
    """Vegetation cover of a tropical forest.

    The cover `v` runs from 0 for bare soil to 1 for full forest. `ForestGrowthInteraction` gives the growth of the
    cover at the temperature of the soil.

    Args:
        label:
            The label of the forest.

        v:
            The initial vegetation cover.
    """

    def __init__(self, label: str, *, v: Annotated[float, RealSet.closed(0, 1)] = 0.8) -> None:
        super().__init__(label)
        self.v = v


class ForestGrowthInteraction(Interaction):
    """Logistic growth of the cover of a forest under its disturbance.

    The cover `v` of the target follows `v' = g v (1 - v) - gamma v`, with the growth rate `g = g0 (1 - ((T - Topt) /
    beta)²)` at the local temperature `T = Tv + a (1 - v)` of the forest, which peaks at `Topt`. Bare soil is warmer
    than forest by `a`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the forest.

        Tv:
            The ambient temperature, the temperature under full forest cover, in degrees Celsius.

        a:
            The warming of bare soil over forest.

        g0:
            The largest growth rate.

        beta:
            The half width of the growth rate against the temperature.

        Topt:
            The optimal temperature of growth.

        gamma:
            The disturbance rate.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        Tv: float = 30.0,
        a: float = 5.0,
        g0: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 10.0,
        Topt: float = 28.0,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.Tv = Tv
        self.a = a
        self.g0 = g0
        self.beta = beta
        self.Topt = Topt
        self.gamma = gamma

    def _get_efficiency(self, context: SimpleNamespace) -> Expression | float:
        """Return the factor of the growth rate, 1 for a forest on its own."""
        return 1

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic growth of the cover minus its disturbance.

        Args:
            context:
                The namespace of the forest, the time `t`, and the parameters.
        """
        super()._prepare(context)
        forest = context.target
        temperature = context.Tv + context.a * (1 - forest.v)
        growth = context.g0 * (1 - ((temperature - context.Topt) / context.beta) ** 2)
        rate = growth * self._get_efficiency(context) * forest.v * (1 - forest.v) - context.gamma * forest.v
        self.laws_ = [DynamicLaw(target=forest.v.diff(context.t), rate=rate)]
