"""Assets shared by the economics packages.

They are assets with a price and the geometric Brownian motion of a price.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, NoiseLaw, RateLaw
from skcomplex.types import Role, WienerProcess


class AssetElement(Element):
    """Traded asset described by its price.

    Args:
        label:
            The label of the asset.

        price:
            The initial price.
    """

    def __init__(
        self,
        label: str,
        *,
        price: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.price = price


class GeometricBrownianMotionInteraction(Interaction):
    """Geometric Brownian motion of the price of an asset.

    It follows `dS = mu * S * dt + sigma * S * dW`. The Wiener process `dW` is independent by default, or process
    `index` of the Wiener processes `(label, dimension, covariance)` that correlate it with the motions of other assets.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the asset.

        mu:
            The drift.

        sigma:
            The volatility.

        process:
            The Wiener processes `(label, dimension, covariance)`, one of which drives the price, or `None` for an
            independent process.

        index:
            The process of `process` that drives the price, or `None` without processes.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 0.05,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        process: WienerProcess | None = None,
        index: int | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.sigma = sigma
        self.process = process
        self.index = index

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift `mu * S` and the noise `sigma * S dW` of the price as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        price = context.target.price
        process = None
        if self.process is not None:
            process = context.process.dW if self.index is None else context.process.dW[self.index]
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=price, rate=context.mu * price),
            DynamicLaw(target=price, noise=context.sigma * price, noise_params={'process': process}),
        ]


__all__: list[str] = [
    'AssetElement',
    'GeometricBrownianMotionInteraction',
]
