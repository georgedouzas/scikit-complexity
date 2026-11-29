"""Finance systems: asset prices driven by correlated Wiener processes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, EulerMaruyamaSolver
from ....core.systems import BaseSystem, System
from ..common.assets import AssetElement, GeometricBrownianMotionInteraction


class CorrelatedGeometricBrownianMotionSystem(BaseSystem):
    """Two assets whose prices follow geometric Brownian motions.

    Correlated Wiener processes drive the motions. The Wiener processes `market` of dimension 2 with the covariance
    `[[1, rho], [rho, 1]]` drives the two prices, so their log returns over a short time have the correlation `rho`. The
    system has the assets `first` and `second`, whose motions share the Wiener processes `market`.

    Args:
        prices:
            The initial prices of the two assets.

        mu:
            The drifts of the two assets.

        sigma:
            The volatilities of the two assets.

        rho:
            The correlation of the two Wiener processes, from -1 to 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    Examples:
        >>> from skcomplex.systems.economics.finance import CorrelatedGeometricBrownianMotionSystem
        >>> CorrelatedGeometricBrownianMotionSystem(rho=0.5).prepare().system_.interactions[1].process[2]
        [[1.0, 0.5], [0.5, 1.0]]
    """

    field = 'economics/finance'
    topics = ('asset', 'sde', 'correlated noise')
    references = ('Black and Scholes 1973', 'Merton 1973')
    until = 1.0
    dt = 0.01

    def __init__(
        self,
        prices: tuple[float, float] = (100.0, 100.0),
        *,
        mu: tuple[float, float] = (0.05, 0.08),
        sigma: tuple[float, float] = (0.2, 0.3),
        rho: float = 0.7,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.prices = prices
        self.mu = mu
        self.sigma = sigma
        self.rho = rho
        self.random_state = random_state

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        labels = ('first', 'second')
        market = ('market', 2, [[1.0, self.rho], [self.rho, 1.0]])
        self.system_ = System(
            self.label,
            elements=[AssetElement(label, price=price) for label, price in zip(labels, self.prices, strict=True)],
            interactions=[
                GeometricBrownianMotionInteraction(
                    f'{label}_motion',
                    target=label,
                    process=market,
                    index=index,
                    mu=drift,
                    sigma=volatility,
                )
                for index, (label, drift, volatility) in enumerate(zip(labels, self.mu, self.sigma, strict=True))
            ],
            solver=EulerMaruyamaSolver(dt=1e-3),
        )
