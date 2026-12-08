"""Finance systems: asset prices driven by correlated Wiener processes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.assets import AssetElement, GeometricBrownianMotionInteraction

SOLVER = SDESolver(dt=1e-3)


class CorrelatedGeometricBrownianMotionSystem(BaseSystem):
    """Two assets whose prices follow geometric Brownian motions.

    Correlated Wiener processes drive the motions. The Wiener processes `market` of dimension 2 with the covariance
    `[[1, rho], [rho, 1]]` drives the two prices, so their log returns over a short time have the correlation `rho`. The
    system has the assets `first` and `second`, whose motions share the Wiener processes `market`.

    `simulate()` runs to time 1 in frames 0.01 apart by default.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Black and Scholes 1973
        - Merton 1973

    Examples:
        >>> from skcomplex.systems.economics.finance import CorrelatedGeometricBrownianMotionSystem
        >>> CorrelatedGeometricBrownianMotionSystem(rho=0.5).prepare().system_.interactions[1].process[2]
        [[1.0, 0.5], [0.5, 1.0]]
    """

    _horizon = np.arange(101) * 0.01

    _topics = ('asset', 'sde', 'correlated noise')

    def __init__(
        self,
        *,
        prices: tuple[float, float] = (100.0, 100.0),
        mu: tuple[float, float] = (0.05, 0.08),
        sigma: tuple[float, float] = (0.2, 0.3),
        rho: float = 0.7,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.prices = prices
        self.mu = mu
        self.sigma = sigma
        self.rho = rho

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        labels = ('first', 'second')
        market = ('market', 2, [[1.0, self.rho], [self.rho, 1.0]])
        return System(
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
        )
