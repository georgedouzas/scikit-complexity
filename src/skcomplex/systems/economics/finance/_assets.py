"""Finance systems: asset prices."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.assets import AssetElement, GeometricBrownianMotionInteraction


class GeometricBrownianMotionSystem(BaseSystem):
    """An asset whose price follows geometric Brownian motion.

    The system has the asset `asset`.

    Args:
        price:
            The initial price.

        mu:
            The drift.

        sigma:
            The volatility.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Black and Scholes 1973

    Examples:
        >>> from skcomplex.systems.economics.finance import GeometricBrownianMotionSystem
        >>> GeometricBrownianMotionSystem(sigma=0.3).prepare().system_.interactions[0].sigma
        0.3
    """

    _topics = ('asset', 'sde')

    def __init__(
        self,
        *,
        price: float = 100.0,
        mu: float = 0.05,
        sigma: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 1.0,
        dt: float | None = 0.01,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.price = price
        self.mu = mu
        self.sigma = sigma

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        self.system_ = System(
            self.label,
            elements=[AssetElement('asset', price=self.price)],
            interactions=[GeometricBrownianMotionInteraction('gbm', target='asset', mu=self.mu, sigma=self.sigma)],
        )
