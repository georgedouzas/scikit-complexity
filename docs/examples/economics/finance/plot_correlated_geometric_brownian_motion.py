"""
# Correlated geometric Brownian motions

Two asset prices follow geometric Brownian motions driven by the two processes of one `WienerProcess`, whose
covariance gives them the correlation `rho = 0.7`. The prices wander apart on their own drifts and volatilities, but
they rise and fall together, and their log returns are correlated with `rho`.
"""

# %%
# The example builds `CorrelatedGeometricBrownianMotionSystem` with prices of 100, drifts of 5 and 8 percent, and
# volatilities of 20 and 30 percent a year. It is simulated for three years in frames of 0.02 with the Euler-Maruyama
# scheme. The default blueprint shows both prices in one time series view. The `WienerProcess` that both motions bind is
# no component and draws no view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.economics.assets import AssetElement, GeometricBrownianMotionInteraction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

SOLVER = SDESolver(dt=1e-3)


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
    """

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
        """Return the system of the components built from the model constants."""
        labels = ('first', 'second')
        market = ('market', 2, [[1.0, self.rho], [self.rho, 1.0]])
        return System(
            self.label,
            components=[
                *[AssetElement(label, price=price) for label, price in zip(labels, self.prices, strict=True)],
                *[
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
            ],
        )


SYSTEM = 'correlated_geometric_brownian_motion'
RHO = 0.7

system = CorrelatedGeometricBrownianMotionSystem(rho=RHO, solver=SDESolver(dt=0.001), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(151) * 0.02)

# %%
# Correlated log returns
# ----------------------
# Over one frame the log return of each asset is its volatility times its Wiener increment plus a small drift, so the
# sample correlation of the two series of log returns should be close to `rho`, and their scatter should be an ellipse
# tilted along the diagonal.

first, second = (np.diff(np.log(trajectory.get_values(f'{label}.price'))) for label in ('first', 'second'))
correlation = np.corrcoef(first, second)[0, 1]
fig, (paths, returns) = plt.subplots(1, 2, figsize=(10, 4))
paths.plot(trajectory.times, trajectory.get_values('first.price'), label='first')
paths.plot(trajectory.times, trajectory.get_values('second.price'), label='second')
paths.set_xlabel('time (years)')
paths.set_ylabel('price')
paths.set_title('Prices that move together')
paths.legend()
returns.scatter(first, second, s=6, alpha=0.6)
returns.set_xlabel('log return of the first asset')
returns.set_ylabel('log return of the second asset')
returns.set_title(f'Sample correlation {correlation:.2f}, rho = {RHO}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the log returns per frame of the two assets have the sample correlation 0.7
# within 0.05.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(CorrelatedGeometricBrownianMotionSystem(rho=RHO, solver=SDESolver(dt=0.001), random_state=0))

correlated = CorrelatedGeometricBrownianMotionSystem(rho=0.7, solver=SDESolver(dt=1e-3), random_state=0)
paths = correlated.prepare().simulate(horizon=_horizon(100, 0.01))
first, second = (np.diff(np.log(paths.get_values(f'{label}.price'))) for label in ('first', 'second'))
assert first.size == 10_000
assert math.isclose(np.corrcoef(first, second)[0, 1], 0.7, abs_tol=0.05)
