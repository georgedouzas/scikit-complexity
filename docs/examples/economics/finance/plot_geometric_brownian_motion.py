"""
# Geometric Brownian motion

The price of an asset follows `dS = mu S dt + sigma S dW`, the system behind Black and Scholes' option pricing. The
returns are proportional to the price, so the price stays positive and wanders on a logarithmic scale, and the
log-price is a Brownian motion with drift `mu - sigma^2 / 2`.
"""

# %%
# The price starts at 100 with a drift of 5 percent and a volatility of 20 percent a year, and is simulated for ten
# years in steps of 0.05. The default blueprint shows one path of the price.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from shared.checks import check_system
from shared.economics.assets import AssetElement, GeometricBrownianMotionInteraction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable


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
        observables: Sequence[Observable] = (),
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
        self.price = price
        self.mu = mu
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        return System(
            self.label,
            components=[
                AssetElement('asset', price=self.price),
                GeometricBrownianMotionInteraction('gbm', target='asset', mu=self.mu, sigma=self.sigma),
            ],
        )


SYSTEM = 'geometric_brownian_motion'
PRICE, MU, SIGMA, YEARS, DT = 100.0, 0.05, 0.2, 10, 0.05

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = GeometricBrownianMotionSystem(price=PRICE, mu=MU, sigma=SIGMA, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(0.0, YEARS + DT / 2, DT))

# %%
# Log returns
# -----------
# The log returns over a lag `tau` are independent and normal with mean `(mu - sigma^2 / 2) tau` and variance
# `sigma^2 tau`. Along one path of 200 years, the variance of the log returns should grow linearly with the lag, and
# the one-step log returns should follow that normal density.

long_run = (
    GeometricBrownianMotionSystem(price=PRICE, mu=MU, sigma=SIGMA, random_state=1)
    .prepare()
    .simulate(horizon=np.arange(0.0, 200 + DT / 2, DT))
)
logs = np.log(long_run.get_values('asset.price'))
lags = np.unique(np.logspace(0, 2.5, 20).astype(int))
returns = logs[1:] - logs[:-1]
grid = np.linspace(returns.min(), returns.max(), 200)
fig, (scaling, density) = plt.subplots(1, 2, figsize=(10, 4))
scaling.loglog(lags * DT, [np.var(logs[lag:] - logs[:-lag]) for lag in lags], 'o', label='simulation')
scaling.loglog(lags * DT, SIGMA**2 * lags * DT, 'k--', lw=0.8, label='sigma^2 tau')
scaling.set_xlabel('lag tau (years)')
scaling.set_ylabel('variance of log return')
scaling.set_title('Diffusive growth of the log-price')
scaling.legend()
density.hist(returns, bins=50, density=True, alpha=0.5, label='simulation')
mean, std = (MU - SIGMA**2 / 2) * DT, SIGMA * np.sqrt(DT)
density.plot(grid, stats.norm.pdf(grid, mean, std), 'k', label='normal')
density.set_xlabel(f'log return over dt = {DT}')
density.set_ylabel('density')
density.set_title('Normal log returns')
density.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the price of an asset in geometric Brownian motion stays positive and
# repeats with its seed.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(GeometricBrownianMotionSystem(price=PRICE, mu=MU, sigma=SIGMA, random_state=0))

asset = System(
    components=[
        AssetElement('stock', price=100.0),
        GeometricBrownianMotionInteraction('gbm', target='stock', mu=0.05, sigma=0.2),
    ],
    random_state=7,
)
first = asset.prepare().simulate(horizon=_horizon(5, 0.1)).get_values('stock.price')
second = asset.prepare().simulate(horizon=_horizon(5, 0.1)).get_values('stock.price')
assert np.all(first > 0)
assert np.array_equal(first, second)
