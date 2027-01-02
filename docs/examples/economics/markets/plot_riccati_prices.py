"""
# Riccati prices

The price moves in proportion to the excess demand, with a linear demand and a supply that saturates quadratically.
The price equation is then a Riccati equation with two equilibrium prices: the lower one attracts every price below
the higher one, and prices above the higher one blow up in finite time.
"""

# %%
# The demand is `D = 10 - P` and the supply `S = 1 + 2 P - 0.1 P^2`, so `dP/dt = 9 - 3 P + 0.1 P^2`, with equilibria
# near 3.38 and 26.62. The price starts at 25, slightly below the unstable equilibrium, so it lingers there and then
# falls to the stable one, which the blueprint shows.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class RiccatiPricesSystem(DynamicalSystem):
    """A price that moves with excess demand.

    Demand is linear and supply is quadratic and saturating. The price follows the Riccati equation `dP/dt = k (D - S)`
    with demand `D = beta - lam P` and supply `S = delta + alpha P + gamma P^2`. When
    `(lam + alpha)^2 > 4 gamma (delta - beta)` there are two equilibrium prices, and prices below the larger one
    converge to the smaller one. Otherwise the price blows up in finite time. The system has the price `market.P`.

    Args:
        price:
            The initial price.

        k:
            The speed of the price adjustment.

        beta:
            The demand at price zero.

        lam:
            The slope of the demand.

        delta:
            The supply at price zero.

        alpha:
            The linear intensity of the supply.

        gamma:
            The quadratic intensity of the supply, negative for saturation.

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
        - Forrest 2018
    """

    _topics = ('market', 'riccati', 'ode')

    def __init__(
        self,
        *,
        price: float = 1.0,
        k: float = 1.0,
        beta: float = 10.0,
        lam: float = 1.0,
        delta: float = 1.0,
        alpha: float = 2.0,
        gamma: float = -0.1,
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
            element='market',
            label=label,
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
        self.k = k
        self.beta = beta
        self.lam = lam
        self.delta = delta
        self.alpha = alpha
        self.gamma = gamma

    @staticmethod
    def _get_excess_demand(s: SimpleNamespace) -> Expression:
        """Return the rate of the price.

        It is `k` times the demand `beta - lam P` less supply `delta + alpha P + g P^2`.
        """
        price = s.get_value('market.P')
        demand = s.get_value('beta') - s.get_value('lam') * price
        supply = s.get_value('delta') + s.get_value('alpha') * price + s.get_value('gamma') * price**2
        return s.get_value('k') * (demand - supply)

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'P': self.price,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'k': self.k,
            'beta': self.beta,
            'lam': self.lam,
            'delta': self.delta,
            'alpha': self.alpha,
            'gamma': self.gamma,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model constants."""
        return {
            'P': self._get_excess_demand,
        }


SYSTEM = 'riccati_prices'
GAMMA = -0.1
LOW, HIGH = np.sort(np.roots([-GAMMA, -3.0, 9.0]))

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = RiccatiPricesSystem(price=25.0).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.02)

# %%
# Phase line and the exact solution
# ---------------------------------
# Writing `dP/dt = 0.1 (P - P1) (P - P2)` with the equilibria `P1 < P2`, the ratio `(P - P2) / (P - P1)` grows as
# `exp(0.1 (P2 - P1) t)`, which gives the price in closed form. Prices started anywhere below `P2` should follow it
# onto `P1`, and the phase line shows why prices above `P2` escape.


def exact(start, times):
    """Return the closed-form price of the Riccati equation."""
    ratio = (start - HIGH) / (start - LOW) * np.exp(-GAMMA * (HIGH - LOW) * times)
    return (HIGH - ratio * LOW) / (1 - ratio)


prices = np.linspace(-2.0, 30.0, 200)
fig, (phase, paths) = plt.subplots(1, 2, figsize=(10, 4))
phase.plot(prices, 9.0 - 3.0 * prices - GAMMA * prices**2, color='C0')
phase.axhline(0, color='grey', lw=0.8)
phase.plot([LOW], [0], 'o', color='black', label='stable P1')
phase.plot([HIGH], [0], 'o', mfc='white', color='black', label='unstable P2')
phase.set_xlabel('price P')
phase.set_ylabel('dP/dt')
phase.set_title('Phase line: P1 attracts, P2 repels')
phase.legend()
for index, start in enumerate((0.0, 10.0, 20.0, 25.0, 26.5)):
    run = RiccatiPricesSystem(price=start).prepare().simulate(horizon=np.arange(201) * 0.02)
    paths.plot(run.times[::10], run.get_values('market.P')[::10], 'o', ms=3, color=f'C{index}', label=f'P(0) = {start}')
    paths.plot(run.times, exact(start, run.times), color=f'C{index}', lw=0.8)
paths.axhline(LOW, color='grey', linestyle=':')
paths.set_xlabel('time')
paths.set_ylabel('price P')
paths.set_title('Simulated (dots) and exact (lines) prices')
paths.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and a price below the larger root converges to the smaller root of the
# quadratic excess demand.

check_system(RiccatiPricesSystem(price=25.0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    configured = _configured(system, observables=observables, random_state=0)
    return configured.prepare().simulate(_horizon(until, dt))


converging = _run(RiccatiPricesSystem(price=1.0), 10.0, dt=0.1).get_values('market.P')
roots = np.sort(np.roots([0.1, -3.0, 9.0]))
assert math.isclose(converging[-1], roots[0], rel_tol=1e-3)
