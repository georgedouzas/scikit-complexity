"""Finance systems: Kirman's exchange rate driven by switching traders.

The traders switch between fundamentalism and chartism.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression

from ....core.components.laws.utils import draw, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


def _get_share(s: SimpleNamespace) -> Expression:
    """Return the share of fundamentalists `n = k / N` of the market, with the number of traders of the equations."""
    return s.market.k / s.equations.n_traders


OBSERVABLES = (Observable('fundamentalists', _get_share),)


class KirmanExchangeRateSystem(DynamicalSystem):
    """Kirman's foreign exchange market.

    Its traders switch between fundamentalism and chartism like ants. Fundamentalists expect the exchange rate to revert
    to its fundamental value, `s_t-1 + v (s* - s_t-1)`, and chartists expect the last change to go on,
    `s_t-1 + g (s_t-1 - s_t-2)`. With the mean-variance demand of both and the share `n_t` of fundamentalists, the
    market clears at the deviation of Eq. 1.36 of Caiani et al. (2016, Section 1.3.2),
    `(1 + r) x_t = [1 - v n_t + g (1 - n_t)] x_t-1 - g (1 - n_t) x_t-2`, written there with `s_t-2` for `x_t-2`, a shock
    of the supply of foreign exchange added. The share follows the recruitment chain of Kirman's ants, which the source
    refers to and Kirman (1993) gives: when spontaneous changes are rarer than recruitment,
    `epsilon < (1 - delta) / (N - 1)`, the traders spend long periods mostly of one kind and switch suddenly. A market
    of fundamentalists is stable with the eigenvalue `(1 - v) / (1 + r)` (Eq. 1.37), and a market of chartists
    oscillates, stable only while `g <= 1 + r` (Eq. 1.38), so the volatility of the rate comes and goes with the
    chartists. One trader meets another every step, so the defaults take a small market of 30 traders, whose regimes
    switch within a few thousand steps.

    The system has the deviation `market.x` and the number of fundamentalists `market.k`. The observable of the system
    is the share of fundamentalists `fundamentalists`.

    `simulate()` runs to time 20000 by default, in frames at the default spacing of its form.

    Args:
        x:
            The initial deviation of the exchange rate from its fundamental value, also its value one step earlier.

        k:
            The initial number of fundamentalists.

        n_traders:
            The number of traders.

        r:
            The interest rate of the domestic currency.

        v:
            The share of the deviation that fundamentalists expect to close.

        g:
            The share of the last change that chartists expect to repeat.

        sigma:
            The standard deviation of the shocks of the deviation.

        epsilon:
            The probability of a spontaneous change of strategy.

        delta:
            One minus the probability that a trader recruits the trader it meets.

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
        - Caiani et al. 2016 §1.3.2
        - Kirman 1993

    Examples:
        >>> from skcomplex.systems.economics.finance import KirmanExchangeRateSystem
        >>> KirmanExchangeRateSystem(g=1.2).prepare().system_.get_params()['equations__g']
        1.2
    """

    _horizon = 20000.0

    _topics = ('exchange rate', 'fundamentalists', 'chartists', 'herding', 'ants', 'discrete map')
    _draws = True

    def __init__(
        self,
        *,
        x: float = 0.1,
        k: int = 15,
        n_traders: int = 30,
        r: float = 0.01,
        v: float = 0.5,
        g: float = 1.0,
        sigma: float = 0.01,
        epsilon: float = 0.005,
        delta: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
            time='discrete',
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
        self.x = x
        self.k = k
        self.n_traders = n_traders
        self.r = r
        self.v = v
        self.g = g
        self.sigma = sigma
        self.epsilon = epsilon
        self.delta = delta

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'x': self.x,
            'k': self.k,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'n_traders': self.n_traders,
            'r': self.r,
            'v': self.v,
            'g': self.g,
            'sigma': self.sigma,
            'epsilon': self.epsilon,
            'delta': self.delta,
        }

    def _get_equations(self) -> Equations:
        """Return the step of the deviation and the recruitment step of the fundamentalists."""
        return {'x': self._get_deviation, 'k': self._get_recruitment}

    @staticmethod
    def _get_deviation(s: SimpleNamespace) -> Expression:
        """Return the next deviation, which clears the market, with a shock of the supply."""
        market = s.target
        n = market.k / s.n_traders
        chartists = 1 - n
        deviation = ((1 - s.v * n + s.g * chartists) * market.x - s.g * chartists * market.x(t=s.t - 1)) / (1 + s.r)
        return deviation + s.sigma * draw('supply', 'norm', loc=0, scale=1)

    @staticmethod
    def _get_recruitment(s: SimpleNamespace) -> Expression:
        """Return the next number of fundamentalists after one trader meets another."""
        market = s.target
        n = market.k / s.n_traders
        recruit = (1 - s.delta) / (s.n_traders - 1)
        up = (1 - n) * (s.epsilon + recruit * market.k)
        down = n * (s.epsilon + recruit * (s.n_traders - market.k))
        meeting = draw('meeting', 'uniform')
        return market.k + where(meeting < up, 1, where(meeting < up + down, -1, 0))
