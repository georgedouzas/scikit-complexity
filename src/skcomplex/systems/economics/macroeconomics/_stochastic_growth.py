"""Macroeconomics systems: Brock and Mirman's optimal growth.

A representative agent grows under Markov productivity.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import draw, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable


class StochasticGrowthElement(Element):
    """Representative economy with capital and a productivity regime.

    Its technology is the Cobb-Douglas `Y = z K^alpha`. The productivity `z` is `z_low` in regime 0 and `z_high` in
    regime 1, and a Markov chain of the system moves the regime. With logarithmic utility and full depreciation, the
    optimal consumption is `C = (1 - alpha beta) Y` and the capital of the next period is the output saved,
    `K' = alpha beta z K^alpha`.

    Args:
        label:
            The label of the economy.

        K:
            The capital.

        regime:
            The productivity regime, 0 for low and 1 for high.

        alpha:
            The capital share of the technology.

        beta:
            The discount factor of the household.

        z_low:
            The productivity of regime 0.

        z_high:
            The productivity of regime 1.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import StochasticGrowthElement
        >>> StochasticGrowthElement('economy', beta=0.9).beta
        0.9
    """

    def __init__(
        self,
        label: str,
        *,
        K: Annotated[float, RealSet.open(0, oo)] = 0.2,
        regime: Annotated[float, NN] = 0.0,
        alpha: Annotated[float, RealSet.open(0, 1)] = 1.0 / 3,
        beta: Annotated[float, RealSet.open(0, 1)] = 0.95,
        z_low: Annotated[float, RealSet.open(0, oo)] = 0.9,
        z_high: Annotated[float, RealSet.open(0, oo)] = 1.1,
    ) -> None:
        super().__init__(label)
        self.K = K
        self.regime = regime
        self.alpha = alpha
        self.beta = beta
        self.z_low = z_low
        self.z_high = z_high

    @staticmethod
    def get_productivity(s: SimpleNamespace) -> Expression:
        """Return the productivity of the current regime.

        Args:
            s:
                The namespace of the economy.

        Returns:
            z:
                The productivity.
        """
        return s.z_low + (s.z_high - s.z_low) * s.regime

    @staticmethod
    def get_output(s: SimpleNamespace) -> Expression:
        """Return the output `z K^alpha`.

        Args:
            s:
                The namespace of the economy.

        Returns:
            output:
                The output.
        """
        return StochasticGrowthElement.get_productivity(s) * s.K**s.alpha

    @staticmethod
    def get_consumption(s: SimpleNamespace) -> Expression:
        """Return the optimal consumption `(1 - alpha beta) Y`.

        Args:
            s:
                The namespace of the economy.

        Returns:
            consumption:
                The consumption.
        """
        return (1 - s.alpha * s.beta) * StochasticGrowthElement.get_output(s)


OBSERVABLES = tuple(
    [
        Observable(name, function, element='economy')
        for name, function in (
            ('productivity', StochasticGrowthElement.get_productivity),
            ('output', StochasticGrowthElement.get_output),
            ('consumption', StochasticGrowthElement.get_consumption),
        )
    ],
)


class BrockMirmanGrowthSystem(BaseSystem):
    """The Brock-Mirman economy.

    It is the optimal growth of a representative agent whose productivity is Markov. A representative consumer maximises
    `E_0 sum_t beta^t ln C_t` subject to `K_{t+1} = Y_t - C_t`, with full depreciation and the output
    `Y_t = z_t K_t^alpha` of a representative firm, whose productivity `z_t` follows a Markov chain. The solution is the
    linear consumption rule `C_t = (1 - alpha beta) Y_t`, `C = 0.68 Y` for `alpha = 1/3` and `beta = 0.95`, so the
    capital follows `K_{t+1} = alpha beta z_t K_t^alpha` and `ln K` is a stationary autoregression around
    `(ln(alpha beta) + E ln z) / (1 - alpha)`. This is the standard model that Caiani et al. (2016, Section 1.1.4, Eqs.
    1.3 to 1.9) compare with an agent-based economy. The source leaves the chain open, so the productivity takes two
    levels that stay with the probability `persistence`.

    The system has the capital `economy.K` and the regime `economy.regime`. The observables of the system are
    `economy.productivity`, `economy.output`, and `economy.consumption`.

    Args:
        K:
            The initial capital.

        alpha:
            The capital share of the technology.

        beta:
            The discount factor of the household.

        z_low:
            The low productivity.

        z_high:
            The high productivity.

        persistence:
            The probability that the productivity keeps its level from one period to the next.

        regime:
            The initial regime, 0 for the low and 1 for the high productivity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Caiani et al. 2016 §1.1.4
        - Brock and Mirman 1972

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import BrockMirmanGrowthSystem
        >>> BrockMirmanGrowthSystem(beta=0.9).prepare().system_.elements[0].beta
        0.9
    """

    _topics = ('optimal growth', 'representative agent', 'markov chain', 'productivity shocks', 'discrete map')

    def __init__(
        self,
        *,
        K: float = 0.2,
        alpha: float = 1 / 3,
        beta: float = 0.95,
        z_low: float = 0.9,
        z_high: float = 1.1,
        persistence: float = 0.9,
        regime: int = 0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 200.0,
        dt: float | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.z_low = z_low
        self.z_high = z_high
        self.persistence = persistence
        self.regime = regime

    @staticmethod
    def _draw_regime(regime: Expression, chain: Sequence[Sequence[float]]) -> Expression:
        """Return the next regime drawn from the row of the Markov chain that the current regime selects."""
        weights = [
            sum(where(regime == row, chain[row][column], 0) for row in range(len(chain)))
            for column in range(len(chain[0]))
        ]
        return draw('productivity', 'categorical', weights=weights)

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        chain = ((self.persistence, 1 - self.persistence), (1 - self.persistence, self.persistence))
        self.system_ = System(
            self.label,
            elements=[
                StochasticGrowthElement(
                    'economy',
                    K=self.K,
                    regime=self.regime,
                    alpha=self.alpha,
                    beta=self.beta,
                    z_low=self.z_low,
                    z_high=self.z_high,
                ),
            ],
            interactions=[
                Interaction(
                    'saving',
                    roles={'target': 'economy'},
                    laws=lambda s: [
                        UpdateLaw(
                            s.target.K,
                            s.target.alpha * s.target.beta * StochasticGrowthElement.get_output(s.target),
                        ),
                    ],
                ),
                Interaction(
                    'productivity',
                    roles={'target': 'economy'},
                    laws=lambda s: [UpdateLaw(s.target.regime, self._draw_regime(s.target.regime, chain))],
                ),
            ],
        )
