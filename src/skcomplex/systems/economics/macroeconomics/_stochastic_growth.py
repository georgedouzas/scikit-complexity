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
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable


class StochasticGrowthElement(Element):
    """Representative economy with capital and a productivity regime.

    The saving of `BrockMirmanGrowthSystem` holds the technology and the productivities of the regimes, and a Markov
    chain moves the regime.

    Args:
        label:
            The label of the economy.

        K:
            The capital.

        regime:
            The productivity regime, 0 for low and 1 for high.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import StochasticGrowthElement
        >>> StochasticGrowthElement('economy', K=0.3).K
        0.3
    """

    def __init__(
        self,
        label: str,
        *,
        K: Annotated[float, RealSet.open(0, oo)] = 0.2,
        regime: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.K = K
        self.regime = regime


def _get_productivity(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the productivity of the current regime of an economy, `z_low` or `z_high` of `rates`."""
    return rates.z_low + (rates.z_high - rates.z_low) * economy.regime


def _get_output(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the output `z K^alpha` of an economy, with the technology of `rates`."""
    return _get_productivity(economy, rates) * economy.K**rates.alpha


def _get_consumption(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the optimal consumption `(1 - alpha beta) Y` of an economy, with the parameters of `rates`."""
    return (1 - rates.alpha * rates.beta) * _get_output(economy, rates)


def _observe_productivity(s: SimpleNamespace) -> Expression:
    """Return the productivity of the economy of the namespace of the system, with the parameters of its saving."""
    return _get_productivity(s.economy, s.saving)


def _observe_output(s: SimpleNamespace) -> Expression:
    """Return the output of the economy of the namespace of the system, with the parameters of its saving."""
    return _get_output(s.economy, s.saving)


def _observe_consumption(s: SimpleNamespace) -> Expression:
    """Return the consumption of the economy of the namespace of the system, with the parameters of its saving."""
    return _get_consumption(s.economy, s.saving)


OBSERVABLES = (
    Observable('economy.productivity', _observe_productivity),
    Observable('economy.output', _observe_output),
    Observable('economy.consumption', _observe_consumption),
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

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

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
        - Caiani et al. 2016 §1.1.4
        - Brock and Mirman 1972

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import BrockMirmanGrowthSystem
        >>> BrockMirmanGrowthSystem(beta=0.9).prepare().system_.get_params()['saving__beta']
        0.9
    """

    _horizon = 200.0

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
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.z_low = z_low
        self.z_high = z_high
        self.persistence = persistence
        self.regime = regime

    def _check(self) -> None:
        """Raise an error for a share, a discount factor, or a productivity the system cannot take.

        Raises:
            ValidationError:
                The capital share or the discount factor lies outside `(0, 1)`, or a productivity is not positive,
                named in the message.
        """
        super()._check()
        for name, value in (('alpha', self.alpha), ('beta', self.beta)):
            if not 0 < value < 1:
                error_msg = f'The {name} of the system {self.label!r} must lie in (0, 1), not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('z_low', self.z_low), ('z_high', self.z_high)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _draw_regime(regime: Expression, chain: Sequence[Sequence[float]]) -> Expression:
        """Return the next regime drawn from the row of the Markov chain that the current regime selects."""
        weights = [
            sum(where(regime == row, chain[row][column], 0) for row in range(len(chain)))
            for column in range(len(chain[0]))
        ]
        return draw('productivity', 'categorical', weights=weights)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        chain = ((self.persistence, 1 - self.persistence), (1 - self.persistence, self.persistence))
        return System(
            self.label,
            elements=[
                StochasticGrowthElement('economy', K=self.K, regime=self.regime),
            ],
            interactions=[
                Interaction(
                    'saving',
                    roles={'target': 'economy'},
                    params={'alpha': self.alpha, 'beta': self.beta, 'z_low': self.z_low, 'z_high': self.z_high},
                    laws=lambda s: [UpdateLaw(s.target.K, s.alpha * s.beta * _get_output(s.target, s))],
                ),
                Interaction(
                    'productivity',
                    roles={'target': 'economy'},
                    laws=lambda s: [UpdateLaw(s.target.regime, self._draw_regime(s.target.regime, chain))],
                ),
            ],
        )
