"""Static oligopoly equilibria, and the fictitious play of a pricing duopoly.

The pricing duopoly is discretised.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, ConstraintLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role
from ...general.agents import ChoiceInteraction
from ..common.learning import PayoffLearningInteraction

DYNAMICS = ('static', 'fictitious-play')
DUOPOLY = 2


class CournotBestResponseElement(Element):
    """Quantities of two firms of a Cournot game.

    Each firm holds a share of the other. `CournotBestResponseInteraction` sets the quantities at the best responses,
    with the demand and the costs of the firms it holds.

    Args:
        label:
            The label of the element.

        q_i:
            The initial guess of the quantity of the first firm, which the equations replace.

        q_j:
            The initial guess of the quantity of the second firm, which the equations replace.

    Examples:
        >>> from skcomplex.systems.economics.markets import CournotBestResponseElement
        >>> CournotBestResponseElement('duopoly', q_i=3.0).q_i
        3.0
    """

    def __init__(self, label: str, *, q_i: float = 0.0, q_j: float = 0.0) -> None:
        super().__init__(label)
        self.q_i = q_i
        self.q_j = q_j


class CournotBestResponseInteraction(Interaction):
    """Best responses of the two firms of a Cournot game.

    The conditions are `alpha - 2 q_i - q_j = c_i / (1 + lambda_i)` and its mirror (Forrest 2018 Eq. 21.5), whose
    solution is `q_i = (alpha - 2 c_i / (1 + lambda_i) + c_j / (1 + lambda_j)) / 3` (Eq. 21.6), with the intercept
    `alpha` of the inverse demand held as `demand`.

    Args:
        label:
            The label of the interaction.

        target:
            The duopoly whose quantities the conditions set.

        demand:
            The intercept `alpha` of the inverse demand.

        c_i:
            The unit cost of the first firm.

        c_j:
            The unit cost of the second firm.

        lambda_i:
            The cross holding of the first firm.

        lambda_j:
            The cross holding of the second firm.

    Examples:
        >>> from skcomplex.systems.economics.markets import CournotBestResponseInteraction
        >>> CournotBestResponseInteraction('best_responses', demand=8.0).demand
        8.0
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cournot',
        demand: float = 10.0,
        c_i: float = 1.0,
        c_j: float = 2.0,
        lambda_i: float = 0.0,
        lambda_j: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.demand = demand
        self.c_i = c_i
        self.c_j = c_j
        self.lambda_i = lambda_i
        self.lambda_j = lambda_j

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the two conditions of the best responses.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, q_i, q_j = context, context.target.q_i, context.target.q_j
        self.laws_: list[BaseLaw] = [
            ConstraintLaw(s.demand - 2 * q_i - q_j == s.c_i / (1 + s.lambda_i), target=q_i),
            ConstraintLaw(s.demand - 2 * q_j - q_i == s.c_j / (1 + s.lambda_j), target=q_j),
        ]


class PricePointElement(Element):
    """Distribution of prices at one price of a pricing game.

    `IndifferenceInteraction` sets it at the equilibrium. A firm that charges `P` sells to its loyal share `alpha`, and
    to the switchers `beta` when it undercuts all its `m - 1` rivals, each with the probability `1 - F(P)`, with the
    shares and the number of firms that the interaction holds.

    Args:
        label:
            The label of the point or the group.

        distribution:
            The initial guess of `F(P)`, which the equations replace.

        price:
            The price `P`.

        n_members:
            The number of prices, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import PricePointElement
        >>> PricePointElement('point', price=0.5).price
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        distribution: object = 0.5,
        price: Annotated[object, RealSet.open_closed(0, 1)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.distribution = distribution
        self.price = price

    @staticmethod
    def get_profit(s: SimpleNamespace) -> Expression:
        """Return the expected profit of a firm at the price of a member.

        It serves the observables of a run, and reads the shares and the number of firms of the interaction
        `indifference`.

        Args:
            s:
                The namespace of the states of the member, beside the namespace of the system.

        Returns:
            profit:
                The expected profit `P (alpha + beta (1 - F)^(m - 1))`.
        """
        game = s.indifference
        return s.price * (game.alpha + game.beta * (1 - s.distribution) ** (game.n_firms - 1))


class IndifferenceInteraction(Interaction):
    """Equilibrium distribution of prices that makes a firm indifferent among its prices.

    A firm that charges `P` has the expected profit `P (alpha + beta (1 - F)^(m - 1))`. In equilibrium every price gives
    the profit `alpha` of selling to the loyal share at the highest price 1, which
    `F(P) = 1 - (alpha (1 - P) / (beta P))^(1 / (m - 1))` solves (Forrest 2018 Lemma 20.1). The condition holds at
    every price of the group it binds.

    Args:
        label:
            The label of the interaction.

        target:
            The prices whose distribution the condition sets.

        alpha:
            The loyal share of every firm.

        beta:
            The share of switchers.

        n_firms:
            The number of firms `m`.

    Examples:
        >>> from skcomplex.systems.economics.markets import IndifferenceInteraction
        >>> IndifferenceInteraction('indifference', alpha=0.2).alpha
        0.2
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'prices',
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.25,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.5,
        n_firms: Annotated[float, RealSet.closed_open(2, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.n_firms = n_firms

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equation of the distribution at every price.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, point = context, context.target
        distribution = 1 - (s.alpha * (1 - point.price) / (s.beta * point.price)) ** (1 / (s.n_firms - 1))
        self.laws_: list[BaseLaw] = [ConstraintLaw(point.distribution == distribution, target=point.distribution)]


class PricingFirmView(AgentViewProtocol, Protocol):
    """View of a firm of a pricing game, with its states as attributes."""

    price: float
    scores: Array


@dataclass(frozen=True, eq=False)
class _PricingGame:
    """Grid of increasing prices of two firms, each with the loyal share `alpha`.

    The firms share the switchers, of share `beta`, who pay the lower price.
    """

    prices: Array
    alpha: float
    beta: float

    def get_utility(self, agent: PricingFirmView, system: SystemView, option: float) -> float:
        """Return what a price has earned so far against the prices of the rival.

        It is its score.

        Args:
            agent:
                The firm.

            system:
                The system view, which the score does not read.

            option:
                The price.

        Returns:
            utility:
                The score of the price.
        """
        return float(agent.scores[int(np.searchsorted(self.prices, option))])

    def get_payoff(self, agent: PricingFirmView, system: SystemView, k: int) -> float:
        """Return what the price of index `k` earns against the rival's price.

        The rival's price is the one charged in this step.

        Args:
            agent:
                The firm.

            system:
                The system view, which holds the rival.

            k:
                The index of the price.

        Returns:
            payoff:
                The profit of the price.
        """
        rival = cast(PricingFirmView, next(item for item in system.get_agents(agent.group) if item.id != agent.id))
        price, against = float(self.prices[k]), float(rival.price)
        share = 1.0 if price < against else 0.5 if price == against else 0.0
        return price * (self.alpha + self.beta * share)


class PricingFirmElement(Element):
    """Firm that charges one price of a grid.

    It counts what every price would have earned.

    Args:
        label:
            The label of the firm or the group.

        price:
            The price the firm charges.

        scores:
            The sum of the payoffs of every price of the grid against the prices of the rival so far.

        n_members:
            The number of firms, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import PricingFirmElement
        >>> PricingFirmElement('firms', n_members=2).n_members
        2
    """

    def __init__(
        self,
        label: str,
        price: object = 1.0,
        scores: npt.ArrayLike = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.price = price
        self.scores = scores


class OligopolyEquilibriaSystem(BaseSystem):
    """The equilibria of a Cournot duopoly and of a pricing game.

    The pricing game has firms with loyal customers and switchers. The static system solves the Cournot best responses
    (Forrest 2018 Eqs. 21.5-21.6) and, on a grid of prices, the symmetric mixed equilibrium of `m` firms of loyal share
    `alpha` and switchers `beta = 1 - m alpha`, whose price distribution makes a firm indifferent among its prices, at
    the profit `alpha` (Lemma 20.1). With `dynamics='fictitious-play'`, two firms learn to price on the grid instead:
    every round each plays a best response to the prices of its rival so far, and the prices they charge are distributed
    near the mixed equilibrium.

    The static system, with the states `cournot.q_i`, `cournot.q_j`, `prices.price`, and `prices.distribution` and the
    observables `lowest_profit` and `highest_profit`, or the learning system, with the group `firms` and the observables
    `lower_price` and `higher_price`. The catalog lists the observables, so a run passes them in `observables`.

    Args:
        n_firms:
            The number of firms of the pricing game, two under fictitious play.

        alpha:
            The loyal share of every firm.

        n_prices:
            The number of prices of the grid from `alpha / (alpha + beta)` to 1.

        demand:
            The intercept of the inverse demand of the Cournot duopoly.

        c_i:
            The unit cost of the first Cournot firm.

        c_j:
            The unit cost of the second Cournot firm.

        lambda_i:
            The cross holding of the first Cournot firm.

        lambda_j:
            The cross holding of the second Cournot firm.

        dynamics:
            `'static'` for the equilibria, or `'fictitious-play'` for the learning of two pricing firms.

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

    Raises:
        ValidationError:
            The dynamics are unknown, or fictitious play has other than two firms.

    References:
        - Forrest 2018
        - Brown 1951

    Examples:
        >>> from skcomplex.systems.economics.markets import OligopolyEquilibriaSystem
        >>> trajectory = OligopolyEquilibriaSystem().prepare().simulate(horizon=1.0)
        >>> round(float(trajectory.get_values('cournot.q_i')[0]), 6)
        3.333333
    """

    _topics = ('oligopoly', 'equilibrium', 'static', 'game theory')

    def _get_price_observables(self) -> list[Observable]:
        """Return the lowest and the highest expected profit over the prices.

        Under learning, it returns the prices charged.
        """
        if self.dynamics == 'static':
            profit = PricePointElement.get_profit
            return [
                Observable('lowest_profit', profit, group='prices', kind='min'),
                Observable('highest_profit', profit, group='prices', kind='max'),
            ]
        return [
            Observable('lower_price', group='firms', variable='price', kind='min'),
            Observable('higher_price', group='firms', variable='price', kind='max'),
        ]

    def __init__(
        self,
        *,
        n_firms: int = 2,
        alpha: float = 0.25,
        n_prices: int = 21,
        demand: float = 10.0,
        c_i: float = 1.0,
        c_j: float = 2.0,
        lambda_i: float = 0.0,
        lambda_j: float = 0.0,
        dynamics: str = 'static',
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
        self.n_firms = n_firms
        self.alpha = alpha
        self.n_prices = n_prices
        self.demand = demand
        self.c_i = c_i
        self.c_j = c_j
        self.lambda_i = lambda_i
        self.lambda_j = lambda_j
        self.dynamics = dynamics

    def _check(self) -> None:
        """Raise an error for dynamics the system cannot take.

        Raises:
            ValidationError:
                The dynamics is unknown, or fictitious play has other than two firms, named in the message.
        """
        super()._check()
        if self.dynamics not in DYNAMICS or (self.dynamics == 'fictitious-play' and self.n_firms != DUOPOLY):
            error_msg = (
                f'The dynamics of the system {self.label!r} is {self.dynamics!r} with n_firms={self.n_firms!r}. Use '
                f'one of {DYNAMICS}, and {DUOPOLY} firms under fictitious play.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_fictitious_play(label: str, prices: Array, alpha: float, beta: float) -> System:
        """Return two firms that best respond to the payoffs of every price so far.

        The payoffs are summed against the rival.
        """
        game = _PricingGame(prices, alpha, beta)
        firms = PricingFirmElement(
            'firms',
            price=np.full(DUOPOLY, prices[-1]),
            scores=np.zeros((DUOPOLY, prices.size)),
            n_members=DUOPOLY,
        )
        choice = ChoiceInteraction(
            'choice',
            target='firms',
            state='price',
            options=tuple(prices.tolist()),
            utility=game.get_utility,
            rule='best',
            schedule='synchronous',
            phase='choose',
        )
        beliefs = PayoffLearningInteraction(
            'beliefs',
            target='firms',
            scores='scores',
            payoff=game.get_payoff,
            rule='cumulative',
            schedule='synchronous',
            phase='learn',
        )
        return System(
            label,
            elements=[firms],
            interactions=[choice, beliefs],
            solver=MesaSolver(phases={'choose': {}, 'learn': {}}),
        )

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters.

        The system carries the observables of its dynamics.
        """
        beta = 1 - self.n_firms * self.alpha
        prices = np.linspace(self.alpha / (self.alpha + beta), 1.0, self.n_prices)
        observables = self._get_price_observables()
        if self.dynamics == 'fictitious-play':
            return self._get_fictitious_play(self.label, prices, self.alpha, beta).set_params(observables=observables)
        points = PricePointElement('prices', price=prices, n_members=self.n_prices)
        best_responses = CournotBestResponseInteraction(
            'best_responses',
            demand=self.demand,
            c_i=self.c_i,
            c_j=self.c_j,
            lambda_i=self.lambda_i,
            lambda_j=self.lambda_j,
        )
        indifference = IndifferenceInteraction('indifference', alpha=self.alpha, beta=beta, n_firms=float(self.n_firms))
        return System(
            self.label,
            elements=[CournotBestResponseElement('cournot'), points],
            interactions=[best_responses, indifference],
            observables=observables,
        )
