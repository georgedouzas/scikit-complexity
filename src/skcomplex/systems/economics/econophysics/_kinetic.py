"""Econophysics systems: kinetic wealth exchange.

The exchange has a saving propensity or a debt limit.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import pairs, transfer
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

OBSERVABLES = (Observable('variance', group='traders', variable='wealth', kind='var'),)


class SavingTraderView(AgentViewProtocol, Protocol):
    """Trader as the trading rules see it.

    It holds its `wealth`, negative down to the debt limit.
    """

    wealth: float


type Pairs = list[tuple[SavingTraderView, SavingTraderView]]


class SavingTraderElement(Element):
    """Agent of the kinetic wealth exchange systems.

    Its wealth changes only in pairwise trades.

    Args:
        label:
            The label of the agent or group.

        wealth:
            The initial wealth, negative down to the debt limit.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import SavingTraderElement
        >>> group = SavingTraderElement('traders', wealth=2.0, n_members=10)
        >>> group.label, group.n_members
        ('traders', 10)
    """

    def __init__(self, label: str, *, wealth: float = 1.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.wealth = wealth


class DebtExchangeInteraction(Interaction):
    """Random pairwise trades of Dragulescu and Yakovenko of a fixed amount.

    Debt is allowed down to a limit. In every trade an agent pays a fixed amount to another agent drawn at random,
    unless its wealth would fall below minus the debt limit. Every step, every agent pays once, in random order. The
    stationary wealth distribution is the exponential `P(w) = exp(-(w + d) / T) / T` shifted to the debt limit `d`, with
    temperature `T = <w> + d`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of traders.

        debt:
            The debt limit `d`, the largest debt an agent can have.

        amount:
            The amount paid in every trade.

        phase:
            The phase the trades run in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import DebtExchangeInteraction
        >>> DebtExchangeInteraction('trades', target='traders', debt=5.0).debt
        5.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        debt: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        amount: Annotated[float, RealSet.open(0, oo)] = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.debt = debt
        self.amount = amount
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the trades of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._trade, phase=self.phase)]

    def _trade(self, system: SystemViewProtocol) -> None:
        """Let every trader pay the amount to a random trader, in random order, while it stays above the limit.

        Args:
            system:
                The system view of the trades.
        """
        traders = system.get_agents('target')
        found = cast(Pairs, list(pairs(traders, traders, system.random_state, 'partners')))
        for index in system.random_state.permutation(len(found)):
            payer, payee = found[int(index)]
            if payer.alive and payee.alive and payer.wealth - self.amount >= -self.debt:
                transfer(payer, payee, self.amount, 'wealth')


class SavingExchangeInteraction(Interaction):
    """Random pairwise trades of Chakraborti and Chakrabarti.

    Every agent saves a fraction of its wealth. A trade between agents `i` and `j` keeps total wealth and gives
    `w_i' = lambda w_i + eps (1 - lambda) (w_i + w_j)` and `w_j' = lambda w_j + (1 - eps) (1 - lambda) (w_i + w_j)` with
    `eps` uniform on `[0, 1]`, so `i` transfers `(1 - lambda) (w_i - eps (w_i + w_j))` to `j`, an amount of either sign.
    Every step, every agent trades once with another agent drawn at random, in random order. Without saving the
    stationary wealth distribution is exponential, and with saving propensity `lambda` it is close to a Gamma
    distribution of shape `n = 1 + 3 lambda / (1 - lambda)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of traders.

        saving:
            The saving propensity `lambda`, the fraction of its wealth that an agent keeps out of a trade.

        phase:
            The phase the trades run in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import SavingExchangeInteraction
        >>> SavingExchangeInteraction('trades', target='traders').saving
        0.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        saving: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.saving = saving
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the trades of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._trade, phase=self.phase)]

    def _trade(self, system: SystemViewProtocol) -> None:
        """Let every trader trade a random share of the pooled wealth with a random trader, in random order.

        Args:
            system:
                The system view of the trades.
        """
        traders = system.get_agents('target')
        found = cast(Pairs, list(pairs(traders, traders, system.random_state, 'partners')))
        for index in system.random_state.permutation(len(found)):
            first, second = found[int(index)]
            if first.alive and second.alive:
                transfer(first, second, self._get_amount(first, second, system), 'wealth')

    def _get_amount(self, first: SavingTraderView, second: SavingTraderView, system: SystemViewProtocol) -> float:
        """Return the wealth the first trader transfers to the second, of either sign."""
        share = float(system.random_state.random())
        return (1 - self.saving) * (first.wealth - share * (first.wealth + second.wealth))


class KineticWealthExchangeSystem(BaseSystem):
    """A kinetic wealth exchange system with a saving propensity or a debt limit.

    Without a debt limit, agents trade random shares of their pooled wealth after saving a fraction `saving` of it, as
    in Chakraborti and Chakrabarti. With a debt limit, they pay a fixed amount in every trade and may go into debt down
    to the limit, as in Dragulescu and Yakovenko. The system has the group `traders`, the interaction `trades`, and the
    variance of wealth `variance`.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        saving:
            The saving propensity `lambda`, between 0 and 1, of the trades without a debt limit.

        debt:
            The debt limit of the fixed-amount trades, or `None` for trades of random shares with saving.

        wealth:
            The initial wealth of every agent, the mean wealth.

        amount:
            The amount paid in every fixed-amount trade.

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
        ValueError:
            Both a saving propensity and a debt limit are given, or the saving propensity is not below 1.

    References:
        - Chakraborti and Chakrabarti 2000
        - Dragulescu and Yakovenko 2000
        - Yakovenko and Rosser 2009

    Examples:
        >>> from skcomplex.systems.economics.econophysics import KineticWealthExchangeSystem
        >>> type(KineticWealthExchangeSystem(n_agents=10, debt=2.0).prepare().system_.interactions[0]).__name__
        'DebtExchangeInteraction'
    """

    _horizon = 200.0

    _topics = ('wealth', 'agents', 'exchange', 'kinetic')

    def __init__(
        self,
        *,
        n_agents: int = 500,
        saving: float = 0.0,
        debt: float | None = None,
        wealth: float = 1.0,
        amount: float = 0.1,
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
        self.n_agents = n_agents
        self.saving = saving
        self.debt = debt
        self.wealth = wealth
        self.amount = amount

    def _check(self) -> None:
        """Raise an error for a saving propensity the system cannot take.

        Raises:
            ValidationError:
                The saving propensity is given with a debt limit or lies outside `[0, 1)`, named in the message.
        """
        super()._check()
        if self.debt is not None and self.saving:
            error_msg = f'The system {self.label!r} takes either the saving or the debt, not both.'
            raise ValidationError(error_msg)
        if not 0 <= self.saving < 1:
            error_msg = f'The saving of the system {self.label!r} must lie in [0, 1), not {self.saving!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        trades = (
            SavingExchangeInteraction('trades', target='traders', saving=self.saving)
            if self.debt is None
            else DebtExchangeInteraction('trades', target='traders', debt=self.debt, amount=self.amount)
        )
        return System(
            self.label,
            elements=[SavingTraderElement('traders', wealth=self.wealth, n_members=self.n_agents)],
            interactions=[trades],
        )
