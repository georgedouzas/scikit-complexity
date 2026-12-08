"""Macroeconomics systems: credit networks of firms that borrow from banks.

The firms switch to cheaper lenders.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Member, Observable, Role, check_random_state
from ...general.matching import MatchingInteraction
from ...general.matching.types import Match


@runtime_checkable
class FirmView(AgentViewProtocol, Protocol):
    """Firm as the rules see it.

    It reads its `net_worth`, `demand`, `loan`, `rate`, `partner`, `gross_return`, `injected`, and `defaulted`.
    """

    net_worth: float
    demand: float
    loan: float
    rate: float
    partner: float
    gross_return: float
    injected: float
    defaulted: float


class FirmElement(Element):
    """Firm that borrows in proportion to its net worth and invests.

    It invests at a random return, and defaults on negative worth. Every step the firm asks for `leverage` times its net
    worth from its bank, invests its net worth and the loan at the return `mean_return + volatility * z`, and pays the
    interest. When its net worth becomes negative it repays what it can, the bank writes off the rest, and a new firm
    with the net worth `entry` replaces it. The balance sheets hold `leverage`, `mean_return`, `volatility`, and
    `entry`.

    Args:
        label:
            The label of the agent or group.

        net_worth:
            The initial net worth.

        demand:
            The loan still wanted in the current step.

        bid:
            The highest interest rate the firm pays.

        loan:
            The loan of the current step.

        rate:
            The interest rate of the loan, zero without a loan.

        partner:
            The bank of the firm among the banks, `-1` before its first loan.

        gross_return:
            The return on the capital of the last step.

        injected:
            The net worth of an entrant that replaced the firm in the last step, zero otherwise.

        defaulted:
            Whether the firm defaulted in the last step.

        n_members:
            The number of firms, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import FirmElement
        >>> FirmElement('firms', net_worth=5.0, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        net_worth: Annotated[object, RealSet.closed_open(0, oo)] = 10.0,
        demand: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        bid: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        loan: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        rate: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        partner: Annotated[object, Member('banks')] = -1,
        gross_return: object = 0.0,
        injected: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        defaulted: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.net_worth = net_worth
        self.demand = demand
        self.bid = bid
        self.loan = loan
        self.rate = rate
        self.partner = partner
        self.gross_return = gross_return
        self.injected = injected
        self.defaulted = defaulted


@runtime_checkable
class LenderView(AgentViewProtocol, Protocol):
    """Lender as the rules see it.

    It holds its `equity`, `ask`, `supply`, `lent`, and `losses`.
    """

    equity: float
    ask: float
    supply: float
    lent: float
    losses: float


class LenderElement(Element):
    """Bank that lends up to a multiple of its equity.

    Its rate falls with its equity. The bank asks the rate `alpha * equity ** -alpha` of Delli Gatti et al. (2010), so
    better capitalised banks lend cheaper, and it offers loans up to `equity / capital_ratio`. The interest and
    the defaults of the firms reach the bank they name in their value `partner`, by the rules of
    `BalanceSheetsInteraction`.

    Args:
        label:
            The label of the agent or group.

        equity:
            The initial equity.

        ask:
            The interest rate the bank asks.

        supply:
            The loans the bank can still grant in the current step.

        lent:
            The loans granted in the current step.

        losses:
            The loans written off in the current step.

        n_members:
            The number of banks, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import LenderElement
        >>> LenderElement('banks', equity=100.0, n_members=5).n_members
        5
    """

    def __init__(
        self,
        label: str,
        *,
        equity: object = 100.0,
        ask: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        supply: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        lent: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        losses: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.equity = equity
        self.ask = ask
        self.supply = supply
        self.lent = lent
        self.losses = losses


class BalanceSheetsInteraction(Interaction):
    """Plan and settlement of the balance sheets of the firms and the banks of the credit network.

    In the plan of a step every firm requests a loan of `leverage` times its net worth, and every bank asks the rate
    `alpha * equity ** -alpha` of Delli Gatti et al. (2010), so better capitalised banks lend cheaper, and offers
    loans up to `equity / capital_ratio`. In the settlement every firm earns a normal rate of return, at least -1, on
    its net worth and its loan, every bank earns the interest of its borrowers less what the defaulting ones cannot
    repay, and a firm whose net worth after interest turns negative defaults and takes the net worth of an entrant.

    Args:
        label:
            The label of the interaction.

        firms:
            The path of the group of firms.

        banks:
            The path of the group of banks.

        leverage:
            The ratio of the loan a firm wants to its net worth.

        mean_return:
            The mean return on capital.

        volatility:
            The standard deviation of the return on capital.

        entry:
            The net worth of an entrant.

        alpha:
            The elasticity of the interest rate of a bank to its equity.

        capital_ratio:
            The smallest ratio of equity to loans of a bank.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import BalanceSheetsInteraction
        >>> BalanceSheetsInteraction('sheets', firms='firms', banks='banks', leverage=2.0).leverage
        2.0
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        firms: Role,
        banks: Role,
        leverage: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mean_return: float = 0.03,
        volatility: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        entry: Annotated[float, RealSet.open(0, oo)] = 10.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.1,
        capital_ratio: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.firms = firms
        self.banks = banks
        self.leverage = leverage
        self.mean_return = mean_return
        self.volatility = volatility
        self.entry = entry
        self.alpha = alpha
        self.capital_ratio = capital_ratio

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the plan and the settlement of every step as the rules of the system, in the phases of their names.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context, self._plan, phase='plan'),
            UpdateLaw(context, self._settle, phase='settle'),
        ]

    @staticmethod
    def _get_worth(firm: FirmView) -> float:
        """Return the net worth of a firm after the return and the interest, negative for a firm that defaults."""
        return firm.net_worth + firm.gross_return - firm.loan * firm.rate

    def _plan(self, system: SystemView) -> None:
        """Set the loan request of every firm, and then the rate and the lending capacity of every bank.

        Args:
            system:
                The system view of the plan.
        """
        leverage, alpha = system.get_parameter('leverage'), system.get_parameter('alpha')
        for firm in cast(list[FirmView], system.get_agents('firms')):
            firm.demand = leverage * firm.net_worth
            firm.loan = firm.rate = firm.defaulted = firm.injected = 0.0
        for bank in cast(list[LenderView], system.get_agents('banks')):
            bank.ask = alpha * max(bank.equity, 1e-6) ** -alpha
            bank.supply = max(bank.equity, 0.0) / system.get_parameter('capital_ratio')
            bank.lent = bank.losses = 0.0

    def _settle(self, system: SystemView) -> None:
        """Draw the return of every firm, settle the banks, and replace every defaulting firm by an entrant.

        Args:
            system:
                The system view of the settlement.
        """
        firms = cast(list[FirmView], system.get_agents('firms'))
        mean_return, volatility = system.get_parameter('mean_return'), system.get_parameter('volatility')
        for firm in firms:
            draw = mean_return + volatility * system.random_state.standard_normal()
            firm.gross_return = (firm.net_worth + firm.loan) * max(draw, -1.0)
        borrowers: dict[int, list[FirmView]] = {}
        for firm in firms:
            bank = firm.get_referenced('partner') if firm.loan > 0 else None
            if bank is not None:
                borrowers.setdefault(bank.id, []).append(firm)
        banks = cast(list[LenderView], system.get_agents('banks'))
        for bank in banks:
            owed = borrowers.get(bank.id, [])
            bank.equity += sum(firm.loan * firm.rate + min(self._get_worth(firm), 0.0) for firm in owed)
        for bank in banks:
            bank.losses += sum(max(-self._get_worth(firm), 0.0) for firm in borrowers.get(bank.id, []))
        entry = system.get_parameter('entry')
        for firm in firms:
            worth = self._get_worth(firm)
            if worth < 0:
                firm.injected, firm.defaulted, firm.partner, firm.net_worth = entry, 1.0, -1.0, entry
            else:
                firm.net_worth = worth


class CreditMarketInteraction(MatchingInteraction[SystemView]):
    """Credit market that also reports the spread of the rates firms pay.

    The spread is over the cheapest bank's rate. The firms request loans and the banks provide them. The spread is the
    mean of `r_i / r_min - 1` over the borrowing firms, the dispersion of rates that a market with costly search leaves
    and that switching to cheaper lenders erodes.

    Args:
        label:
            The label of the market.

        requesters:
            The path of the group of firms.

        providers:
            The path of the group of banks.

        rule:
            The name of the algorithm that matches firms with banks, such as `'partner-switch'`, as in
            `MatchingInteraction`.

        rule_params:
            The settings of the rule, such as `{'sample': 3}`, or `None` for its defaults.

        reserve:
            The state with the rate of both sides, or a pair of the firms' and the banks' states.

        quantity:
            The state with the loan of both sides, or a pair of the firms' and the banks' states.

        cap:
            The state of a firm with what it can spend.

        transfers:
            The states every loan moves, each with the sign `-1` for a payment of the firm or `1` for a delivery to
            it.

        phase:
            The phase the market clears in, or `None` for the default phase.

        on_match:
            A function of every loan, run after the transfers with the keyword arguments of `MatchingInteraction`, or
            `None`.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import CreditMarketInteraction
        >>> CreditMarketInteraction('credit', requesters='firms', providers='banks').label
        'credit'
    """

    _reports: ClassVar[tuple[str, ...]] = (*MatchingInteraction._reports, 'spread')

    def _report_matches(self, matches: list[Match], unmatched: float, system: SystemView) -> None:
        """Report the price, the volume, the unmatched quantity, and the spread.

        The spread is that of the rates over the cheapest rate.

        Args:
            matches:
                The loans of the clearing.

            unmatched:
                The quantity of both sides left after the clearing.

            system:
                The system view of the market.
        """
        super()._report_matches(matches, unmatched, system)
        cheapest = min(
            (bank.ask for bank in cast(list[LenderView], system.get_agents('providers')) if bank.ask > 0),
            default=0.0,
        )
        paid = [firm.rate for firm in cast(list[FirmView], system.get_agents('requesters')) if firm.loan > 0]
        spread = float(np.mean(paid) / cheapest - 1) if paid and cheapest > 0 else float('nan')
        system.report('spread', spread)


def _get_herfindahl(values: object) -> float:
    """Return the Herfindahl index of the banks' shares of the loans."""
    lent = np.asarray(values, dtype=float)
    total = lent.sum()
    return float(np.sum((lent / total) ** 2)) if total > 0 else float('nan')


def _get_largest_share(values: object) -> float:
    """Return the share of the loans of the largest lender."""
    lent = np.asarray(values, dtype=float)
    total = lent.sum()
    return float(lent.max() / total) if total > 0 else float('nan')


OBSERVABLES = (
    Observable('herfindahl', group='banks', variable='lent', kind=_get_herfindahl),
    Observable('largest_share', group='banks', variable='lent', kind=_get_largest_share),
    Observable('bank_equity', group='banks', variable='equity', kind='sum'),
    Observable('firm_worth', group='firms', variable='net_worth', kind='sum'),
    Observable('returns', group='firms', variable='gross_return', kind='sum'),
    Observable('injected', group='firms', variable='injected', kind='sum'),
    Observable('defaults', group='firms', variable='defaulted', kind='sum'),
    Observable('bad_debt', group='banks', variable='losses', kind='sum'),
)


class CreditNetworksSystem(BaseSystem):
    """A credit market where firms sample banks and switch to cheaper lenders.

    Defaults hit the lenders. Every step the banks quote rates that fall with their equity, every firm samples `sample`
    banks and switches from its lender to the cheapest of them with probability
    `1 - exp(intensity * (r_new - r_old) / r_new)`, borrows, and invests at a random return. Interest and write-offs of
    defaulted firms move net worth between firms and banks, so the total net worth changes only by the firms' returns
    and the entrants' net worth. A higher intensity of switching concentrates the loans in the cheapest banks and
    narrows the spread of the rates that firms pay.

    The system has the groups `firms` and `banks`, the market `credit` with its reporter `credit.spread`, and the
    observables `herfindahl`, `largest_share`, `bank_equity`, `firm_worth`, `returns`, `injected`, `defaults`, and
    `bad_debt`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_firms:
            The number of firms.

        n_banks:
            The number of banks.

        sample:
            The number of banks every firm samples.

        intensity:
            The intensity of switching to a cheaper bank.

        leverage:
            The ratio of the loan a firm wants to its net worth.

        mean_return:
            The mean return on capital.

        volatility:
            The standard deviation of the return on capital.

        net_worth:
            The initial net worth of every firm and of every entrant.

        equity:
            The mean initial equity of the banks, drawn uniformly within 50% of it.

        alpha:
            The elasticity of the interest rate to the equity.

        capital_ratio:
            The smallest ratio of a bank's equity to its loans.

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
        - Caiani et al. 2016 ch. 2
        - Delli Gatti et al. 2010

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import CreditNetworksSystem
        >>> [element.label for element in CreditNetworksSystem().prepare().system_.elements]
        ['firms', 'banks']
    """

    _horizon = 100.0

    _topics = ('credit', 'banks', 'agents', 'market', 'network')

    def __init__(
        self,
        *,
        n_firms: int = 100,
        n_banks: int = 10,
        sample: int = 3,
        intensity: float = 4.0,
        leverage: float = 1.0,
        mean_return: float = 0.03,
        volatility: float = 0.3,
        net_worth: float = 10.0,
        equity: float = 100.0,
        alpha: float = 0.1,
        capital_ratio: float = 0.1,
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
        self.n_firms = n_firms
        self.n_banks = n_banks
        self.sample = sample
        self.intensity = intensity
        self.leverage = leverage
        self.mean_return = mean_return
        self.volatility = volatility
        self.net_worth = net_worth
        self.equity = equity
        self.alpha = alpha
        self.capital_ratio = capital_ratio

    @staticmethod
    def _lend(requester: object, provider: object, quantity: float, value: float, **kwargs: object) -> None:
        """Record a loan on the books of the firm and of the bank."""
        del kwargs
        firm, bank = requester, provider
        if not isinstance(firm, FirmView) or not isinstance(bank, LenderView):
            error_msg = 'A loan is a trade of a firm with a bank.'
            raise TypeError(error_msg)
        firm.loan += quantity
        firm.rate = value
        bank.lent += quantity

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        lenders = LenderElement(
            'banks',
            equity=self.equity * rng.uniform(0.5, 1.5, self.n_banks),
            n_members=self.n_banks,
        )
        borrowers = FirmElement('firms', net_worth=self.net_worth, n_members=self.n_firms)
        sheets = BalanceSheetsInteraction(
            'sheets',
            firms='firms',
            banks='banks',
            leverage=self.leverage,
            mean_return=self.mean_return,
            volatility=self.volatility,
            entry=self.net_worth,
            alpha=self.alpha,
            capital_ratio=self.capital_ratio,
        )
        market = CreditMarketInteraction(
            'credit',
            requesters='firms',
            providers='banks',
            rule='partner-switch',
            rule_params={'sample': self.sample, 'intensity': self.intensity},
            reserve=('bid', 'ask'),
            quantity=('demand', 'supply'),
            phase='credit',
            on_match=self._lend,
        )
        return System(
            self.label,
            elements=[borrowers, lenders],
            interactions=[sheets, market],
            solver=MesaSolver(phases={'plan': {}, 'credit': {}, 'settle': {}}),
        )
