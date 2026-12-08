"""Finance systems: fire sales of banks with overlapping portfolios.

Their sales depress the prices of common assets.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.banking import BalanceSheetElement
from ..common.banking._balance_sheet import DEFAULTED, SOLVENT, BalanceSheetView
from ..common.policy import PolicyRuleInteraction

SELLING_RULES = ('threshold', 'leverage')


class MarketAssetView(AgentViewProtocol, Protocol):
    """Asset as the fire sales see it: its price and the share of it liquidated."""

    price: float
    liquidated: float


class MarketAssetElement(Element):
    """Asset held by banks, whose price falls with the share of it liquidated.

    The price is `p = exp(-alpha x)`.

    Args:
        label:
            The label of the agent or group.

        price:
            The price of the asset, 1 before any sale.

        liquidated:
            The share of the asset sold so far.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.finance import MarketAssetElement
        >>> MarketAssetElement('assets', n_members=4).n_members
        4
    """

    def __init__(
        self,
        label: str,
        *,
        price: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        liquidated: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.price = price
        self.liquidated = liquidated


class FireSaleInteraction(PolicyRuleInteraction[SystemView]):
    """Banks that sell common assets on losses, and the market impact.

    The market impact lowers the prices of what they sell. Every step the banks value their holdings at the current
    prices. Under the rule `'threshold'` a bank whose losses exhaust its equity defaults and liquidates its whole
    portfolio, and otherwise stays passive. Under `'leverage'` a bank sells the same share of every holding to bring its
    assets back to `leverage` times its equity, and liquidates everything when its equity is gone. The proceeds become
    cash, and the price of every asset falls to `p0 exp(-alpha x)`, where `x` is the share of the asset liquidated so
    far and `p0` its price after the shock.

    Args:
        label:
            The label of the fire sales.

        rule:
            Unused, since the fire sales override `_act`.

        phase:
            The phase the fire sales act in, or `None` for the default phase.

        banks:
            The path of the group of banks.

        assets:
            The path of the group of assets.

        holdings:
            The initial holdings, `holdings[i][a]` the units of asset `a` that bank `i` holds.

        liabilities:
            The liabilities of every bank.

        alpha:
            The market impact.

        leverage:
            The target ratio of assets to equity of the rule `'leverage'`.

        selling:
            The rule of the banks, `'threshold'` or `'leverage'`.

    Raises:
        ValidationError:
            The rule is unknown, raised by `prepare`.

    Examples:
        >>> from skcomplex.systems.economics.finance import FireSaleInteraction
        >>> FireSaleInteraction('sales', banks='banks', assets='assets').label
        'sales'
    """

    _reports: ClassVar[tuple[str, ...]] = ('defaults', 'sold')

    def __init__(
        self,
        label: str,
        *,
        rule: None = None,
        phase: str | None = None,
        banks: Role,
        assets: Role,
        holdings: tuple[tuple[float, ...], ...] = (),
        liabilities: tuple[float, ...] = (),
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        leverage: Annotated[float, RealSet.open(1, oo)] = 20.0,
        selling: str = 'threshold',
    ) -> None:
        super().__init__(label, rule=rule, phase=phase)
        self.banks = banks
        self.assets = assets
        self.holdings = holdings
        self.liabilities = liabilities
        self.alpha = alpha
        self.leverage = leverage
        self.selling = selling

    def _check(self) -> None:
        """Raise an error for an unknown rule.

        Raises:
            ValidationError:
                The rule is unknown.
        """
        super()._check()
        if self.selling not in SELLING_RULES:
            error_msg = f'The rule of {self.label!r} is {self.selling!r}. Use one of {SELLING_RULES}.'
            raise ValidationError(error_msg)

    def _act(self, system: SystemView) -> None:
        """Value the portfolios, sell, and move the prices by the market impact.

        Args:
            system:
                The system view of the fire sales.
        """
        banks = sorted(cast(list[BalanceSheetView], system.get_agents('banks')), key=lambda bank: bank.id)
        assets = sorted(cast(list[MarketAssetView], system.get_agents('assets')), key=lambda asset: asset.id)
        initial = np.asarray(self.holdings, dtype=float)
        holdings = np.asarray(system.storage.get('holdings', initial))
        prices = np.array([asset.price for asset in assets])
        base = np.asarray(system.storage.get('base', prices))
        liquidated = np.array([asset.liquidated for asset in assets])
        cash = np.array([bank.external for bank in banks])
        status = np.array([bank.status for bank in banks])
        values = holdings @ prices + cash
        equity = values - np.asarray(self.liabilities, dtype=float)
        failed = equity <= 0
        if self.selling == 'leverage':
            excess = values - system.get_parameter('leverage') * equity
            excess = np.where(excess > 1e-9 * values, excess, 0.0)
            risky = holdings @ prices
            share = np.divide(excess, risky, out=np.zeros_like(excess), where=risky > 0)
            share = np.where(failed, 1.0, np.minimum(share, 1.0))
        else:
            share = np.where(failed & (status == SOLVENT), 1.0, 0.0)
        sold = holdings * share[:, None]
        cash = cash + sold @ prices
        holdings = holdings - sold
        totals = initial.sum(axis=0)
        liquidated = np.minimum(
            1.0,
            liquidated + np.divide(sold.sum(axis=0), totals, out=np.zeros_like(totals), where=totals > 0),
        )
        prices = base * np.exp(-system.get_parameter('alpha') * liquidated)
        status = np.where(failed, DEFAULTED, status)
        equity = holdings @ prices + cash - np.asarray(self.liabilities, dtype=float)
        system.storage.update(holdings=holdings, base=base)
        for bank, value, money, code in zip(banks, equity, cash, status, strict=True):
            bank.equity, bank.external, bank.status = float(value), float(money), float(code)
        for asset, price, share_sold in zip(assets, prices, liquidated, strict=True):
            asset.price, asset.liquidated = float(price), float(share_sold)
        system.report('defaults', float(np.sum(status == DEFAULTED)))
        system.report('sold', float((sold @ prices).sum()))


class OverlappingPortfolioFireSalesSystem(BaseSystem):
    """Banks with overlapping portfolios whose fire sales spread their losses.

    The fire sales of common assets spread the losses to one another. Every bank invests equal amounts in
    `diversification` assets drawn at random, a bipartite network of banks and assets, with assets `leverage` times its
    equity. A shock lowers the price of one asset, and banks react to their losses: under the linear threshold rule a
    bank stays passive until its losses exhaust its equity and then liquidates its whole portfolio, and under leverage
    targeting it sells a share of every holding to restore its leverage. Sales lower prices through the market impact
    `p = p0 exp(-alpha x)` of the share `x` of an asset liquidated, which hits every bank holding the asset, so losses
    travel between banks that share no contract, the indirect contagion of Bardoscia et al. (2021, Section 3.2) after
    Caccioli et al. (2014). Larger impact and leverage make the cascades larger, and leverage targeting sells more for
    small shocks.

    The system has the groups `banks`, of the equity `banks.equity` and the cash `banks.external`, and `assets`, of the
    prices `assets.price`, and the fire sales `sales`, whose reporters are the number of defaulted banks
    `sales.defaults` and the value sold in the step `sales.sold`.

    `simulate()` runs to time 30 by default, in frames at the default spacing of its form.

    Args:
        n_banks:
            The number of banks.

        n_assets:
            The number of assets.

        diversification:
            The number of assets in every portfolio.

        leverage:
            The ratio of assets to equity of every bank, and the target of leverage targeting.

        alpha:
            The market impact.

        shocked:
            The index of the asset the shock hits.

        shock:
            The share of its price the shocked asset loses.

        selling:
            The rule of the banks, `'threshold'` or `'leverage'`.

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
        - Bardoscia et al. 2021
        - Caccioli et al. 2014

    Examples:
        >>> from skcomplex.systems.economics.finance import OverlappingPortfolioFireSalesSystem
        >>> system = OverlappingPortfolioFireSalesSystem(n_banks=10, n_assets=5, diversification=2).prepare().system_
        >>> [group.n_members for group in system.elements]
        [10, 5]
    """

    _horizon = 30.0

    _topics = ('systemic risk', 'fire sales', 'overlapping portfolios', 'bipartite network', 'market impact', 'agents')

    def __init__(
        self,
        *,
        n_banks: int = 100,
        n_assets: int = 100,
        diversification: int = 10,
        leverage: float = 20.0,
        alpha: float = 1.0,
        shocked: int = 0,
        shock: float = 0.2,
        selling: str = 'threshold',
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
        self.n_banks = n_banks
        self.n_assets = n_assets
        self.diversification = diversification
        self.leverage = leverage
        self.alpha = alpha
        self.shocked = shocked
        self.shock = shock
        self.selling = selling

    def _check(self) -> None:
        """Raise an error for a selling rule the system cannot take.

        Raises:
            ValidationError:
                The selling rule is unknown, named in the message.
        """
        super()._check()
        if self.selling not in SELLING_RULES:
            error_msg = (
                f'The selling of the system {self.label!r} must be one of {SELLING_RULES}, not {self.selling!r}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        holdings = np.zeros((self.n_banks, self.n_assets))
        for bank in range(self.n_banks):
            holdings[bank, rng.choice(self.n_assets, self.diversification, replace=False)] = 1.0 / self.diversification
        assets_value = holdings.sum(axis=1)
        liabilities = assets_value * (1 - 1 / self.leverage)
        prices = np.ones(self.n_assets)
        prices[self.shocked] = 1 - self.shock
        equity = holdings @ prices - liabilities
        banks = BalanceSheetElement('banks', equity=equity, n_members=self.n_banks)
        assets = MarketAssetElement('assets', price=prices, n_members=self.n_assets)
        sales = FireSaleInteraction(
            'sales',
            banks='banks',
            assets='assets',
            holdings=tuple(map(tuple, holdings.tolist())),
            liabilities=tuple(liabilities.tolist()),
            alpha=self.alpha,
            leverage=self.leverage,
            selling=self.selling,
        )
        return System(self.label, elements=[banks, assets], interactions=[sales])
