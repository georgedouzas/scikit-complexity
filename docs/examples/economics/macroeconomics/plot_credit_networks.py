"""
# Firm and bank credit networks

Firms borrow from banks, sample a few banks every step, and switch to a cheaper lender with a probability that grows
with the saving. The stronger the switching, the more the loans concentrate in the cheapest banks and the narrower the
spread of the rates that firms pay.
"""

# %%
# A hundred firms and ten banks trade in three phases per step: firms plan their loans, a sample-and-switch credit
# market matches them with banks, and loans are settled with interest or written off when a firm defaults. Banks quote
# rates that fall with their equity. The blueprint shows the Herfindahl index of the banks' loans and the spread of
# the rates over the cheapest one.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Member, Observable, Role, check_random_state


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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context, update=self._plan, label='plan'),
            DynamicLaw(target=context, update=self._settle, label='settle'),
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
            The phase the market clears in, or `''` for the default phase.

        on_match:
            A function of every loan, run after the transfers with the keyword arguments of `MatchingInteraction`, or
            `None`.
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
    """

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
            solver=MesaSolver(
                phases={'plan': {'laws': ['plan']}, 'credit': {'laws': ['credit']}, 'settle': {'laws': ['settle']}},
            ),
        )


SYSTEM = 'credit_networks'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/herfindahl', '/reporters/credit.spread'],
        name='Herfindahl index and rate spread',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = CreditNetworksSystem(random_state=0)
trajectory = system.prepare().simulate(horizon=100, observers=[observer])

# %%
# Switching intensity and concentration
# -------------------------------------
# Caiani et al. (2016 ch. 2) let firms switch with probability `1 - exp(intensity (r_new - r_old) / r_new)`. With no
# switching every bank keeps its initial clients, so the Herfindahl index stays near `1 / banks = 0.1`, and with
# strong switching the loans flow to the banks with the lowest rates. The index should rise and the spread fall as
# the intensity grows.

intensities = np.array([0.0, 0.5, 2.0, 5.0, 20.0])
herfindahl, spread = [], []
for intensity in intensities:
    system = CreditNetworksSystem(intensity=intensity, random_state=0)
    trajectory = system.prepare().simulate(horizon=100)
    herfindahl.append(trajectory.get_values('herfindahl')[50:].mean())
    spread.append(np.nanmean(trajectory.get_values('credit.spread')[50:]))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(intensities, herfindahl, 'o-')
left.axhline(0.1, ls='--', color='grey', label='equal shares')
left.set_xlabel('switching intensity')
left.set_ylabel('Herfindahl index of loans')
left.set_title('Switching concentrates credit')
left.legend()
right.plot(intensities, spread, 'o-')
right.set_xlabel('switching intensity')
right.set_ylabel('mean rate spread')
right.set_title('Switching narrows the spread of rates')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. Faster switching concentrates loans in fewer banks and narrows the spread of
# rates, net worth moves between firms and banks only by returns and entries, and at zero `leverage` no firm borrows.

check_system(CreditNetworksSystem(random_state=0))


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
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


observables = CreditNetworksSystem(random_state=0).prepare().observables_
slow = _run(
    CreditNetworksSystem(n_firms=60, n_banks=8, intensity=0.5, random_state=0).prepare().system_,
    40,
    observables=observables,
)
fast = _run(
    CreditNetworksSystem(n_firms=60, n_banks=8, intensity=20.0, random_state=0).prepare().system_,
    40,
    observables=observables,
)
assert fast.get_values('herfindahl')[-20:].mean() > slow.get_values('herfindahl')[-20:].mean()
assert fast.get_values('credit.spread')[-20:].mean() < slow.get_values('credit.spread')[-20:].mean()

trajectory = _run(
    CreditNetworksSystem(n_firms=40, n_banks=5, random_state=0).prepare().system_,
    20,
    observables=observables,
)
total = trajectory.get_values('bank_equity') + trajectory.get_values('firm_worth')
changes = trajectory.get_values('returns')[1:] + trajectory.get_values('injected')[1:]
np.testing.assert_allclose(np.diff(total), changes, rtol=1e-6, atol=1e-6)

composite = CreditNetworksSystem(n_firms=20, n_banks=4, random_state=0).prepare().system_
assert composite.get_params()['sheets__leverage'] == 1.0
composite.set_params(sheets__leverage=0.0)
assert _run(composite, 5, observables=observables).get_agents('firms', 5).values['loan'].sum() == 0.0
